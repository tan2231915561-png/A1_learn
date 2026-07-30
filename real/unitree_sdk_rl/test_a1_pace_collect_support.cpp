#include "a1_pace_collect_support.hpp"

#include "a1_base/pace_collector.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>

namespace {

void fail(const std::string& message) {
  std::cerr << "FAIL a1_pace_collect_support: " << message << std::endl;
  std::exit(1);
}

void expect(bool condition, const std::string& message) {
  if (!condition) fail(message);
}

void expect_near(double actual, double expected, const std::string& message) {
  if (!std::isfinite(actual) || std::fabs(actual - expected) > 1e-12) {
    fail(message);
  }
}

struct PipePair {
  PipePair() : read_fd(-1), write_fd(-1) {
    int descriptors[2] = {-1, -1};
    expect(::pipe(descriptors) == 0, "pipe creation failed");
    read_fd = descriptors[0];
    write_fd = descriptors[1];
  }

  ~PipePair() {
    if (read_fd >= 0) ::close(read_fd);
    if (write_fd >= 0) ::close(write_fd);
  }

  void close_read() {
    expect(read_fd >= 0 && ::close(read_fd) == 0, "pipe read close failed");
    read_fd = -1;
  }

  void close_write() {
    expect(write_fd >= 0 && ::close(write_fd) == 0,
           "pipe write close failed");
    write_fd = -1;
  }

  int read_fd;
  int write_fd;
};

void write_pipe_byte(const PipePair& pipe, char value) {
  expect(pipe.write_fd >= 0, "write attempted after pipe close");
  expect(::write(pipe.write_fd, &value, 1) == 1, "pipe write failed");
}

void test_ownership_heartbeat_requires_initial_h_and_expires() {
  PipePair pipe;
  a1_base::pace_collect::OwnershipHeartbeatGate gate(pipe.read_fd, 1000ULL);
  const int flags = ::fcntl(pipe.read_fd, F_GETFL);
  expect(flags >= 0 && (flags & O_NONBLOCK) != 0,
         "heartbeat read descriptor was not configured nonblocking");

  a1_base::pace_collect::OwnershipHeartbeatStatus status = gate.poll(1000ULL);
  expect(!status.initial_heartbeat_received,
         "heartbeat gate accepted an initial heartbeat without H");
  expect(!status.ownership_fault,
         "empty nonblocking pipe caused an ownership fault");
  expect(!status.monitor_heartbeat_stale,
         "heartbeat was stale at its start time");

  write_pipe_byte(pipe, 'H');
  status = gate.poll(1001ULL);
  expect(status.initial_heartbeat_received,
         "H did not establish the initial heartbeat");
  expect(!status.ownership_fault, "H caused an ownership fault");
  expect(!status.monitor_heartbeat_stale, "fresh H was stale");

  status = gate.poll(1000ULL);
  expect(!status.monitor_heartbeat_stale,
         "clock regression marked heartbeat stale");
  status = gate.poll(1001ULL + 999999999ULL);
  expect(!status.monitor_heartbeat_stale,
         "heartbeat expired before the one-second boundary");
  status = gate.poll(1001ULL + 1000000000ULL);
  expect(status.monitor_heartbeat_stale,
         "heartbeat did not expire at the one-second boundary");
}

void test_ownership_bootstrap_w_refreshes_without_unlocking() {
  PipePair pipe;
  a1_base::pace_collect::OwnershipHeartbeatGate gate(pipe.read_fd, 1000ULL);

  write_pipe_byte(pipe, 'W');
  a1_base::pace_collect::OwnershipHeartbeatStatus status = gate.poll(1001ULL);
  expect(!status.initial_heartbeat_received,
         "bootstrap W unlocked the ownership gate");
  expect(!status.ownership_fault, "initial bootstrap W caused an ownership fault");
  expect(!status.monitor_heartbeat_stale,
         "initial bootstrap W did not refresh heartbeat liveness");

  status = gate.poll(1001ULL + 999999999ULL);
  expect(!status.initial_heartbeat_received,
         "bootstrap W unlocked the gate while waiting for H");
  expect(!status.monitor_heartbeat_stale,
         "bootstrap W did not keep the initial wait alive");

  write_pipe_byte(pipe, 'H');
  status = gate.poll(1001ULL + 1000000000ULL);
  expect(status.initial_heartbeat_received, "H did not unlock the ownership gate");
  expect(!status.ownership_fault, "H after bootstrap W caused an ownership fault");

  write_pipe_byte(pipe, 'W');
  status = gate.poll(1001ULL + 1000000001ULL);
  expect(status.ownership_fault, "bootstrap W after H did not latch a fault");
}

void test_ownership_heartbeat_faults_on_f_invalid_and_eof() {
  {
    PipePair pipe;
    a1_base::pace_collect::OwnershipHeartbeatGate gate(pipe.read_fd, 0ULL);
    write_pipe_byte(pipe, 'H');
    expect(!gate.poll(1ULL).ownership_fault,
           "initial H unexpectedly faulted");
    write_pipe_byte(pipe, 'F');
    a1_base::pace_collect::OwnershipHeartbeatStatus status = gate.poll(2ULL);
    expect(status.initial_heartbeat_received,
           "initial H was lost after a later F");
    expect(status.ownership_fault, "F did not latch an ownership fault");
    write_pipe_byte(pipe, 'H');
    expect(gate.poll(3ULL).ownership_fault,
           "H cleared a latched ownership fault");
  }
  {
    PipePair pipe;
    a1_base::pace_collect::OwnershipHeartbeatGate gate(pipe.read_fd, 0ULL);
    write_pipe_byte(pipe, 'X');
    expect(gate.poll(1ULL).ownership_fault,
           "invalid monitor byte did not latch an ownership fault");
  }
  {
    PipePair pipe;
    a1_base::pace_collect::OwnershipHeartbeatGate gate(pipe.read_fd, 0ULL);
    pipe.close_write();
    expect(gate.poll(1ULL).ownership_fault,
           "monitor pipe EOF did not latch an ownership fault");
  }
}

void test_ownership_heartbeat_faults_on_read_error() {
  PipePair pipe;
  a1_base::pace_collect::OwnershipHeartbeatGate gate(pipe.read_fd, 0ULL);
  pipe.close_read();
  expect(gate.poll(1ULL).ownership_fault,
         "monitor read error did not latch an ownership fault");
}

void test_ownership_heartbeat_faults_when_poll_byte_budget_exceeded() {
  PipePair pipe;
  a1_base::pace_collect::OwnershipHeartbeatGate gate(pipe.read_fd, 0ULL);
  const std::size_t heartbeat_count =
      a1_base::pace_collect::kOwnershipHeartbeatPollByteBudget + 1;
  for (std::size_t index = 0; index < heartbeat_count; ++index) {
    write_pipe_byte(pipe, 'H');
  }

  const a1_base::pace_collect::OwnershipHeartbeatStatus status = gate.poll(1ULL);
  expect(status.initial_heartbeat_received,
         "valid heartbeats did not establish ownership before the limit");
  expect(status.ownership_fault,
         "heartbeat poll byte budget exhaustion did not latch an ownership fault");
}

void fill_static_imu_baseline(
    a1_base::pace_collect::BaselineImuDetector& detector,
    const a1_base::pace_collect::ImuSample& sample) {
  for (std::size_t index = 0;
       index < a1_base::pace_collect::kBaselineImuSampleCount; ++index) {
    expect(detector.record_baseline(sample), "IMU baseline sample rejected");
  }
  expect(detector.finalize_baseline(), "IMU baseline finalization failed");
}

void test_imu_baseline_requires_exactly_1000_finite_samples() {
  typedef a1_base::pace_collect::ImuSample ImuSample;
  a1_base::pace_collect::BaselineImuDetector detector;
  const ImuSample baseline = {0.2, 0.01, -0.02};
  const ImuSample nonfinite = {
      std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
  expect(!detector.record_baseline(nonfinite),
         "nonfinite IMU baseline sample was accepted");
  for (std::size_t index = 0;
       index + 1 < a1_base::pace_collect::kBaselineImuSampleCount; ++index) {
    expect(detector.record_baseline(baseline),
           "finite IMU baseline sample was rejected");
  }
  expect(!detector.finalize_baseline(),
         "IMU baseline finalized before 1000 valid samples");
  expect(detector.record_baseline(baseline),
         "1000th IMU baseline sample was rejected");
  expect(detector.finalize_baseline(),
         "IMU baseline did not finalize at exactly 1000 samples");
  expect(!detector.record_baseline(baseline),
         "IMU baseline accepted a sample after finalization");
  expect_near(detector.median(a1_base::pace_collect::ImuSignal::GyroNorm),
              0.2, "IMU gyro median mismatch");
  expect_near(detector.mad(a1_base::pace_collect::ImuSignal::GyroNorm),
              0.0, "IMU gyro MAD mismatch");
  expect_near(detector.threshold(
                  a1_base::pace_collect::ImuSignal::GyroNorm),
              0.35, "IMU gyro threshold floor mismatch");
  expect_near(detector.threshold(a1_base::pace_collect::ImuSignal::Roll),
              0.03490658503988659,
              "IMU roll threshold floor mismatch");
  expect_near(detector.threshold(a1_base::pace_collect::ImuSignal::Pitch),
              0.03490658503988659,
              "IMU pitch threshold floor mismatch");
}

void test_imu_median_mad_thresholds() {
  typedef a1_base::pace_collect::ImuSample ImuSample;
  a1_base::pace_collect::BaselineImuDetector detector;
  for (std::size_t index = 0;
       index < a1_base::pace_collect::kBaselineImuSampleCount; ++index) {
    const ImuSample sample = index < 500
        ? ImuSample{0.1, -0.01, -0.02}
        : ImuSample{0.3, 0.01, 0.02};
    expect(detector.record_baseline(sample), "IMU MAD baseline rejected");
  }
  expect(detector.finalize_baseline(), "IMU MAD baseline finalization failed");
  expect_near(detector.median(a1_base::pace_collect::ImuSignal::GyroNorm),
              0.2, "IMU MAD gyro median mismatch");
  expect_near(detector.mad(a1_base::pace_collect::ImuSignal::GyroNorm),
              0.1, "IMU MAD gyro value mismatch");
  expect_near(detector.threshold(
                  a1_base::pace_collect::ImuSignal::GyroNorm),
              1.2, "IMU MAD gyro threshold mismatch");
  expect_near(detector.median(a1_base::pace_collect::ImuSignal::Roll),
              0.0, "IMU MAD roll median mismatch");
  expect_near(detector.mad(a1_base::pace_collect::ImuSignal::Roll),
              0.01, "IMU MAD roll value mismatch");
  expect_near(detector.threshold(a1_base::pace_collect::ImuSignal::Roll),
              0.1, "IMU MAD roll threshold mismatch");
  expect_near(detector.median(a1_base::pace_collect::ImuSignal::Pitch),
              0.0, "IMU MAD pitch median mismatch");
  expect_near(detector.mad(a1_base::pace_collect::ImuSignal::Pitch),
              0.02, "IMU MAD pitch value mismatch");
  expect_near(detector.threshold(a1_base::pace_collect::ImuSignal::Pitch),
              0.2, "IMU MAD pitch threshold mismatch");
}

void test_imu_motion_requires_ten_consecutive_samples_and_resets() {
  typedef a1_base::pace_collect::ImuSample ImuSample;
  a1_base::pace_collect::BaselineImuDetector detector;
  const ImuSample baseline = {0.0, 0.0, 0.0};
  fill_static_imu_baseline(detector, baseline);
  const double angle_floor = 0.03490658503988659;
  const ImuSample gyro_boundary = {0.15, 0.0, 0.0};
  const ImuSample roll_boundary = {0.0, angle_floor, 0.0};
  const ImuSample pitch_boundary = {0.0, 0.0, -angle_floor};
  for (std::size_t index = 0; index < 10; ++index) {
    expect(!detector.detect_motion(gyro_boundary),
           "IMU threshold boundary triggered motion");
    expect(!detector.detect_motion(roll_boundary),
           "IMU roll threshold boundary triggered motion");
    expect(!detector.detect_motion(pitch_boundary),
           "IMU pitch threshold boundary triggered motion");
  }

  const ImuSample gyro_violation = {0.1501, 0.0, 0.0};
  for (std::size_t index = 0; index < 9; ++index) {
    expect(!detector.detect_motion(gyro_violation),
           "fewer than ten gyro violations triggered motion");
  }
  expect(detector.detect_motion(gyro_violation),
         "tenth gyro violation did not trigger motion");
  expect(!detector.detect_motion(baseline),
         "normal IMU sample did not reset the violation counter");

  const ImuSample roll_violation = {0.0, angle_floor + 0.0001, 0.0};
  for (std::size_t index = 0; index < 9; ++index) {
    expect(!detector.detect_motion(roll_violation),
           "fewer than ten roll violations triggered motion");
  }
  expect(!detector.detect_motion(baseline),
         "normal sample did not reset a partial IMU violation sequence");
  for (std::size_t index = 0; index < 10; ++index) {
    expect(detector.detect_motion(roll_violation) == (index == 9),
           "roll violation sequence had the wrong motion boundary");
  }
  expect(!detector.detect_motion(baseline),
         "normal sample did not reset a completed roll violation sequence");

  const ImuSample pitch_violation = {0.0, 0.0, -angle_floor - 0.0001};
  for (std::size_t index = 0; index < 10; ++index) {
    expect(detector.detect_motion(pitch_violation) == (index == 9),
           "pitch violation sequence had the wrong motion boundary");
  }
  const ImuSample invalid = {
      0.0, std::numeric_limits<double>::quiet_NaN(), 0.0};
  expect(detector.detect_motion(invalid),
         "invalid post-baseline IMU sample did not trigger motion");
}

void test_tick_lock_requires_seven_identical_deltas() {
  a1_base::pace_collect::StartupTickLock lock;
  std::uint32_t tick = 1000U;
  expect(!lock.observe(tick), "first startup tick cannot lock");
  for (std::size_t delta = 0; delta < 6; ++delta) {
    tick += 2000U;
    expect(!lock.observe(tick), "tick lock completed before seven deltas");
  }
  tick += 2000U;
  expect(lock.observe(tick), "seventh identical delta must lock");
  expect(lock.ready(), "tick lock does not report ready");
  expect(lock.tick_step() == 2000U, "tick lock records wrong step");
}

void test_tick_lock_wrap_and_inconsistency_reset() {
  a1_base::pace_collect::StartupTickLock wrapping;
  std::uint32_t tick = std::numeric_limits<std::uint32_t>::max() - 999U;
  expect(!wrapping.observe(tick), "wrap lock first sample");
  for (std::size_t index = 0; index < 7; ++index) {
    tick += 2000U;
    const bool ready = wrapping.observe(tick);
    expect(ready == (index == 6), "uint32 wrap delta was not preserved");
  }
  expect(wrapping.tick_step() == 2000U, "wrap lock step mismatch");

  a1_base::pace_collect::StartupTickLock reset;
  expect(!reset.observe(1000U), "reset lock first sample");
  expect(!reset.observe(3000U), "reset lock first delta");
  expect(!reset.observe(5001U), "inconsistent delta must reset lock");
  expect(!reset.observe(7001U), "new sequence starts after mismatch");
  expect(!reset.observe(7001U), "zero delta must reset lock");
  tick = 7001U;
  for (std::size_t index = 0; index < 7; ++index) {
    tick += 2000U;
    const bool ready = reset.observe(tick);
    expect(ready == (index == 6),
           "lock did not require seven deltas after reset");
  }
}

void test_tick_lock_survives_no_packet_gaps() {
  a1_base::pace_collect::StartupTickLock lock;
  std::uint32_t tick = 1000U;
  expect(!lock.observe_receive(0, true, tick),
         "first gapped tick cannot lock");
  for (std::size_t delta = 0; delta < 7; ++delta) {
    for (std::size_t gap = 0; gap < 3; ++gap) {
      expect(!lock.observe_receive(-1, false, 0U),
             "no-packet status changed startup lock readiness");
    }
    tick += 2000U;
    expect(lock.observe_receive(0, true, tick) == (delta == 6),
           "no-packet gaps reset the valid tick candidate");
  }
  expect(lock.tick_step() == 2000U,
         "gapped receive sequence locked the wrong tick step");

  a1_base::pace_collect::StartupTickLock invalid_state;
  expect(!invalid_state.observe_receive(0, true, 1000U),
         "invalid-state lock first packet");
  expect(!invalid_state.observe_receive(0, true, 3000U),
         "invalid-state lock first delta");
  expect(!invalid_state.observe_receive(0, false, 5000U),
         "invalid successful packet must reset the lock");
  tick = 5000U;
  for (std::size_t delta = 0; delta < 7; ++delta) {
    tick += 2000U;
    expect(!invalid_state.observe_receive(0, true, tick),
           "invalid packet did not reset the full eight-packet window");
  }
  tick += 2000U;
  expect(invalid_state.observe_receive(0, true, tick),
         "lock did not recover after an invalid successful packet");
}

void test_next_control_wake_after_consumed_packet() {
  std::uint64_t wake = 0;
  const std::uint64_t last_receive = 1000000ULL;
  expect(a1_base::pace_collect::next_control_wake_after_consumed_packet(
             last_receive, last_receive + 200000ULL,
             2000000ULL, 1000000ULL, wake) &&
             wake == last_receive + 3000000ULL,
         "consumed packet wake did not skip one period plus the phase guard");
  expect(a1_base::pace_collect::next_control_wake_after_consumed_packet(
             last_receive, last_receive + 3000000ULL,
             2000000ULL, 1000000ULL, wake) &&
             wake == last_receive + 5000000ULL,
         "control wake must be strictly in the future at phase equality");
  expect(a1_base::pace_collect::next_control_wake_after_consumed_packet(
             last_receive, last_receive + 3500000ULL,
             2000000ULL, 1000000ULL, wake) &&
             wake == last_receive + 5000000ULL,
         "control wake did not project to the next guarded packet phase");
  expect(!a1_base::pace_collect::next_control_wake_after_consumed_packet(
             last_receive, last_receive + 1ULL,
             0ULL, 1000000ULL, wake),
         "zero packet period was accepted");
  expect(!a1_base::pace_collect::next_control_wake_after_consumed_packet(
             std::numeric_limits<std::uint64_t>::max() - 5ULL,
             std::numeric_limits<std::uint64_t>::max() - 1ULL,
             4ULL, 2ULL, wake),
         "overflowing consumed-packet phase was accepted");
}

void test_receive_poll_budget_boundary() {
  expect(a1_base::pace_collect::receive_poll_budget_remaining(
             1000ULL, 200999ULL, 200000ULL),
         "receive retry stopped before the 200us budget");
  expect(!a1_base::pace_collect::receive_poll_budget_remaining(
             1000ULL, 201000ULL, 200000ULL),
         "receive retry continued at the budget boundary");
  expect(!a1_base::pace_collect::receive_poll_budget_remaining(
             1000ULL, 1000ULL, 0ULL),
         "zero receive poll budget was accepted");
  expect(a1_base::pace_collect::receive_poll_budget_remaining(
             std::numeric_limits<std::uint64_t>::max() - 5ULL,
             std::numeric_limits<std::uint64_t>::max() - 1ULL,
             10ULL),
         "saturating receive poll budget ended early");
  expect(!a1_base::pace_collect::receive_poll_budget_remaining(
             std::numeric_limits<std::uint64_t>::max() - 5ULL,
             std::numeric_limits<std::uint64_t>::max(),
             10ULL),
         "saturating receive poll budget exceeded uint64 time");
}

void fill_static_baseline(
    a1_base::pace_collect::BaselineFootDetector& detector,
    const a1_base::pace_collect::FootForces& sample) {
  for (std::size_t index = 0;
       index < a1_base::pace_collect::kBaselineFootSampleCount; ++index) {
    expect(detector.record_baseline(sample), "baseline sample rejected");
  }
  expect(detector.finalize_baseline(), "baseline finalization failed");
}

void test_static_nonzero_baseline_and_three_sample_gate() {
  a1_base::pace_collect::BaselineFootDetector detector;
  const a1_base::pace_collect::FootForces baseline =
      {{100.0, 200.0, 300.0, 400.0}};
  fill_static_baseline(detector, baseline);
  for (std::size_t foot = 0; foot < 4; ++foot) {
    expect_near(detector.median(foot), baseline[foot],
                "static nonzero median mismatch");
    expect_near(detector.mad(foot), 0.0, "static MAD mismatch");
    expect_near(detector.threshold(foot), 10.0,
                "static threshold floor mismatch");
  }
  for (std::size_t index = 0; index < 5; ++index) {
    expect(!detector.detect_contact(baseline),
           "static nonzero support force triggered contact");
  }
  a1_base::pace_collect::FootForces boundary = baseline;
  boundary[0] += 10.0;
  for (std::size_t index = 0; index < 3; ++index) {
    expect(!detector.detect_contact(boundary),
           "threshold boundary must not trigger contact");
  }
  a1_base::pace_collect::FootForces above = baseline;
  above[0] += 11.0;
  expect(!detector.detect_contact(above), "one excursion triggered contact");
  expect(!detector.detect_contact(above), "two excursions triggered contact");
  expect(detector.detect_contact(above), "third excursion did not trigger");
}

void test_median_mad_threshold_boundary() {
  a1_base::pace_collect::BaselineFootDetector detector;
  for (std::size_t index = 0;
       index < a1_base::pace_collect::kBaselineFootSampleCount; ++index) {
    a1_base::pace_collect::FootForces sample = {{100.0, 50.0, 60.0, 70.0}};
    sample[0] = index < 500 ? 90.0 : 110.0;
    expect(detector.record_baseline(sample), "MAD baseline sample rejected");
  }
  expect(detector.finalize_baseline(), "MAD baseline finalization failed");
  expect_near(detector.median(0), 100.0, "MAD median mismatch");
  expect_near(detector.mad(0), 10.0, "MAD value mismatch");
  expect_near(detector.threshold(0), 100.0, "MAD threshold mismatch");

  a1_base::pace_collect::FootForces boundary = {{200.0, 50.0, 60.0, 70.0}};
  for (std::size_t index = 0; index < 3; ++index) {
    expect(!detector.detect_contact(boundary),
           "MAD threshold boundary must not trigger");
  }
  boundary[0] = 201.0;
  expect(!detector.detect_contact(boundary), "MAD one-shot triggered");
  expect(!detector.detect_contact(boundary), "MAD two-shot triggered");
  expect(detector.detect_contact(boundary), "MAD third shot did not trigger");
}

void test_position_deadline_decision() {
  a1_base::PaceSendPlan plan;
  plan.command_requested = true;
  plan.command_mode = a1_base::PaceCommandMode::Position;
  plan.position_valid_until_monotonic_ns = 5000ULL;
  expect(!a1_base::pace_collect::position_send_deadline_expired(plan, 5000ULL),
         "deadline equality must remain valid");
  expect(a1_base::pace_collect::position_send_deadline_expired(plan, 5001ULL),
         "post-deadline position send did not fall back");
  plan.command_mode = a1_base::PaceCommandMode::Damping;
  expect(!a1_base::pace_collect::position_send_deadline_expired(plan, 9000ULL),
         "Damping must not use the position deadline");
  plan.command_requested = false;
  plan.command_mode = a1_base::PaceCommandMode::Position;
  expect(!a1_base::pace_collect::position_send_deadline_expired(plan, 9000ULL),
         "no-command plan must not trigger fallback");
}

void test_feedback_transport_decisions() {
  const std::uint64_t start = 1000000000ULL;
  expect(!a1_base::pace_collect::feedback_startup_timed_out(
             start, start + 1999999999ULL),
         "startup timed out before the frozen two-second limit");
  expect(a1_base::pace_collect::feedback_startup_timed_out(
             start, start + 2000000000ULL),
         "startup did not time out at the frozen two-second limit");
  expect(!a1_base::pace_collect::feedback_startup_timed_out(start, start - 1ULL),
         "clock regression timed out feedback startup");

  expect(a1_base::pace_collect::feedback_keepalive_required(
             a1_base::PaceCollectorState::Baseline, false),
         "Baseline without a PACE command needs feedback keepalive");
  expect(!a1_base::pace_collect::feedback_keepalive_required(
             a1_base::PaceCollectorState::Baseline, true),
         "Baseline PACE command must not be replaced by feedback keepalive");
  expect(!a1_base::pace_collect::feedback_keepalive_required(
             a1_base::PaceCollectorState::CenterRamp, false),
         "non-Baseline state unexpectedly requested feedback keepalive");
}

void test_safety_send_ack_semantics() {
  a1_base::PaceOperationOutcome outcome;
  outcome.status = a1_base::PaceOperationStatus::SafetySendRequired;
  outcome.safety_send_plan.transaction_id = 0;
  expect(!a1_base::pace_collect::safety_send_requires_finish(outcome),
         "out-of-band safety send must not call finish_send");
  outcome.safety_send_plan.transaction_id = 42;
  expect(a1_base::pace_collect::safety_send_requires_finish(outcome),
         "pending recovery safety send must call finish_send");
  outcome.status = a1_base::PaceOperationStatus::Accepted;
  expect(!a1_base::pace_collect::safety_send_requires_finish(outcome),
         "non-safety outcome must not request finish_send");
}

void test_transport_return_status_semantics() {
  expect(a1_base::pace_collect::receive_call_completed(0),
         "Recv status zero must accept the new packet");
  expect(!a1_base::pace_collect::receive_call_completed(-3),
         "negative Recv status must reject stale/invalid data");
  expect(a1_base::pace_collect::send_call_completed(0, 610),
         "successful SetSend and positive Send must complete");
  expect(!a1_base::pace_collect::send_call_completed(-1, 610),
         "failed SetSend must not complete");
  expect(!a1_base::pace_collect::send_call_completed(0, 0),
         "zero-byte Send must not complete");
  expect(!a1_base::pace_collect::send_call_completed(0, -1),
         "negative Send must not complete");
}

}  // namespace

int main() {
  test_ownership_heartbeat_requires_initial_h_and_expires();
  test_ownership_bootstrap_w_refreshes_without_unlocking();
  test_ownership_heartbeat_faults_on_f_invalid_and_eof();
  test_ownership_heartbeat_faults_on_read_error();
  test_ownership_heartbeat_faults_when_poll_byte_budget_exceeded();
  test_imu_baseline_requires_exactly_1000_finite_samples();
  test_imu_median_mad_thresholds();
  test_imu_motion_requires_ten_consecutive_samples_and_resets();
  test_tick_lock_requires_seven_identical_deltas();
  test_tick_lock_wrap_and_inconsistency_reset();
  test_tick_lock_survives_no_packet_gaps();
  test_next_control_wake_after_consumed_packet();
  test_receive_poll_budget_boundary();
  test_static_nonzero_baseline_and_three_sample_gate();
  test_median_mad_threshold_boundary();
  test_position_deadline_decision();
  test_feedback_transport_decisions();
  test_safety_send_ack_semantics();
  test_transport_return_status_semantics();
  std::cout << "PASS a1_pace_collect_support" << std::endl;
  return 0;
}
