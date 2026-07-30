#ifdef A1_DREAMWAQ_POLICY
#include "a1_dreamwaq_unitree_support.hpp"
#include "dreamwaq_policy_fp32.h"
#else
#include "a1_unitree_lowlevel_common.hpp"
#include "gogo_policy_fp32.h"
#endif
#include "unitree_legged_sdk/comm.h"
#if defined(A1_DREAMWAQ_POLICY) && !defined(A1_UNITREE_HAS_CONTROL)
#include "unitree_legged_sdk/safety.h"
#else
#include "unitree_legged_sdk/control.h"
#endif
#include "unitree_legged_sdk/quadruped.h"
#include "unitree_legged_sdk/udp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <chrono>
#include <vector>

namespace {

using UNITREE_LEGGED_SDK::LOWLEVEL;
#if defined(A1_DREAMWAQ_POLICY) && !defined(A1_UNITREE_HAS_CONTROL)
using UNITREE_LEGGED_SDK::Safety;
#else
using UNITREE_LEGGED_SDK::Control;
#endif
using UNITREE_LEGGED_SDK::LowCmd;
using UNITREE_LEGGED_SDK::LowState;
using UNITREE_LEGGED_SDK::PosStopF;
using UNITREE_LEGGED_SDK::UDP;

constexpr int kJointCount = 12;
#ifdef A1_DREAMWAQ_POLICY
constexpr int kObsDim = DREAMWAQ_HISTORY_DIM;
constexpr int kActionDim = DREAMWAQ_ACTION_DIM;
#else
constexpr int kObsDim = GOGO_RK_POLICY_OBS_DIM;
constexpr int kActionDim = GOGO_RK_POLICY_ACTION_DIM;
#endif
constexpr double kLowLevelDt = 0.002;      // Unitree SDK examples use 500 Hz.
constexpr double kPolicyDt = 0.020;        // IsaacLab sim.dt=0.005, decimation=4.
constexpr int kPolicyEveryTicks = 10;
constexpr double kPi = 3.14159265358979323846;
constexpr double kMaxAbsVx = 1.90;
constexpr double kMaxAbsVy = 0.75;
constexpr double kMaxAbsWz = 1.10;
constexpr double kLatencyOutlierRejectMs = 20.0;
constexpr double kPacePhaseFMin = 1.55;
constexpr double kPacePhaseFMax = 3.50;
constexpr double kPacePhaseGain = 1.05;
constexpr double kUnitreeOwnerCheckPeriodS = 0.25;

const std::array<const char *, kJointCount>& kJointNames =
    a1_base::unitree::unitree_joint_names();
const std::array<const char *, kJointCount>& kPolicyJointNames =
    a1_base::unitree::pace_joint_names();
const std::array<int, kJointCount>& kPolicyToMotor =
    a1_base::unitree::pace_to_unitree_motor_indices();

// IsaacLab UNITREE_A1_CFG default_joint_pos in Unitree motor order:
// left hips +0.1, right hips -0.1, front thighs 0.8, rear thighs 1.0, calves -1.5.
constexpr std::array<float, kJointCount> kDefaultMotorPos = {{
    -0.1f, 0.8f, -1.5f,
     0.1f, 0.8f, -1.5f,
    -0.1f, 1.0f, -1.5f,
     0.1f, 1.0f, -1.5f,
}};

constexpr std::array<float, kJointCount> kDefaultPolicyPos = {{
    0.1f, -0.1f, 0.1f, -0.1f,
    0.8f, 0.8f, 1.0f, 1.0f,
    -1.5f, -1.5f, -1.5f, -1.5f,
}};

constexpr std::array<float, kJointCount> kPolicyActionScale = {{
    0.25f, 0.25f, 0.25f, 0.25f,
    0.45f, 0.45f, 0.45f, 0.45f,
    0.45f, 0.45f, 0.45f, 0.45f,
}};

constexpr std::array<float, kJointCount> kMotorLowerLimit = {{
    -0.802851f, -1.047198f, -2.696534f,
    -0.802851f, -1.047198f, -2.696534f,
    -0.802851f, -1.047198f, -2.696534f,
    -0.802851f, -1.047198f, -2.696534f,
}};

constexpr std::array<float, kJointCount> kMotorUpperLimit = {{
    0.802851f, 4.188790f, -0.916298f,
    0.802851f, 4.188790f, -0.916298f,
    0.802851f, 4.188790f, -0.916298f,
    0.802851f, 4.188790f, -0.916298f,
}};

constexpr std::array<float, kJointCount> kPolicyLowerLimit = {{
    -0.802851f, -0.802851f, -0.802851f, -0.802851f,
    -1.047198f, -1.047198f, -1.047198f, -1.047198f,
    -2.696534f, -2.696534f, -2.696534f, -2.696534f,
}};

constexpr std::array<float, kJointCount> kPolicyUpperLimit = {{
    0.802851f, 0.802851f, 0.802851f, 0.802851f,
    4.188790f, 4.188790f, 4.188790f, 4.188790f,
    -0.916298f, -0.916298f, -0.916298f, -0.916298f,
}};

constexpr std::array<float, kJointCount> kDefaultKp = {{
    25.0f, 25.0f, 25.0f,
    25.0f, 25.0f, 25.0f,
    25.0f, 25.0f, 25.0f,
    25.0f, 25.0f, 25.0f,
}};

constexpr std::array<float, kJointCount> kDefaultKd = {{
    2.0f, 2.0f, 2.0f,
    2.0f, 2.0f, 2.0f,
    2.0f, 2.0f, 2.0f,
    2.0f, 2.0f, 2.0f,
}};

// Fitted encoder zero offsets from the motor-ID replay model. These are kept
// only as trace metadata; the real runtime uses Unitree encoder coordinates
// directly because policy training and LowCmd/LowState share that convention.
// Unitree motor order: FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf, RL hip/thigh/calf.
constexpr std::array<float, kJointCount> kFittedEncoderBiasMotor = {{
    0.053915866f, 0.032530420f, -0.099517889f,
    0.091497369f, 0.045333721f, -0.007150248f,
    0.098850451f, -0.053237975f, -0.099605560f,
   -0.095693141f, -0.042357266f,  0.024042465f,
}};

std::atomic<bool> g_stop_requested(false);

struct Options {
    bool execute = false;
    bool confirm = false;
    bool prime_damping = false;
    bool damping_only = false;
    bool wait_command_before_policy = false;
    double duration_s = 10.0;
    double stand_s = 3.0;
    double stand_ratio = 1.0;
    double hold_s = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double wz = 0.0;
    double kp_scale = 1.0;
    double kd_scale = 1.0;
    double target_lowpass_hz = 12.0;
    double action_rate_limit_rad_s = 0.0;
    double startup_wait_s = 2.0;
    double initial_joint_limit_margin_rad = 0.08;
    double gait_start_threshold = 0.05;
    double damping_kd = 4.0;
    std::string teleop_file;
    double teleop_poll_s = 0.05;
    double teleop_timeout_s = 0.0;
    double max_roll_rad = 0.85;
    double max_pitch_rad = 0.85;
    double max_motor_temp_c = 75.0;
    double max_tracking_error_rad = 1.20;
    int power_protect = 1;
    int log_every_policy = 25;
    bool latency_stats = false;
    int latency_log_every = 0;
    bool allow_a1_sport = false;
    std::string trace_dir;
    int trace_lowlevel_decimation = 1;
};

struct RuntimeState {
    std::array<float, kObsDim> obs{};
    std::array<float, kActionDim> action{};
    std::array<float, kActionDim> last_action{};
    std::array<float, kJointCount> q_target{};    // Algorithm coordinates, Unitree motor order.
    std::array<float, kJointCount> q_filtered{};  // Algorithm coordinates, Unitree motor order.
    std::array<float, kJointCount> stand_start{}; // Algorithm coordinates, Unitree motor order.
    double elapsed_s = 0.0;
    int low_tick = 0;
    int policy_tick = 0;
    bool initialized = false;
    bool fault = false;
    std::string fault_reason;
    uint32_t last_tick = 0;
    int stale_tick_count = 0;
    double next_teleop_poll_s = 0.0;
    long long last_teleop_mtime_ns = -1;
    double last_teleop_fresh_elapsed_s = -1.0;
    bool teleop_timeout_zeroed = false;
    int teleop_update_count = 0;
    int command_seq = 0;
    int teleop_error_count = 0;
    std::string last_teleop_error;
    bool policy_started = false;
    bool stand_complete_logged = false;
    double policy_start_elapsed_s = 0.0;
    double next_unitree_owner_check_s = 0.0;
};

struct MinMaxAccumulator {
    double min = std::numeric_limits<double>::infinity();
    double max = -std::numeric_limits<double>::infinity();
    double sum = 0.0;
    double sum_sq = 0.0;
    int count = 0;
    std::vector<double> values;

    void add(double value)
    {
        if (!std::isfinite(value)) {
            return;
        }
        min = std::min(min, value);
        max = std::max(max, value);
        sum += value;
        sum_sq += value * value;
        count += 1;
        values.push_back(value);
    }

    double mean() const
    {
        return count > 0 ? sum / static_cast<double>(count) : 0.0;
    }

    double stddev() const
    {
        if (count <= 1) {
            return 0.0;
        }
        const double m = mean();
        const double variance = std::max(0.0, sum_sq / static_cast<double>(count) - m * m);
        return std::sqrt(variance);
    }

    double percentile(double percentile_value) const
    {
        if (values.empty()) {
            return 0.0;
        }
        std::vector<double> sorted = values;
        std::sort(sorted.begin(), sorted.end());
        const double clamped = std::min(std::max(percentile_value, 0.0), 100.0);
        const double position = (clamped / 100.0) * static_cast<double>(sorted.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(position));
        const std::size_t hi = static_cast<std::size_t>(std::ceil(position));
        if (lo == hi) {
            return sorted[lo];
        }
        const double frac = position - static_cast<double>(lo);
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }
};

struct TickClockEstimator {
    bool initialized = false;
    bool fit_valid = false;
    uint32_t first_tick = 0;
    uint32_t prev_tick = 0;
    uint64_t epoch = 0;
    double first_receive_s = 0.0;
    double sum_tick_s = 0.0;
    double sum_recv_s = 0.0;
    double sum_tick_tick_s2 = 0.0;
    double sum_tick_recv_s2 = 0.0;
    double fit_slope = 1.0;
    double fit_intercept_s = 0.0;
    double last_unwrapped_tick_us = 0.0;
    int sample_count = 0;

    double unwrap_tick_us(uint32_t tick)
    {
        if (!initialized) {
            initialized = true;
            first_tick = tick;
            prev_tick = tick;
            return 0.0;
        }
        if (tick < prev_tick && prev_tick - tick > 0x80000000u) {
            epoch += 1;
        }
        prev_tick = tick;
        const uint64_t absolute_tick = (epoch << 32) + tick;
        return static_cast<double>(absolute_tick - first_tick);
    }

    bool can_estimate() const
    {
        return fit_valid && sample_count >= 20;
    }

    double receive_residual_ms(double tick_us, double receive_s) const
    {
        if (!can_estimate()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double tick_s = tick_us * 1.0e-6;
        const double receive_rel_s = receive_s - first_receive_s;
        const double predicted_receive_rel_s = fit_intercept_s + fit_slope * tick_s;
        return (receive_rel_s - predicted_receive_rel_s) * 1000.0;
    }

    void add_sample(double tick_us, double receive_s)
    {
        last_unwrapped_tick_us = tick_us;
        if (sample_count == 0) {
            first_receive_s = receive_s;
        }
        const double tick_s = tick_us * 1.0e-6;
        const double receive_rel_s = receive_s - first_receive_s;
        sum_tick_s += tick_s;
        sum_recv_s += receive_rel_s;
        sum_tick_tick_s2 += tick_s * tick_s;
        sum_tick_recv_s2 += tick_s * receive_rel_s;
        sample_count += 1;

        if (sample_count >= 2) {
            const double n = static_cast<double>(sample_count);
            const double denom = n * sum_tick_tick_s2 - sum_tick_s * sum_tick_s;
            if (std::abs(denom) > 1.0e-12) {
                fit_slope = (n * sum_tick_recv_s2 - sum_tick_s * sum_recv_s) / denom;
                fit_intercept_s = (sum_recv_s - fit_slope * sum_tick_s) / n;
                fit_valid = std::isfinite(fit_slope) && std::isfinite(fit_intercept_s);
            }
        }
    }
};

struct LatencyStats {
    bool enabled = false;
    int log_every = 0;
    int sample_count = 0;
    double last_tick_us = std::numeric_limits<double>::quiet_NaN();
    double last_receive_s = 0.0;
    MinMaxAccumulator recv_call_ms;
    MinMaxAccumulator getrecv_call_ms;
    MinMaxAccumulator receive_to_observation_ms;
    MinMaxAccumulator observation_build_ms;
    MinMaxAccumulator receive_to_send_ms;
    MinMaxAccumulator observation_to_send_ms;
    MinMaxAccumulator policy_compute_ms;
    MinMaxAccumulator setsend_send_ms;
    MinMaxAccumulator send_call_ms;
    MinMaxAccumulator loop_period_ms;
    MinMaxAccumulator sleep_late_ms;
    MinMaxAccumulator state_receive_residual_ms;
    MinMaxAccumulator lowstate_receive_period_ms;
    MinMaxAccumulator lowstate_tick_delta_raw;
    MinMaxAccumulator command_to_next_state_tick_delta_raw;
    MinMaxAccumulator command_to_next_state_receive_ms;
    TickClockEstimator tick_clock;
    bool has_last_loop_start = false;
    double last_loop_start_s = 0.0;
    bool has_last_send = false;
    double last_send_state_tick_us = 0.0;
    double last_send_time_s = 0.0;
    bool has_pending_policy_observation = false;
    std::chrono::steady_clock::time_point pending_policy_observation_time;
};

void handle_signal(int)
{
    g_stop_requested.store(true);
}

bool is_finite(float value)
{
    return std::isfinite(static_cast<double>(value));
}

float clamp_float(float value, float lo, float hi)
{
    return std::min(std::max(value, lo), hi);
}

float motor_encoder_to_algo_q(int, float q_encoder)
{
    return q_encoder;
}

float motor_algo_to_encoder_q(int, float q_algo)
{
    return q_algo;
}

double clamp_double(double value, double lo, double hi)
{
    return std::min(std::max(value, lo), hi);
}

double seconds_since(const std::chrono::steady_clock::time_point &base,
                     const std::chrono::steady_clock::time_point &now)
{
    return std::chrono::duration<double>(now - base).count();
}

double ms_between(const std::chrono::steady_clock::time_point &begin,
                  const std::chrono::steady_clock::time_point &end)
{
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void log_latency_metric(const char *name, const MinMaxAccumulator &acc)
{
    if (acc.count <= 0) {
        std::cout << "LATENCY_METRIC name=" << name << " count=0\n";
        return;
    }
    std::cout << std::fixed << std::setprecision(4)
              << "LATENCY_METRIC name=" << name
              << " count=" << acc.count
              << " mean_ms=" << acc.mean()
              << " std_ms=" << acc.stddev()
              << " p95_ms=" << acc.percentile(95.0)
              << " p99_ms=" << acc.percentile(99.0)
              << " min_ms=" << acc.min
              << " max_ms=" << acc.max
              << "\n";
}

void log_latency_summary(const LatencyStats &lat)
{
    if (!lat.enabled || lat.sample_count <= 0) {
        return;
    }
    std::cout << "LATENCY_SUMMARY samples=" << lat.sample_count
              << " note=\"host-side timings use steady_clock; LowState.tick is used only for relative arrival jitter; absolute sensor age needs clock sync\"\n";
    log_latency_metric("recv_call", lat.recv_call_ms);
    log_latency_metric("getrecv_call", lat.getrecv_call_ms);
    log_latency_metric("lowstate_receive_period", lat.lowstate_receive_period_ms);
    log_latency_metric("lowstate_tick_delta_raw", lat.lowstate_tick_delta_raw);
    log_latency_metric("state_receive_residual", lat.state_receive_residual_ms);
    log_latency_metric("receive_to_observation", lat.receive_to_observation_ms);
    log_latency_metric("observation_build", lat.observation_build_ms);
    log_latency_metric("policy_compute", lat.policy_compute_ms);
    log_latency_metric("observation_to_send", lat.observation_to_send_ms);
    log_latency_metric("receive_to_send", lat.receive_to_send_ms);
    log_latency_metric("setsend_send", lat.setsend_send_ms);
    log_latency_metric("send_call", lat.send_call_ms);
    log_latency_metric("loop_period", lat.loop_period_ms);
    log_latency_metric("sleep_late", lat.sleep_late_ms);
    log_latency_metric("cmd_send_to_next_lowstate_tick_delta_raw", lat.command_to_next_state_tick_delta_raw);
    log_latency_metric("cmd_send_to_next_lowstate_receive", lat.command_to_next_state_receive_ms);
    if (lat.tick_clock.fit_valid) {
        std::cout << std::fixed << std::setprecision(8)
                  << "LATENCY_TICK_CLOCK samples=" << lat.tick_clock.sample_count
                  << " local_seconds_per_controller_second=" << lat.tick_clock.fit_slope
                  << " local_intercept_s=" << lat.tick_clock.fit_intercept_s
                  << "\n";
    }
}

void update_latency_after_receive(LatencyStats &lat,
                                  uint32_t state_tick,
                                  bool valid_state,
                                  const std::chrono::steady_clock::time_point &base,
                                  const std::chrono::steady_clock::time_point &loop_start,
                                  const std::chrono::steady_clock::time_point &recv_begin,
                                  const std::chrono::steady_clock::time_point &recv_end,
                                  const std::chrono::steady_clock::time_point &getrecv_end)
{
    if (!lat.enabled) {
        return;
    }
    lat.sample_count += 1;
    lat.recv_call_ms.add(ms_between(recv_begin, recv_end));
    lat.getrecv_call_ms.add(ms_between(recv_end, getrecv_end));

    const double loop_start_s = seconds_since(base, loop_start);
    const double receive_s = seconds_since(base, getrecv_end);
    if (lat.has_last_loop_start) {
        lat.loop_period_ms.add((loop_start_s - lat.last_loop_start_s) * 1000.0);
    }
    lat.has_last_loop_start = true;
    lat.last_loop_start_s = loop_start_s;

    if (!valid_state) {
        return;
    }

    const double tick_us = lat.tick_clock.unwrap_tick_us(state_tick);
    if (std::isfinite(lat.last_tick_us)) {
        const double tick_delta_raw = tick_us - lat.last_tick_us;
        if (tick_delta_raw >= 0.0 && tick_delta_raw <= 10000.0) {
            lat.lowstate_tick_delta_raw.add(tick_delta_raw);
        }
        const double receive_delta_ms = (receive_s - lat.last_receive_s) * 1000.0;
        if (receive_delta_ms >= 0.0 && receive_delta_ms <= kLatencyOutlierRejectMs) {
            lat.lowstate_receive_period_ms.add(receive_delta_ms);
        }
    }
    lat.last_tick_us = tick_us;
    lat.last_receive_s = receive_s;

    const double residual_ms = lat.tick_clock.receive_residual_ms(tick_us, receive_s);
    if (std::isfinite(residual_ms) && std::abs(residual_ms) <= kLatencyOutlierRejectMs) {
        lat.state_receive_residual_ms.add(residual_ms);
    }
    lat.tick_clock.add_sample(tick_us, receive_s);

    if (lat.has_last_send && tick_us > lat.last_send_state_tick_us) {
        lat.command_to_next_state_tick_delta_raw.add(tick_us - lat.last_send_state_tick_us);
        lat.command_to_next_state_receive_ms.add((receive_s - lat.last_send_time_s) * 1000.0);
        lat.has_last_send = false;
    }
}

void maybe_log_latency_sample(const LatencyStats &lat, int low_tick)
{
    if (!lat.enabled || lat.log_every <= 0 || low_tick <= 0 || low_tick % lat.log_every != 0) {
        return;
    }
    std::cout << std::fixed << std::setprecision(4)
              << "LATENCY_SAMPLE low_tick=" << low_tick
              << " recv_call_ms=" << lat.recv_call_ms.mean()
              << " lowstate_receive_period_ms=" << lat.lowstate_receive_period_ms.mean()
              << " state_receive_residual_ms=" << lat.state_receive_residual_ms.mean()
              << " receive_to_send_ms=" << lat.receive_to_send_ms.mean()
              << " policy_compute_ms=" << lat.policy_compute_ms.mean()
              << " loop_period_ms=" << lat.loop_period_ms.mean()
              << std::endl;
}

long long monotonic_ns(const std::chrono::steady_clock::time_point &time)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               time.time_since_epoch()).count();
}

bool make_directory_recursive(const std::string &path)
{
    if (path.empty()) {
        return false;
    }
    std::string current;
    std::size_t index = 0;
    if (path[0] == '/') {
        current = "/";
        index = 1;
    }
    while (index <= path.size()) {
        const std::size_t slash = path.find('/', index);
        const std::string part = path.substr(
            index, slash == std::string::npos ? std::string::npos : slash - index);
        if (!part.empty()) {
            if (!current.empty() && current[current.size() - 1] != '/') {
                current += "/";
            }
            current += part;
            if (::mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        if (slash == std::string::npos) {
            break;
        }
        index = slash + 1;
    }
    return true;
}

std::string csv_escape(const std::string &text)
{
    bool quote = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            quote = true;
            break;
        }
    }
    if (!quote) {
        return text;
    }
    std::string out = "\"";
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '"') {
            out += "\"\"";
        } else {
            out += text[i];
        }
    }
    out += "\"";
    return out;
}

const char *stage_name(const Options &opt, const RuntimeState &rt)
{
    if (rt.fault) {
        return "fault";
    }
    if (!rt.initialized) {
        return "startup";
    }
    if (rt.elapsed_s < opt.stand_s) {
        return "stand";
    }
    const double command_norm = std::sqrt(opt.vx * opt.vx + opt.vy * opt.vy + opt.wz * opt.wz);
    if (opt.wait_command_before_policy && !rt.policy_started &&
        command_norm <= opt.gait_start_threshold) {
        return "wait_command";
    }
    if (rt.policy_started) {
        return "policy";
    }
    return "pre_policy";
}

struct PolicyTraceTimings {
    double receive_to_observation_ms = 0.0;
    double observation_build_ms = 0.0;
    double policy_compute_ms = 0.0;
};

double max_tracking_error(const RuntimeState &rt, const LowState &state);
int max_motor_temperature_c(const LowState &state);

struct TraceLogger {
    std::string dir;
    std::chrono::steady_clock::time_point base_time;
    std::ofstream lowlevel;
    std::ofstream policy;
    std::ofstream events;
    int lowlevel_sample = 0;
    int policy_sample = 0;
    int event_sample = 0;

    bool enabled() const
    {
        return lowlevel.is_open() && policy.is_open() && events.is_open();
    }

    double t_from_start_s(const std::chrono::steady_clock::time_point &time) const
    {
        return seconds_since(base_time, time);
    }

    bool open(const Options &opt,
              const std::chrono::steady_clock::time_point &base)
    {
        if (opt.trace_dir.empty()) {
            return true;
        }
        dir = opt.trace_dir;
        base_time = base;
        if (!make_directory_recursive(dir)) {
            std::cerr << "TRACE failed to create dir: " << dir
                      << " error=" << std::strerror(errno) << std::endl;
            return false;
        }
        lowlevel.open((dir + "/lowlevel_500hz.csv").c_str());
        policy.open((dir + "/policy_50hz.csv").c_str());
        events.open((dir + "/events.csv").c_str());
        if (!enabled()) {
            std::cerr << "TRACE failed to open CSV files in " << dir << std::endl;
            return false;
        }
        lowlevel << std::fixed << std::setprecision(6);
        policy << std::fixed << std::setprecision(6);
        events << std::fixed << std::setprecision(6);
        write_metadata(opt);
        write_lowlevel_header();
        write_policy_header();
        events << "event_id,mono_ns,t_from_start_s,low_tick,policy_tick,stage,state_tick,"
               << "cmd_seq,vx,vy,wz,event,message\n";
        std::cout << "TRACE dir=" << dir << std::endl;
        return true;
    }

    void write_metadata(const Options &opt)
    {
        std::ofstream meta((dir + "/metadata.txt").c_str());
#ifdef A1_DREAMWAQ_POLICY
        meta << "checkpoint=" << dreamwaq_checkpoint << "\n";
        meta << "checkpoint_sha256=" << dreamwaq_checkpoint_sha256 << "\n";
#else
        meta << "checkpoint=" << gogo_rk_policy_checkpoint << "\n";
        meta << "checksum=0x" << std::hex << GOGO_RK_POLICY_CHECKSUM << std::dec << "\n";
#endif
        meta << "trace_start_mono_ns=" << monotonic_ns(base_time) << "\n";
        meta << "policy_dt=" << kPolicyDt << "\n";
        meta << "low_dt=" << kLowLevelDt << "\n";
        meta << "kp_scale=" << opt.kp_scale << "\n";
        meta << "kd_scale=" << opt.kd_scale << "\n";
        meta << "target_lowpass_hz=" << opt.target_lowpass_hz << "\n";
        meta << "action_rate_limit_rad_s=" << opt.action_rate_limit_rad_s << "\n";
        meta << "trace_lowlevel_decimation=" << opt.trace_lowlevel_decimation << "\n";
        meta << "encoder_bias_runtime_mode=none\n";
        meta << "motor_order";
        for (int i = 0; i < kJointCount; ++i) {
            meta << "," << i << ":" << kJointNames[i];
        }
        meta << "\npolicy_order";
        for (int i = 0; i < kJointCount; ++i) {
            meta << "," << i << ":" << kPolicyJointNames[i]
                 << "->motor" << kPolicyToMotor[i];
        }
        meta << "\nfitted_encoder_bias_reference_motor";
        for (int i = 0; i < kJointCount; ++i) {
            meta << "," << kFittedEncoderBiasMotor[i];
        }
        meta << "\n";
    }

    void write_lowlevel_header()
    {
        lowlevel << "sample_id,mono_ns,t_from_start_s,low_tick,policy_tick,stage,state_tick,"
                 << "cmd_seq,vx,vy,wz,roll,pitch,yaw,"
                 << "quat_0,quat_1,quat_2,quat_3,"
                 << "gyro_0,gyro_1,gyro_2,acc_0,acc_1,acc_2,"
                 << "max_tracking_error,max_motor_temp_c";
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",q_encoder_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",q_algo_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",dq_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",tau_est_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",temp_c_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",mode_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",target_algo_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",target_encoder_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",cmd_q_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",cmd_kp_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",cmd_kd_" << i;
        for (int i = 0; i < kJointCount; ++i) lowlevel << ",fitted_bias_ref_" << i;
        lowlevel << "\n";
    }

    void write_policy_header()
    {
        policy << "sample_id,mono_ns,t_from_start_s,low_tick,policy_tick,stage,state_tick,"
               << "cmd_seq,vx,vy,wz,phase_sin,phase_cos,"
               << "receive_to_observation_ms,observation_build_ms,policy_compute_ms";
        for (int i = 0; i < kObsDim; ++i) policy << ",obs_" << i;
        for (int i = 0; i < kActionDim; ++i) policy << ",action_raw_" << i;
        for (int i = 0; i < kActionDim; ++i) policy << ",action_clipped_" << i;
        for (int i = 0; i < kJointCount; ++i) policy << ",target_algo_" << i;
        for (int i = 0; i < kJointCount; ++i) policy << ",target_filtered_algo_" << i;
        for (int i = 0; i < kJointCount; ++i) policy << ",target_encoder_" << i;
        for (int i = 0; i < kJointCount; ++i) policy << ",target_filtered_encoder_" << i;
        policy << "\n";
    }

    void log_event(const Options &opt, const RuntimeState &rt, const LowState &state,
                   const std::chrono::steady_clock::time_point &time,
                   const std::string &event, const std::string &message)
    {
        if (!enabled()) {
            return;
        }
        events << event_sample++ << "," << monotonic_ns(time) << ","
               << t_from_start_s(time) << "," << rt.low_tick << ","
               << rt.policy_tick << "," << stage_name(opt, rt) << ","
               << state.tick << "," << rt.command_seq << ","
               << opt.vx << "," << opt.vy << "," << opt.wz << ","
               << csv_escape(event) << "," << csv_escape(message) << "\n";
    }

    void log_lowlevel(const Options &opt, const RuntimeState &rt, const LowState &state,
                      const LowCmd &cmd,
                      const std::chrono::steady_clock::time_point &time)
    {
        if (!enabled() || rt.low_tick % opt.trace_lowlevel_decimation != 0) {
            return;
        }
        lowlevel << lowlevel_sample++ << "," << monotonic_ns(time) << ","
                 << t_from_start_s(time) << "," << rt.low_tick << ","
                 << rt.policy_tick << "," << stage_name(opt, rt) << ","
                 << state.tick << "," << rt.command_seq << ","
                 << opt.vx << "," << opt.vy << "," << opt.wz << ","
                 << state.imu.rpy[0] << "," << state.imu.rpy[1] << ","
                 << state.imu.rpy[2];
        for (int i = 0; i < 4; ++i) lowlevel << "," << state.imu.quaternion[i];
        for (int i = 0; i < 3; ++i) lowlevel << "," << state.imu.gyroscope[i];
        for (int i = 0; i < 3; ++i) lowlevel << "," << state.imu.accelerometer[i];
        lowlevel << "," << max_tracking_error(rt, state)
                 << "," << max_motor_temperature_c(state);
        for (int i = 0; i < kJointCount; ++i) lowlevel << "," << state.motorState[i].q;
        for (int i = 0; i < kJointCount; ++i) {
            lowlevel << "," << motor_encoder_to_algo_q(i, state.motorState[i].q);
        }
        for (int i = 0; i < kJointCount; ++i) lowlevel << "," << state.motorState[i].dq;
        for (int i = 0; i < kJointCount; ++i) lowlevel << "," << state.motorState[i].tauEst;
        for (int i = 0; i < kJointCount; ++i) {
            lowlevel << "," << static_cast<int>(state.motorState[i].temperature);
        }
        for (int i = 0; i < kJointCount; ++i) {
            lowlevel << "," << static_cast<int>(state.motorState[i].mode);
        }
        for (int i = 0; i < kJointCount; ++i) lowlevel << "," << rt.q_filtered[i];
        for (int i = 0; i < kJointCount; ++i) {
            lowlevel << "," << motor_algo_to_encoder_q(i, rt.q_filtered[i]);
        }
        for (int i = 0; i < kJointCount; ++i) lowlevel << "," << cmd.motorCmd[i].q;
        for (int i = 0; i < kJointCount; ++i) lowlevel << "," << cmd.motorCmd[i].Kp;
        for (int i = 0; i < kJointCount; ++i) lowlevel << "," << cmd.motorCmd[i].Kd;
        for (int i = 0; i < kJointCount; ++i) lowlevel << "," << kFittedEncoderBiasMotor[i];
        lowlevel << "\n";
    }

    void log_policy(const Options &opt, const RuntimeState &rt, const LowState &state,
                    const PolicyTraceTimings &timings,
                    const std::chrono::steady_clock::time_point &time)
    {
        if (!enabled()) {
            return;
        }
        policy << policy_sample++ << "," << monotonic_ns(time) << ","
               << t_from_start_s(time) << "," << rt.low_tick << ","
               << rt.policy_tick << "," << stage_name(opt, rt) << ","
               << state.tick << "," << rt.command_seq << ","
               << opt.vx << "," << opt.vy << "," << opt.wz << ","
               << rt.obs[45] << "," << rt.obs[46] << ","
               << timings.receive_to_observation_ms << ","
               << timings.observation_build_ms << ","
               << timings.policy_compute_ms;
        for (int i = 0; i < kObsDim; ++i) policy << "," << rt.obs[i];
        for (int i = 0; i < kActionDim; ++i) policy << "," << rt.action[i];
        for (int i = 0; i < kActionDim; ++i) policy << "," << rt.last_action[i];
        for (int i = 0; i < kJointCount; ++i) policy << "," << rt.q_target[i];
        for (int i = 0; i < kJointCount; ++i) policy << "," << rt.q_filtered[i];
        for (int i = 0; i < kJointCount; ++i) {
            policy << "," << motor_algo_to_encoder_q(i, rt.q_target[i]);
        }
        for (int i = 0; i < kJointCount; ++i) {
            policy << "," << motor_algo_to_encoder_q(i, rt.q_filtered[i]);
        }
        policy << "\n";
    }
};

bool parse_double_value(const char *text, const char *name, double &out)
{
    if (text == nullptr || text[0] == '\0') {
        std::cerr << "Missing numeric value for " << name << "\n";
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const double parsed = std::strtod(text, &end);
    if (end == text || *end != '\0' || errno == ERANGE || !std::isfinite(parsed)) {
        std::cerr << "Invalid numeric value for " << name << ": " << text << "\n";
        return false;
    }
    out = parsed;
    return true;
}

bool parse_int_value(const char *text, const char *name, int &out)
{
    if (text == nullptr || text[0] == '\0') {
        std::cerr << "Missing integer value for " << name << "\n";
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE ||
        parsed < std::numeric_limits<int>::min() ||
        parsed > std::numeric_limits<int>::max()) {
        std::cerr << "Invalid integer value for " << name << ": " << text << "\n";
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

bool command_is_active(const Options &opt)
{
    const double command_norm = std::sqrt(opt.vx * opt.vx + opt.vy * opt.vy + opt.wz * opt.wz);
    return command_norm > opt.gait_start_threshold;
}

bool env_double(const char *name, double fallback, double &out)
{
    const char *value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        out = fallback;
        return true;
    }
    return parse_double_value(value, name, out);
}

bool is_numeric_name(const char *text)
{
    if (text == nullptr || text[0] == '\0') {
        return false;
    }
    for (const char *p = text; *p != '\0'; ++p) {
        if (!std::isdigit(static_cast<unsigned char>(*p))) {
            return false;
        }
    }
    return true;
}

bool read_proc_argv(const char *pid_text, std::vector<std::string> &argv,
                    std::string &cmdline)
{
    const std::string path = std::string("/proc/") + pid_text + "/cmdline";
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) {
        return false;
    }
    std::string raw;
    raw.assign(std::istreambuf_iterator<char>(in),
               std::istreambuf_iterator<char>());
    argv.clear();
    std::size_t start = 0;
    while (start < raw.size()) {
        const std::size_t end = raw.find('\0', start);
        const std::size_t count =
            (end == std::string::npos) ? raw.size() - start : end - start;
        if (count > 0) {
            argv.push_back(raw.substr(start, count));
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    cmdline = raw;
    for (std::size_t i = 0; i < cmdline.size(); ++i) {
        if (cmdline[i] == '\0') {
            cmdline[i] = ' ';
        }
    }
    return !argv.empty();
}

std::string basename_arg(const std::string &arg)
{
    const std::size_t slash = arg.find_last_of('/');
    if (slash == std::string::npos) {
        return arg;
    }
    return arg.substr(slash + 1);
}

bool is_unitree_lowlevel_owner_argv(const std::vector<std::string> &argv)
{
    for (std::size_t i = 0; i < argv.size(); ++i) {
        const std::string name = basename_arg(argv[i]);
        if (name == "A1_sport" || name.find("keep_program") == 0) {
            return true;
        }
    }
    return false;
}

bool unitree_lowlevel_owner_running(std::string &owner)
{
    DIR *proc = opendir("/proc");
    if (proc == nullptr) {
        return false;
    }
    bool found = false;
    struct dirent *entry = nullptr;
    while ((entry = readdir(proc)) != nullptr) {
        if (!is_numeric_name(entry->d_name)) {
            continue;
        }
        std::vector<std::string> argv;
        std::string cmdline;
        if (!read_proc_argv(entry->d_name, argv, cmdline)) {
            continue;
        }
        if (is_unitree_lowlevel_owner_argv(argv)) {
            owner = std::string("pid=") + entry->d_name + " cmd=" + cmdline;
            found = true;
            break;
        }
    }
    closedir(proc);
    return found;
}

void check_unitree_owner_fault(const Options &opt, RuntimeState &rt)
{
    if (!opt.execute || opt.allow_a1_sport || rt.elapsed_s < rt.next_unitree_owner_check_s) {
        return;
    }
    rt.next_unitree_owner_check_s = rt.elapsed_s + kUnitreeOwnerCheckPeriodS;
    std::string owner;
    if (unitree_lowlevel_owner_running(owner)) {
        rt.fault = true;
        rt.fault_reason = std::string("Unitree low-level owner still running while RL executes: ") + owner;
    }
}

void print_usage(const char *argv0)
{
    std::cout
        << "Usage: " << argv0 << " [options]\n\n"
        << "Options:\n"
        << "  --duration SEC          Total runtime after startup, default 10\n"
        << "  --stand-sec SEC         Interpolate current q to IsaacLab default pose, default 3\n"
        << "  --stand-ratio VALUE     Fraction of default standing pose delta, default 1\n"
        << "  --hold-sec SEC          Execute-only hold after success; negative holds until signal, default 0\n"
        << "  --vx MPS                Commanded forward velocity, default env GOGO_TELEOP_VX or 0\n"
        << "  --vy MPS                Commanded lateral velocity, default env GOGO_TELEOP_VY or 0\n"
        << "  --wz RADS               Commanded yaw rate, default env GOGO_TELEOP_WZ or 0\n"
        << "  --teleop-file PATH      Poll vx/vy/wz commands from file while running\n"
        << "  --teleop-poll-sec SEC   Teleop file poll interval, default 0.05\n"
        << "  --teleop-timeout-sec SEC Zero command if teleop file is stale, 0 disables\n"
        << "  --kp-scale VALUE        Scale IsaacLab actuator kp=25, default 1\n"
        << "  --kd-scale VALUE        Scale fitted PACE actuator kd=2.0, default 1\n"
        << "  --target-lowpass-hz HZ  First-order target lowpass, 0 disables, default 12\n"
        << "  --action-rate RADS      Per-joint target rate limit, 0 disables, default 0\n"
        << "  --startup-wait SEC      Wait for first valid LowState before faulting, default 2\n"
        << "  --initial-joint-margin R  Initial q limit margin, default 0.08\n"
        << "  --gait-start-threshold VALUE  Command norm threshold for phase, default 0.05\n"
        << "  --damping-kd VALUE      Kd used for damping on fault/signal, default 4\n"
        << "  --max-roll RAD          Fault threshold, default 0.85\n"
        << "  --max-pitch RAD         Fault threshold, default 0.85\n"
        << "  --max-motor-temp-c C    Fault threshold, default 75\n"
        << "  --max-tracking-error R  Execute-only q target tracking fault, default 1.20\n"
        << "  --power-protect N       Unitree SDK PowerProtect factor 1..10, 0 disables, default 1\n"
        << "  --log-every-policy N    Print every N policy ticks, 0 disables, default 25\n"
        << "  --latency-stats         Print host/UDP/policy timing summary for delay randomization\n"
        << "  --latency-log-every N   Print a timing sample every N low-level ticks, 0 disables, default 0\n"
        << "  --trace-dir DIR         Write onboard CSV trace files into DIR, default disabled\n"
        << "  --trace-lowlevel-decimation N  Write every N low-level ticks to trace, default 1\n"
        << "  --prime-damping         During startup wait, send damping LowCmd to request feedback\n"
        << "  --damping-only          Send damping LowCmd for --duration, then exit\n"
        << "  --wait-command-before-policy  Hold standing pose until first nonzero vx/vy/wz\n"
        << "  --allow-a1-sport        Do not fault when A1_sport/keep_alive is present\n"
        << "  --execute               Send low-level position commands\n"
        << "  --confirm YES           Required with --execute\n"
        << "\n"
        << "Without --execute this program reads LowState and runs policy dry-run only.\n";
}

bool parse_args(int argc, char **argv, Options &opt)
{
    if (!env_double("GOGO_TELEOP_VX", 0.0, opt.vx)) return false;
    if (!env_double("GOGO_TELEOP_VY", 0.0, opt.vy)) return false;
    if (!env_double("GOGO_TELEOP_WZ", 0.0, opt.wz)) return false;
    const char *trace_dir_env = std::getenv("A1_RL_TRACE_DIR");
    if (trace_dir_env != nullptr && trace_dir_env[0] != '\0') {
        opt.trace_dir = trace_dir_env;
    }
    const char *trace_decimation_env = std::getenv("A1_RL_TRACE_LOWLEVEL_DECIMATION");
    if (trace_decimation_env != nullptr && trace_decimation_env[0] != '\0') {
        if (!parse_int_value(trace_decimation_env, "A1_RL_TRACE_LOWLEVEL_DECIMATION",
                             opt.trace_lowlevel_decimation)) {
            return false;
        }
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto need_value = [&](const char *name) -> const char * {
            if (i + 1 >= argc) {
                std::cerr << "Missing value after " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--execute") {
            opt.execute = true;
        } else if (arg == "--prime-damping") {
            opt.prime_damping = true;
        } else if (arg == "--damping-only") {
            opt.damping_only = true;
        } else if (arg == "--wait-command-before-policy") {
            opt.wait_command_before_policy = true;
        } else if (arg == "--allow-a1-sport") {
            opt.allow_a1_sport = true;
        } else if (arg == "--latency-stats") {
            opt.latency_stats = true;
        } else if (arg == "--confirm") {
            const char *value = need_value("--confirm");
            if (value == nullptr) return false;
            opt.confirm = std::string(value) == "YES";
        } else if (arg == "--duration") {
            const char *value = need_value("--duration");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--duration", opt.duration_s)) return false;
        } else if (arg == "--stand-sec") {
            const char *value = need_value("--stand-sec");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--stand-sec", opt.stand_s)) return false;
        } else if (arg == "--stand-ratio") {
            const char *value = need_value("--stand-ratio");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--stand-ratio", opt.stand_ratio)) return false;
        } else if (arg == "--hold-sec") {
            const char *value = need_value("--hold-sec");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--hold-sec", opt.hold_s)) return false;
        } else if (arg == "--vx") {
            const char *value = need_value("--vx");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--vx", opt.vx)) return false;
        } else if (arg == "--vy") {
            const char *value = need_value("--vy");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--vy", opt.vy)) return false;
        } else if (arg == "--wz") {
            const char *value = need_value("--wz");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--wz", opt.wz)) return false;
        } else if (arg == "--teleop-file") {
            const char *value = need_value("--teleop-file");
            if (value == nullptr) return false;
            opt.teleop_file = value;
        } else if (arg == "--teleop-poll-sec") {
            const char *value = need_value("--teleop-poll-sec");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--teleop-poll-sec", opt.teleop_poll_s)) return false;
        } else if (arg == "--teleop-timeout-sec") {
            const char *value = need_value("--teleop-timeout-sec");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--teleop-timeout-sec", opt.teleop_timeout_s)) return false;
        } else if (arg == "--kp-scale") {
            const char *value = need_value("--kp-scale");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--kp-scale", opt.kp_scale)) return false;
        } else if (arg == "--kd-scale") {
            const char *value = need_value("--kd-scale");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--kd-scale", opt.kd_scale)) return false;
        } else if (arg == "--target-lowpass-hz") {
            const char *value = need_value("--target-lowpass-hz");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--target-lowpass-hz", opt.target_lowpass_hz)) return false;
        } else if (arg == "--action-rate") {
            const char *value = need_value("--action-rate");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--action-rate", opt.action_rate_limit_rad_s)) return false;
        } else if (arg == "--startup-wait") {
            const char *value = need_value("--startup-wait");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--startup-wait", opt.startup_wait_s)) return false;
        } else if (arg == "--initial-joint-margin") {
            const char *value = need_value("--initial-joint-margin");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--initial-joint-margin", opt.initial_joint_limit_margin_rad)) return false;
        } else if (arg == "--gait-start-threshold") {
            const char *value = need_value("--gait-start-threshold");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--gait-start-threshold", opt.gait_start_threshold)) return false;
        } else if (arg == "--damping-kd") {
            const char *value = need_value("--damping-kd");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--damping-kd", opt.damping_kd)) return false;
        } else if (arg == "--max-roll") {
            const char *value = need_value("--max-roll");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--max-roll", opt.max_roll_rad)) return false;
        } else if (arg == "--max-pitch") {
            const char *value = need_value("--max-pitch");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--max-pitch", opt.max_pitch_rad)) return false;
        } else if (arg == "--max-motor-temp-c") {
            const char *value = need_value("--max-motor-temp-c");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--max-motor-temp-c", opt.max_motor_temp_c)) return false;
        } else if (arg == "--max-tracking-error") {
            const char *value = need_value("--max-tracking-error");
            if (value == nullptr) return false;
            if (!parse_double_value(value, "--max-tracking-error", opt.max_tracking_error_rad)) return false;
        } else if (arg == "--power-protect") {
            const char *value = need_value("--power-protect");
            if (value == nullptr) return false;
            if (!parse_int_value(value, "--power-protect", opt.power_protect)) return false;
        } else if (arg == "--log-every-policy") {
            const char *value = need_value("--log-every-policy");
            if (value == nullptr) return false;
            if (!parse_int_value(value, "--log-every-policy", opt.log_every_policy)) return false;
        } else if (arg == "--latency-log-every") {
            const char *value = need_value("--latency-log-every");
            if (value == nullptr) return false;
            if (!parse_int_value(value, "--latency-log-every", opt.latency_log_every)) return false;
        } else if (arg == "--trace-dir") {
            const char *value = need_value("--trace-dir");
            if (value == nullptr) return false;
            opt.trace_dir = value;
        } else if (arg == "--trace-lowlevel-decimation") {
            const char *value = need_value("--trace-lowlevel-decimation");
            if (value == nullptr) return false;
            if (!parse_int_value(value, "--trace-lowlevel-decimation",
                                 opt.trace_lowlevel_decimation)) return false;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return false;
        }
    }

    if (opt.execute && !opt.confirm) {
        std::cerr << "--execute requires --confirm YES\n";
        return false;
    }
    if (opt.damping_only && !opt.execute) {
        std::cerr << "--damping-only requires --execute --confirm YES\n";
        return false;
    }
    if (opt.duration_s <= 0.0 || opt.stand_s < 0.0) {
        std::cerr << "Invalid duration or stand-sec\n";
        return false;
    }
    if (opt.stand_ratio < 0.0 || opt.stand_ratio > 1.0) {
        std::cerr << "Invalid stand-ratio\n";
        return false;
    }
    if (opt.hold_s > 3600.0) {
        std::cerr << "Invalid hold-sec\n";
        return false;
    }
    if (std::abs(opt.vx) > kMaxAbsVx || std::abs(opt.vy) > kMaxAbsVy || std::abs(opt.wz) > kMaxAbsWz) {
        std::cerr << "Velocity command outside guarded range: "
                  << "|vx|<=" << kMaxAbsVx << " |vy|<=" << kMaxAbsVy
                  << " |wz|<=" << kMaxAbsWz << "\n";
        return false;
    }
    if (opt.kp_scale < 0.0 || opt.kp_scale > 1.5 || opt.kd_scale < 0.0 || opt.kd_scale > 4.0) {
        std::cerr << "Invalid kp/kd scale\n";
        return false;
    }
    if (opt.target_lowpass_hz < 0.0 || opt.target_lowpass_hz > 100.0) {
        std::cerr << "Invalid target-lowpass-hz\n";
        return false;
    }
    if (opt.action_rate_limit_rad_s < 0.0 || opt.action_rate_limit_rad_s > 40.0) {
        std::cerr << "Invalid action-rate\n";
        return false;
    }
    if (opt.startup_wait_s < 0.0 || opt.startup_wait_s > 10.0) {
        std::cerr << "Invalid startup-wait\n";
        return false;
    }
    if (opt.initial_joint_limit_margin_rad < 0.0 || opt.initial_joint_limit_margin_rad > 0.20) {
        std::cerr << "Invalid initial-joint-margin\n";
        return false;
    }
    if (opt.gait_start_threshold < 0.0 || opt.gait_start_threshold > 1.0) {
        std::cerr << "Invalid gait-start-threshold\n";
        return false;
    }
    if (opt.damping_kd < 0.0 || opt.damping_kd > 10.0) {
        std::cerr << "Invalid damping-kd\n";
        return false;
    }
    if (opt.teleop_poll_s <= 0.0 || opt.teleop_poll_s > 1.0) {
        std::cerr << "Invalid teleop-poll-sec\n";
        return false;
    }
    if (opt.teleop_timeout_s < 0.0 || opt.teleop_timeout_s > 30.0) {
        std::cerr << "Invalid teleop-timeout-sec\n";
        return false;
    }
    if (opt.max_roll_rad <= 0.0 || opt.max_roll_rad > 1.5 ||
        opt.max_pitch_rad <= 0.0 || opt.max_pitch_rad > 1.5) {
        std::cerr << "Invalid roll/pitch fault threshold\n";
        return false;
    }
    if (opt.max_motor_temp_c <= 0.0 || opt.max_motor_temp_c > 100.0) {
        std::cerr << "Invalid max-motor-temp-c\n";
        return false;
    }
    if (opt.max_tracking_error_rad <= 0.0 || opt.max_tracking_error_rad > 2.0) {
        std::cerr << "Invalid max-tracking-error\n";
        return false;
    }
    if (opt.power_protect < 0 || opt.power_protect > 10) {
        std::cerr << "Invalid power-protect factor; expected 0..10\n";
        return false;
    }
    if (opt.log_every_policy < 0) {
        std::cerr << "Invalid log-every-policy\n";
        return false;
    }
    if (opt.latency_log_every < 0) {
        std::cerr << "Invalid latency-log-every\n";
        return false;
    }
    if (opt.trace_lowlevel_decimation <= 0 || opt.trace_lowlevel_decimation > 1000) {
        std::cerr << "Invalid trace-lowlevel-decimation\n";
        return false;
    }
    return true;
}

void check_low_state_freshness(const LowState &state, RuntimeState &rt)
{
    std::string reason;
    if (!a1_base::unitree::check_low_state_tick_freshness(
            state.tick, rt.initialized, rt.last_tick, rt.stale_tick_count, 100,
            reason)) {
        rt.fault = true;
        rt.fault_reason = reason;
    }
}

bool parse_teleop_token_value(const std::string &text, double &out)
{
    if (text.empty()) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(parsed)) {
        return false;
    }
    out = parsed;
    return true;
}

bool teleop_file_mtime_ns(const std::string &path, long long &mtime_ns, std::string &reason)
{
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        reason = "cannot stat teleop file: " + std::string(std::strerror(errno));
        return false;
    }
    mtime_ns = static_cast<long long>(st.st_mtim.tv_sec) * 1000000000LL +
               static_cast<long long>(st.st_mtim.tv_nsec);
    return true;
}

bool read_teleop_file(const std::string &path, double &vx, double &vy, double &wz, std::string &reason)
{
    std::ifstream input(path);
    if (!input) {
        reason = "cannot open teleop file";
        return false;
    }

    std::string first;
    if (!(input >> first)) {
        reason = "empty teleop file";
        return false;
    }

    auto assign_key_value = [&](const std::string &key, double value) -> bool {
        if (key == "vx") {
            vx = value;
            return true;
        }
        if (key == "vy") {
            vy = value;
            return true;
        }
        if (key == "wz") {
            wz = value;
            return true;
        }
        return false;
    };

    double parsed = 0.0;
    if (parse_teleop_token_value(first, parsed)) {
        vx = parsed;
        if (!(input >> vy >> wz) || !std::isfinite(vy) || !std::isfinite(wz)) {
            reason = "expected teleop format: vx vy wz";
            return false;
        }
    } else {
        auto parse_token = [&](const std::string &token) -> bool {
            const std::size_t eq = token.find('=');
            if (eq != std::string::npos) {
                const std::string key = token.substr(0, eq);
                const std::string value_text = token.substr(eq + 1);
                double value = 0.0;
                if (!parse_teleop_token_value(value_text, value)) {
                    reason = "invalid teleop value for " + key;
                    return false;
                }
                if (!assign_key_value(key, value)) {
                    reason = "unknown teleop key: " + key;
                    return false;
                }
                return true;
            }

            std::string value_text;
            if (!(input >> value_text)) {
                reason = "missing teleop value for " + token;
                return false;
            }
            double value = 0.0;
            if (!parse_teleop_token_value(value_text, value)) {
                reason = "invalid teleop value for " + token;
                return false;
            }
            if (!assign_key_value(token, value)) {
                reason = "unknown teleop key: " + token;
                return false;
            }
            return true;
        };

        if (!parse_token(first)) {
            return false;
        }
        std::string token;
        while (input >> token) {
            if (!parse_token(token)) {
                return false;
            }
        }
    }

    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(wz)) {
        reason = "non-finite teleop command";
        return false;
    }
    vx = clamp_double(vx, -kMaxAbsVx, kMaxAbsVx);
    vy = clamp_double(vy, -kMaxAbsVy, kMaxAbsVy);
    wz = clamp_double(wz, -kMaxAbsWz, kMaxAbsWz);
    return true;
}

void poll_teleop_file(Options &opt, RuntimeState &rt)
{
    if (opt.teleop_file.empty() || rt.elapsed_s < rt.next_teleop_poll_s) {
        return;
    }
    rt.next_teleop_poll_s = rt.elapsed_s + opt.teleop_poll_s;

    double vx = opt.vx;
    double vy = opt.vy;
    double wz = opt.wz;
    std::string reason;
    long long mtime_ns = -1;
    if (opt.teleop_timeout_s > 0.0 &&
        !teleop_file_mtime_ns(opt.teleop_file, mtime_ns, reason)) {
        if (reason != rt.last_teleop_error || rt.teleop_error_count % 50 == 0) {
            std::cerr << "TELEOP ignored: " << reason << " path=" << opt.teleop_file << std::endl;
        }
        rt.last_teleop_error = reason;
        rt.teleop_error_count += 1;
        return;
    }
    if (!read_teleop_file(opt.teleop_file, vx, vy, wz, reason)) {
        if (reason != rt.last_teleop_error || rt.teleop_error_count % 50 == 0) {
            std::cerr << "TELEOP ignored: " << reason << " path=" << opt.teleop_file << std::endl;
        }
        rt.last_teleop_error = reason;
        rt.teleop_error_count += 1;
        return;
    }

    if (opt.teleop_timeout_s > 0.0) {
        if (mtime_ns != rt.last_teleop_mtime_ns) {
            rt.last_teleop_mtime_ns = mtime_ns;
            rt.last_teleop_fresh_elapsed_s = rt.elapsed_s;
            rt.teleop_timeout_zeroed = false;
        } else if (rt.last_teleop_fresh_elapsed_s >= 0.0 &&
                   rt.elapsed_s - rt.last_teleop_fresh_elapsed_s > opt.teleop_timeout_s) {
            vx = 0.0;
            vy = 0.0;
            wz = 0.0;
            if (!rt.teleop_timeout_zeroed) {
                std::cout << std::fixed << std::setprecision(4)
                          << "TELEOP timeout after " << opt.teleop_timeout_s
                          << " s, zeroing command" << std::endl;
            }
            rt.teleop_timeout_zeroed = true;
        }
    }

    const bool changed = std::abs(vx - opt.vx) > 1.0e-6 ||
                         std::abs(vy - opt.vy) > 1.0e-6 ||
                         std::abs(wz - opt.wz) > 1.0e-6;
    opt.vx = vx;
    opt.vy = vy;
    opt.wz = wz;
    rt.last_teleop_error.clear();
    if (changed) {
        rt.teleop_update_count += 1;
        rt.command_seq += 1;
        std::cout << std::fixed << std::setprecision(4)
                  << "TELEOP update=" << rt.teleop_update_count
                  << " vx=" << opt.vx
                  << " vy=" << opt.vy
                  << " wz=" << opt.wz
                  << std::endl;
    }
}

std::array<float, 3> projected_gravity_from_quat(const float q[4])
{
    const double w = q[0];
    const double x = q[1];
    const double y = q[2];
    const double z = q[3];
    const double norm = std::sqrt(w * w + x * x + y * y + z * z);
    if (norm < 1.0e-6) {
        return {{0.0f, 0.0f, -1.0f}};
    }
    const double nw = w / norm;
    const double nx = x / norm;
    const double ny = y / norm;
    const double nz = z / norm;

    // R^T * world_gravity_unit, with world gravity along -Z.
    const double gx = 2.0 * (nx * nz - nw * ny);
    const double gy = 2.0 * (ny * nz + nw * nx);
    const double gz = 1.0 - 2.0 * (nx * nx + ny * ny);
    return {{static_cast<float>(-gx), static_cast<float>(-gy), static_cast<float>(-gz)}};
}

void update_phase(const Options &opt, RuntimeState &rt, float &phase_sin, float &phase_cos)
{
    const double command_norm = std::sqrt(opt.vx * opt.vx + opt.vy * opt.vy);
    if (!command_is_active(opt)) {
        phase_sin = 0.0f;
        phase_cos = 1.0f;
        return;
    }
    const double frequency = clamp_double(
        kPacePhaseFMin + kPacePhaseGain * (command_norm + 0.35 * std::abs(opt.wz)),
        kPacePhaseFMin,
        kPacePhaseFMax);
    const double phase = std::fmod(rt.elapsed_s * frequency, 1.0);
    const double angle = 2.0 * kPi * phase;
    phase_sin = static_cast<float>(std::sin(angle));
    phase_cos = static_cast<float>(std::cos(angle));
}

void build_observation(const Options &opt, const LowState &state, RuntimeState &rt)
{
#ifdef A1_DREAMWAQ_POLICY
    std::array<float, DREAMWAQ_OBS_DIM> frame{};
    int cursor = 0;
    for (int i = 0; i < 3; ++i) frame[cursor++] = 0.25f * state.imu.gyroscope[i];
    const std::array<float, 3> gravity = projected_gravity_from_quat(state.imu.quaternion);
    for (int i = 0; i < 3; ++i) frame[cursor++] = gravity[i];
    frame[cursor++] = static_cast<float>(2.0 * opt.vx);
    frame[cursor++] = static_cast<float>(2.0 * opt.vy);
    frame[cursor++] = static_cast<float>(0.25 * opt.wz);
    for (int policy_i = 0; policy_i < kJointCount; ++policy_i) {
        const int motor_i = kPolicyToMotor[policy_i];
        const float q_algo = motor_encoder_to_algo_q(motor_i, state.motorState[motor_i].q);
        frame[cursor++] = q_algo - kDefaultPolicyPos[policy_i];
    }
    for (int policy_i = 0; policy_i < kJointCount; ++policy_i) {
        const int motor_i = kPolicyToMotor[policy_i];
        frame[cursor++] = 0.05f * state.motorState[motor_i].dq;
    }
    for (int i = 0; i < kActionDim; ++i) frame[cursor++] = rt.last_action[i];
    if (rt.policy_tick == 0) {
        for (int history_i = 0; history_i < DREAMWAQ_HISTORY_LENGTH; ++history_i)
            std::copy(frame.begin(), frame.end(), rt.obs.begin() + history_i * DREAMWAQ_OBS_DIM);
    } else {
        std::move(rt.obs.begin() + DREAMWAQ_OBS_DIM, rt.obs.end(), rt.obs.begin());
        std::copy(frame.begin(), frame.end(), rt.obs.end() - DREAMWAQ_OBS_DIM);
    }
#else
    int cursor = 0;
    const std::array<float, 3> gravity = projected_gravity_from_quat(state.imu.quaternion);
    for (int i = 0; i < 3; ++i) rt.obs[cursor++] = gravity[i];
    for (int i = 0; i < 3; ++i) rt.obs[cursor++] = state.imu.gyroscope[i];
    for (int policy_i = 0; policy_i < kJointCount; ++policy_i) {
        const int motor_i = kPolicyToMotor[policy_i];
        const float q_algo = motor_encoder_to_algo_q(motor_i, state.motorState[motor_i].q);
        rt.obs[cursor++] = q_algo - kDefaultPolicyPos[policy_i];
    }
    for (int policy_i = 0; policy_i < kJointCount; ++policy_i) {
        const int motor_i = kPolicyToMotor[policy_i];
        rt.obs[cursor++] = state.motorState[motor_i].dq;
    }
    for (int i = 0; i < kActionDim; ++i) {
        rt.obs[cursor++] = rt.last_action[i];
    }
    rt.obs[cursor++] = static_cast<float>(opt.vx);
    rt.obs[cursor++] = static_cast<float>(opt.vy);
    rt.obs[cursor++] = static_cast<float>(opt.wz);
    float phase_sin = 0.0f;
    float phase_cos = 1.0f;
    update_phase(opt, rt, phase_sin, phase_cos);
    rt.obs[cursor++] = phase_sin;
    rt.obs[cursor++] = phase_cos;
#endif
}

void compute_policy_targets(const Options &opt, RuntimeState &rt)
{
#ifdef A1_DREAMWAQ_POLICY
    dreamwaq_policy_run(rt.obs.data(), rt.action.data());
#else
    gogo_rk_policy_run(rt.obs.data(), rt.action.data());
#endif

    const double max_delta = opt.action_rate_limit_rad_s * kPolicyDt;
    for (int policy_i = 0; policy_i < kJointCount; ++policy_i) {
        const int motor_i = kPolicyToMotor[policy_i];
        if (!is_finite(rt.action[policy_i])) {
            rt.fault = true;
            rt.fault_reason = std::string("non-finite policy action at ") + kPolicyJointNames[policy_i];
            return;
        }
        const float action = clamp_float(rt.action[policy_i], -1.0f, 1.0f);
        const float raw_target = kDefaultPolicyPos[policy_i] + kPolicyActionScale[policy_i] * action;
        const float limited_target = clamp_float(raw_target, kPolicyLowerLimit[policy_i],
                                                 kPolicyUpperLimit[policy_i]);
        if (!is_finite(limited_target)) {
            rt.fault = true;
            rt.fault_reason = std::string("non-finite q target at ") + kPolicyJointNames[policy_i];
            return;
        }
        if (opt.action_rate_limit_rad_s > 0.0) {
            const double delta = clamp_double(limited_target - rt.q_target[motor_i], -max_delta, max_delta);
            rt.q_target[motor_i] = static_cast<float>(rt.q_target[motor_i] + delta);
        } else {
            rt.q_target[motor_i] = limited_target;
        }
        rt.last_action[policy_i] = action;
    }
}

void update_filtered_targets(const Options &opt, RuntimeState &rt)
{
    if (opt.target_lowpass_hz <= 0.0) {
        rt.q_filtered = rt.q_target;
        return;
    }
    const double rc = 1.0 / (2.0 * kPi * opt.target_lowpass_hz);
    const double alpha = kLowLevelDt / (rc + kLowLevelDt);
    for (int i = 0; i < kJointCount; ++i) {
        rt.q_filtered[i] = static_cast<float>(rt.q_filtered[i] + alpha * (rt.q_target[i] - rt.q_filtered[i]));
    }
}

void write_position_command(const Options &opt, RuntimeState &rt, LowCmd &cmd)
{
    for (int i = 0; i < 20; ++i) {
        cmd.motorCmd[i].mode = 0x0A;
        cmd.motorCmd[i].q = static_cast<float>(PosStopF);
        cmd.motorCmd[i].dq = 0.0f;
        cmd.motorCmd[i].Kp = 0.0f;
        cmd.motorCmd[i].Kd = 0.0f;
        cmd.motorCmd[i].tau = 0.0f;
    }
    for (int i = 0; i < kJointCount; ++i) {
        cmd.motorCmd[i].mode = 0x0A;
        cmd.motorCmd[i].q = motor_algo_to_encoder_q(i, rt.q_filtered[i]);
        cmd.motorCmd[i].dq = 0.0f;
        cmd.motorCmd[i].Kp = static_cast<float>(kDefaultKp[i] * opt.kp_scale);
        cmd.motorCmd[i].Kd = static_cast<float>(kDefaultKd[i] * opt.kd_scale);
        cmd.motorCmd[i].tau = 0.0f;
    }
}

void initialize_runtime(const LowState &state, RuntimeState &rt)
{
    for (int i = 0; i < kJointCount; ++i) {
        const float q_algo = motor_encoder_to_algo_q(i, state.motorState[i].q);
        rt.stand_start[i] = q_algo;
        rt.q_target[i] = q_algo;
        rt.q_filtered[i] = q_algo;
        rt.last_action[i] = 0.0f;
    }
    rt.low_tick = 0;
    rt.policy_tick = 0;
    rt.last_tick = state.tick;
    rt.stale_tick_count = 0;
    rt.initialized = true;
}

void update_stand_interpolation(const Options &opt, RuntimeState &rt)
{
    if (rt.elapsed_s >= opt.stand_s || opt.stand_s <= 1.0e-6) {
        return;
    }
    const double ratio = clamp_double(rt.elapsed_s / opt.stand_s, 0.0, 1.0);
    const double smooth = ratio * ratio * (3.0 - 2.0 * ratio);
    for (int i = 0; i < kJointCount; ++i) {
        const double target = rt.stand_start[i] * (1.0 - smooth) + kDefaultMotorPos[i] * smooth;
        const double scaled = rt.stand_start[i] + (target - rt.stand_start[i]) * opt.stand_ratio;
        rt.q_target[i] = static_cast<float>(clamp_double(scaled, kMotorLowerLimit[i], kMotorUpperLimit[i]));
    }
}

void check_runtime_faults(const Options &opt, const LowState &state, RuntimeState &rt)
{
    if (std::abs(state.imu.rpy[0]) > opt.max_roll_rad) {
        std::ostringstream oss;
        oss << "roll limit exceeded: " << state.imu.rpy[0] << " rad";
        rt.fault = true;
        rt.fault_reason = oss.str();
        return;
    }
    if (std::abs(state.imu.rpy[1]) > opt.max_pitch_rad) {
        std::ostringstream oss;
        oss << "pitch limit exceeded: " << state.imu.rpy[1] << " rad";
        rt.fault = true;
        rt.fault_reason = oss.str();
        return;
    }
    for (int i = 0; i < kJointCount; ++i) {
        const float q_encoder = state.motorState[i].q;
        const float q_algo = motor_encoder_to_algo_q(i, q_encoder);
        if (q_algo < kMotorLowerLimit[i] - 0.10f || q_algo > kMotorUpperLimit[i] + 0.10f) {
            std::ostringstream oss;
            oss << "joint position outside guard: " << kJointNames[i]
                << " q_algo=" << q_algo << " q_encoder=" << q_encoder
                << " fitted_bias_ref=" << kFittedEncoderBiasMotor[i];
            rt.fault = true;
            rt.fault_reason = oss.str();
            return;
        }
        const int temp_c = static_cast<int>(state.motorState[i].temperature);
        if (temp_c > opt.max_motor_temp_c) {
            std::ostringstream oss;
            oss << "motor temperature outside guard: " << kJointNames[i] << " temp_c=" << temp_c;
            rt.fault = true;
            rt.fault_reason = oss.str();
            return;
        }
        if (opt.execute && rt.initialized) {
            const double error = std::abs(static_cast<double>(rt.q_filtered[i]) - static_cast<double>(q_algo));
            if (error > opt.max_tracking_error_rad) {
                std::ostringstream oss;
                oss << "tracking error outside guard: " << kJointNames[i]
                    << " err=" << error << " q_algo=" << q_algo
                    << " q_encoder=" << q_encoder
                    << " target_algo=" << rt.q_filtered[i]
                    << " target_encoder=" << motor_algo_to_encoder_q(i, rt.q_filtered[i]);
                rt.fault = true;
                rt.fault_reason = oss.str();
                return;
            }
        }
    }
}

double max_tracking_error(const RuntimeState &rt, const LowState &state)
{
    double max_error = 0.0;
    for (int i = 0; i < kJointCount; ++i) {
        const float q_algo = motor_encoder_to_algo_q(i, state.motorState[i].q);
        const double error = std::abs(static_cast<double>(rt.q_filtered[i]) -
                                      static_cast<double>(q_algo));
        max_error = std::max(max_error, error);
    }
    return max_error;
}

int max_motor_temperature_c(const LowState &state)
{
    int max_temp = std::numeric_limits<int>::min();
    for (int i = 0; i < kJointCount; ++i) {
        max_temp = std::max(max_temp, static_cast<int>(state.motorState[i].temperature));
    }
    return max_temp;
}

void log_joint_summary(const RuntimeState &rt, const LowState &state)
{
    std::cout << std::fixed << std::setprecision(4)
              << "FINAL elapsed=" << rt.elapsed_s
              << " low_tick=" << rt.low_tick
              << " policy_tick=" << rt.policy_tick
              << " max_tracking_error=" << max_tracking_error(rt, state)
              << " max_motor_temp_c=" << max_motor_temperature_c(state)
              << " roll=" << state.imu.rpy[0]
              << " pitch=" << state.imu.rpy[1]
              << std::endl;
    for (int i = 0; i < kJointCount; ++i) {
        const float q_encoder = state.motorState[i].q;
        const float q_algo = motor_encoder_to_algo_q(i, q_encoder);
        const float target_encoder = motor_algo_to_encoder_q(i, rt.q_filtered[i]);
        std::cout << std::fixed << std::setprecision(4)
                  << "JOINT " << kJointNames[i]
                  << " q_encoder=" << q_encoder
                  << " q_algo=" << q_algo
                  << " dq=" << state.motorState[i].dq
                  << " target_algo=" << rt.q_filtered[i]
                  << " target_encoder=" << target_encoder
                  << " err_algo=" << (rt.q_filtered[i] - q_algo)
                  << " fitted_bias_ref=" << kFittedEncoderBiasMotor[i]
                  << " temp_c=" << static_cast<int>(state.motorState[i].temperature)
                  << std::endl;
    }
}

void log_mapping()
{
    std::cout << "policy_to_motor_mapping:";
    for (int policy_i = 0; policy_i < kJointCount; ++policy_i) {
        const int motor_i = kPolicyToMotor[policy_i];
        std::cout << " " << policy_i << ":" << kPolicyJointNames[policy_i]
                  << "->" << motor_i << ":" << kJointNames[motor_i]
                  << "(fitted_bias_ref=" << kFittedEncoderBiasMotor[motor_i] << ")";
    }
    std::cout << "\n";
}

bool check_initial_pose(const Options &opt, const LowState &state, RuntimeState &rt)
{
    for (int i = 0; i < kJointCount; ++i) {
        const float q_encoder = state.motorState[i].q;
        const float q_algo = motor_encoder_to_algo_q(i, q_encoder);
        const double margin = opt.initial_joint_limit_margin_rad;
        if (q_algo < kMotorLowerLimit[i] - margin || q_algo > kMotorUpperLimit[i] + margin) {
            std::ostringstream oss;
            oss << "initial joint outside A1 limit margin: " << kJointNames[i]
                << " q_algo=" << q_algo << " q_encoder=" << q_encoder
                << " fitted_bias_ref=" << kFittedEncoderBiasMotor[i] << " margin=" << margin;
            rt.fault = true;
            rt.fault_reason = oss.str();
            return false;
        }
    }
    return true;
}

void log_policy_state(const RuntimeState &rt, const LowState &state)
{
    std::ostringstream oss;
    const float q0_encoder = state.motorState[0].q;
    const float q0_algo = motor_encoder_to_algo_q(0, q0_encoder);
    oss << std::fixed << std::setprecision(4)
        << "POLICY tick=" << rt.policy_tick
        << " t=" << rt.elapsed_s
        << " q0_encoder=" << q0_encoder
        << " q0_algo=" << q0_algo
        << " tgt0_algo=" << rt.q_target[0]
        << " tgt0_encoder=" << motor_algo_to_encoder_q(0, rt.q_target[0])
        << " act0=" << rt.action[0]
        << " max_err=" << max_tracking_error(rt, state)
        << " max_temp_c=" << max_motor_temperature_c(state)
        << " rpy=[" << state.imu.rpy[0] << "," << state.imu.rpy[1] << "," << state.imu.rpy[2] << "]"
        << " obs_g=[" << rt.obs[0] << "," << rt.obs[1] << "," << rt.obs[2] << "]"
        << " cmd=[" << rt.obs[42] << "," << rt.obs[43] << "," << rt.obs[44] << "]"
        << " phase=[" << rt.obs[45] << "," << rt.obs[46] << "]";
    std::cout << oss.str() << std::endl;
}

int run_damping_only(const Options &opt, UDP &udp, LowCmd &cmd)
{
    a1_base::unitree::write_damping_command(
        cmd, static_cast<float>(opt.damping_kd));
    const auto start = std::chrono::steady_clock::now();
    auto next_tick = start;
    int tick = 0;
    LowState state = {};
    LatencyStats latency;
    latency.enabled = opt.latency_stats;
    latency.log_every = opt.latency_log_every;
    std::cout << "DAMPING_ONLY duration=" << opt.duration_s
              << " damping_kd=" << opt.damping_kd << std::endl;
    while (!g_stop_requested.load()) {
        const auto loop_start = std::chrono::steady_clock::now();
        const auto recv_begin = loop_start;
        udp.Recv();
        const auto recv_end = std::chrono::steady_clock::now();
        udp.GetRecv(state);
        const auto getrecv_end = std::chrono::steady_clock::now();
        std::string reason;
        const bool state_valid =
            a1_base::unitree::validate_low_state(state, reason);
        update_latency_after_receive(latency, state.tick, state_valid, start, loop_start,
                                     recv_begin, recv_end, getrecv_end);
        const auto send_begin = std::chrono::steady_clock::now();
        udp.SetSend(cmd);
        const auto send_call_begin = std::chrono::steady_clock::now();
        udp.Send();
        const auto send_end = std::chrono::steady_clock::now();
        if (latency.enabled) {
            latency.setsend_send_ms.add(ms_between(send_begin, send_end));
            latency.send_call_ms.add(ms_between(send_call_begin, send_end));
            latency.receive_to_send_ms.add(ms_between(getrecv_end, send_end));
            if (std::isfinite(latency.last_tick_us)) {
                latency.has_last_send = true;
                latency.last_send_state_tick_us = latency.last_tick_us;
                latency.last_send_time_s = seconds_since(start, send_end);
            }
        }
        ++tick;
        maybe_log_latency_sample(latency, tick);

        const double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        if (elapsed_s >= opt.duration_s) {
            break;
        }
        next_tick += std::chrono::microseconds(static_cast<int>(kLowLevelDt * 1000000.0));
        std::this_thread::sleep_until(next_tick);
        if (latency.enabled) {
            const double late_ms = ms_between(next_tick, std::chrono::steady_clock::now());
            if (late_ms > 0.0 && late_ms <= kLatencyOutlierRejectMs) {
                latency.sleep_late_ms.add(late_ms);
            }
        }
    }
    log_latency_summary(latency);
    std::cout << "PASS damping-only finished ticks=" << tick << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char **argv)
{
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        return 2;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::cout << "Gogo A1 real policy runtime\n"
#ifdef A1_DREAMWAQ_POLICY
              << "checkpoint=" << dreamwaq_checkpoint << "\n"
              << "checkpoint_sha256=" << dreamwaq_checkpoint_sha256 << "\n"
#else
              << "checkpoint=" << gogo_rk_policy_checkpoint << "\n"
              << "checksum=0x" << std::hex << GOGO_RK_POLICY_CHECKSUM << std::dec << "\n"
#endif
              << "mode=" << (opt.execute ? "EXECUTE" : "DRY_RUN")
              << (opt.damping_only ? "_DAMPING_ONLY" : "")
              << " vx=" << opt.vx << " vy=" << opt.vy << " wz=" << opt.wz << "\n"
              << "stand_sec=" << opt.stand_s << " stand_ratio=" << opt.stand_ratio
              << " hold_sec=" << opt.hold_s << "\n"
              << "policy_dt=" << kPolicyDt << " low_dt=" << kLowLevelDt
              << " kp_scale=" << opt.kp_scale << " kd_scale=" << opt.kd_scale << "\n"
              << "target_lowpass_hz=" << opt.target_lowpass_hz
              << " action_rate=" << opt.action_rate_limit_rad_s
              << " phase_f_min=" << kPacePhaseFMin
              << " phase_f_max=" << kPacePhaseFMax
              << " phase_gain=" << kPacePhaseGain << "\n"
              << "startup_wait=" << opt.startup_wait_s
              << " initial_joint_margin=" << opt.initial_joint_limit_margin_rad
              << " prime_damping=" << (opt.prime_damping ? "yes" : "no")
              << " gait_start_threshold=" << opt.gait_start_threshold
              << " damping_kd=" << opt.damping_kd << "\n"
              << "teleop_file=" << (opt.teleop_file.empty() ? "(none)" : opt.teleop_file)
              << " teleop_poll_sec=" << opt.teleop_poll_s
              << " teleop_timeout_sec=" << opt.teleop_timeout_s << "\n"
              << "wait_command_before_policy=" << (opt.wait_command_before_policy ? "yes" : "no")
              << " allow_a1_sport=" << (opt.allow_a1_sport ? "yes" : "no")
              << " latency_stats=" << (opt.latency_stats ? "yes" : "no")
              << " latency_log_every=" << opt.latency_log_every << "\n"
              << "trace_dir=" << (opt.trace_dir.empty() ? "(none)" : opt.trace_dir)
              << " trace_lowlevel_decimation=" << opt.trace_lowlevel_decimation << "\n"
              << "guards: max_roll=" << opt.max_roll_rad
              << " max_pitch=" << opt.max_pitch_rad
              << " max_motor_temp_c=" << opt.max_motor_temp_c
              << " max_tracking_error=" << opt.max_tracking_error_rad
              << " power_protect=" << opt.power_protect << "\n";
    log_mapping();

    if (opt.execute) {
        std::cout << "WARNING: low-level position commands will be sent. Robot must be supported and E-stop ready.\n";
        if (!opt.allow_a1_sport) {
            std::string owner;
            if (unitree_lowlevel_owner_running(owner)) {
                std::cerr << "FAULT: Unitree low-level owner still running before RL execute: "
                          << owner << std::endl;
                return 3;
            }
        }
    }

#if defined(A1_DREAMWAQ_POLICY) && !defined(A1_UNITREE_HAS_CONTROL)
    Safety safety(UNITREE_LEGGED_SDK::LeggedType::A1);
#else
    Control safety(UNITREE_LEGGED_SDK::LeggedType::A1, LOWLEVEL);
#endif
#if defined(A1_DREAMWAQ_POLICY) && !defined(A1_UNITREE_HAS_CONTROL)
    UDP udp(LOWLEVEL);
#else
    UDP udp;
#endif
    LowCmd cmd = {};
    LowState state = {};
#if defined(A1_DREAMWAQ_POLICY) && !defined(A1_UNITREE_HAS_CONTROL)
    udp.InitCmdData(cmd);
#else
    safety.InitCmdData(cmd);
#endif
    a1_base::unitree::write_damping_command(cmd, 1.0f);

    if (opt.damping_only) {
        return run_damping_only(opt, udp, cmd);
    }

    RuntimeState rt;
    const auto start_time = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point run_start_time = start_time;
    auto next_tick = start_time;
    LatencyStats latency;
    latency.enabled = opt.latency_stats;
    latency.log_every = opt.latency_log_every;
    TraceLogger trace;

    while (!g_stop_requested.load()) {
        const auto loop_start = std::chrono::steady_clock::now();
        const auto recv_begin = loop_start;
        udp.Recv();
        const auto recv_end = std::chrono::steady_clock::now();
        udp.GetRecv(state);
        const auto getrecv_end = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        const double startup_elapsed_s = std::chrono::duration<double>(now - start_time).count();
        std::string reason;
        const bool state_valid =
            a1_base::unitree::validate_low_state(state, reason);
        update_latency_after_receive(latency, state.tick, state_valid, start_time, loop_start,
                                     recv_begin, recv_end, getrecv_end);
        bool policy_trace_pending = false;
        PolicyTraceTimings policy_trace_timings;

        if (!state_valid) {
            if (!rt.initialized && startup_elapsed_s < opt.startup_wait_s) {
                if (opt.prime_damping || opt.execute) {
                    a1_base::unitree::write_damping_command(cmd, 0.0f);
                    const auto send_begin = std::chrono::steady_clock::now();
                    udp.SetSend(cmd);
                    const auto send_call_begin = std::chrono::steady_clock::now();
                    udp.Send();
                    const auto send_end = std::chrono::steady_clock::now();
                    if (latency.enabled) {
                        latency.setsend_send_ms.add(ms_between(send_begin, send_end));
                        latency.send_call_ms.add(ms_between(send_call_begin, send_end));
                        latency.receive_to_send_ms.add(ms_between(getrecv_end, send_end));
                        if (std::isfinite(latency.last_tick_us)) {
                            latency.has_last_send = true;
                            latency.last_send_state_tick_us = latency.last_tick_us;
                            latency.last_send_time_s = seconds_since(start_time, send_end);
                        }
                    }
                }
                next_tick += std::chrono::microseconds(static_cast<int>(kLowLevelDt * 1000000.0));
                std::this_thread::sleep_until(next_tick);
                if (latency.enabled) {
                    const double late_ms = ms_between(next_tick, std::chrono::steady_clock::now());
                    if (late_ms > 0.0 && late_ms <= kLatencyOutlierRejectMs) {
                        latency.sleep_late_ms.add(late_ms);
                    }
                }
                continue;
            }
            rt.fault = true;
            rt.fault_reason = rt.initialized ? reason : std::string("no valid LowState before startup timeout: ") + reason;
        }
        if (!rt.fault) {
            check_low_state_freshness(state, rt);
        }
        if (!rt.initialized && !rt.fault) {
            check_initial_pose(opt, state, rt);
        }
        if (!rt.initialized && !rt.fault) {
            initialize_runtime(state, rt);
            run_start_time = now;
            next_tick = now;
            std::cout << "LowState initialized tick=" << state.tick
                      << " startup_elapsed=" << startup_elapsed_s << "\n";
            if (!trace.open(opt, run_start_time)) {
                rt.fault = true;
                rt.fault_reason = "cannot open onboard trace files";
            } else {
                trace.log_event(opt, rt, state, now, "lowstate_initialized",
                                "first valid LowState accepted");
            }
        }

        if (rt.fault) {
            a1_base::unitree::write_damping_command(
                cmd, static_cast<float>(opt.damping_kd));
            if (opt.execute) {
                const auto send_begin = std::chrono::steady_clock::now();
                udp.SetSend(cmd);
                const auto send_call_begin = std::chrono::steady_clock::now();
                udp.Send();
                const auto send_end = std::chrono::steady_clock::now();
                if (latency.enabled) {
                    latency.setsend_send_ms.add(ms_between(send_begin, send_end));
                    latency.send_call_ms.add(ms_between(send_call_begin, send_end));
                    latency.receive_to_send_ms.add(ms_between(getrecv_end, send_end));
                }
            }
            std::cerr << "FAULT: " << rt.fault_reason << std::endl;
            break;
        }

        rt.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start_time).count();
        if (rt.elapsed_s >= opt.duration_s) {
            break;
        }

        check_unitree_owner_fault(opt, rt);

        if (rt.initialized) {
            const int command_seq_before = rt.command_seq;
            poll_teleop_file(opt, rt);
            if (rt.command_seq != command_seq_before) {
                trace.log_event(opt, rt, state, std::chrono::steady_clock::now(),
                                "cmd_update", "teleop command changed");
            }
        }

        if (!rt.fault) {
            check_runtime_faults(opt, state, rt);
        }

        if (!rt.fault && rt.initialized) {
            if (!rt.stand_complete_logged && rt.elapsed_s >= opt.stand_s) {
                rt.stand_complete_logged = true;
                std::cout << std::fixed << std::setprecision(4)
                          << "STAND complete t=" << rt.elapsed_s
                          << " wait_command_before_policy="
                          << (opt.wait_command_before_policy ? "yes" : "no")
                          << std::endl;
                trace.log_event(opt, rt, state, std::chrono::steady_clock::now(),
                                "stand_complete", "stand interpolation complete");
            }
            if (rt.elapsed_s < opt.stand_s) {
                update_stand_interpolation(opt, rt);
            } else if (opt.wait_command_before_policy && !rt.policy_started && !command_is_active(opt)) {
                rt.q_target = kDefaultMotorPos;
                std::fill(rt.last_action.begin(), rt.last_action.end(), 0.0f);
            } else if (rt.low_tick % kPolicyEveryTicks == 0) {
                if (!rt.policy_started) {
                    rt.policy_started = true;
                    rt.policy_start_elapsed_s = rt.elapsed_s;
                    std::cout << std::fixed << std::setprecision(4)
                              << "POLICY started t=" << rt.elapsed_s
                              << " vx=" << opt.vx
                              << " vy=" << opt.vy
                              << " wz=" << opt.wz
                              << std::endl;
                    trace.log_event(opt, rt, state, std::chrono::steady_clock::now(),
                                    "policy_started", "first active policy tick");
                }
                const auto obs_begin = std::chrono::steady_clock::now();
                build_observation(opt, state, rt);
                const auto obs_end = std::chrono::steady_clock::now();
                policy_trace_timings.receive_to_observation_ms = ms_between(getrecv_end, obs_begin);
                policy_trace_timings.observation_build_ms = ms_between(obs_begin, obs_end);
                if (latency.enabled) {
                    latency.receive_to_observation_ms.add(policy_trace_timings.receive_to_observation_ms);
                    latency.observation_build_ms.add(policy_trace_timings.observation_build_ms);
                    latency.has_pending_policy_observation = true;
                    latency.pending_policy_observation_time = obs_begin;
                }
                const auto policy_begin = obs_end;
                compute_policy_targets(opt, rt);
                const auto policy_end = std::chrono::steady_clock::now();
                policy_trace_timings.policy_compute_ms = ms_between(policy_begin, policy_end);
                if (latency.enabled) {
                    latency.policy_compute_ms.add(policy_trace_timings.policy_compute_ms);
                }
                if (rt.fault) {
                    a1_base::unitree::write_damping_command(
                        cmd, static_cast<float>(opt.damping_kd));
                    if (opt.execute) {
                        const auto send_begin = std::chrono::steady_clock::now();
                        udp.SetSend(cmd);
                        const auto send_call_begin = std::chrono::steady_clock::now();
                        udp.Send();
                        const auto send_end = std::chrono::steady_clock::now();
                        if (latency.enabled) {
                            latency.setsend_send_ms.add(ms_between(send_begin, send_end));
                            latency.send_call_ms.add(ms_between(send_call_begin, send_end));
                            latency.receive_to_send_ms.add(ms_between(getrecv_end, send_end));
                            if (latency.has_pending_policy_observation) {
                                latency.observation_to_send_ms.add(ms_between(latency.pending_policy_observation_time, send_end));
                                latency.has_pending_policy_observation = false;
                            }
                        }
                    }
                    std::cerr << "FAULT: " << rt.fault_reason << std::endl;
                    break;
                }
                rt.policy_tick += 1;
                policy_trace_pending = true;
                if (opt.log_every_policy > 0 && rt.policy_tick % opt.log_every_policy == 0) {
                    log_policy_state(rt, state);
                }
            }
            update_filtered_targets(opt, rt);
            write_position_command(opt, rt, cmd);
            safety.PositionLimit(cmd);
            if (opt.power_protect > 0) {
                safety.PowerProtect(cmd, state, opt.power_protect);
            }
            if (policy_trace_pending) {
                trace.log_policy(opt, rt, state, policy_trace_timings,
                                 std::chrono::steady_clock::now());
            }
        } else {
            a1_base::unitree::write_damping_command(
                cmd, static_cast<float>(opt.damping_kd));
        }

        if (opt.execute) {
            const auto send_begin = std::chrono::steady_clock::now();
            udp.SetSend(cmd);
            const auto send_call_begin = std::chrono::steady_clock::now();
            udp.Send();
            const auto send_end = std::chrono::steady_clock::now();
            if (latency.enabled) {
                latency.setsend_send_ms.add(ms_between(send_begin, send_end));
                latency.send_call_ms.add(ms_between(send_call_begin, send_end));
                latency.receive_to_send_ms.add(ms_between(getrecv_end, send_end));
                if (latency.has_pending_policy_observation) {
                    latency.observation_to_send_ms.add(ms_between(latency.pending_policy_observation_time, send_end));
                    latency.has_pending_policy_observation = false;
                }
                if (std::isfinite(latency.last_tick_us)) {
                    latency.has_last_send = true;
                    latency.last_send_state_tick_us = latency.last_tick_us;
                    latency.last_send_time_s = seconds_since(start_time, send_end);
                }
            }
        }

        trace.log_lowlevel(opt, rt, state, cmd, std::chrono::steady_clock::now());

        if (rt.fault) {
            std::cerr << "FAULT: " << rt.fault_reason << std::endl;
            break;
        }

        rt.low_tick += 1;
        maybe_log_latency_sample(latency, rt.low_tick);
        next_tick += std::chrono::microseconds(static_cast<int>(kLowLevelDt * 1000000.0));
        std::this_thread::sleep_until(next_tick);
        if (latency.enabled) {
            const double late_ms = ms_between(next_tick, std::chrono::steady_clock::now());
            if (late_ms > 0.0 && late_ms <= kLatencyOutlierRejectMs) {
                latency.sleep_late_ms.add(late_ms);
            }
        }
    }

    const bool stopped_by_signal = g_stop_requested.load();
    if (opt.execute && rt.initialized && !rt.fault && !stopped_by_signal && opt.hold_s != 0.0) {
        const auto hold_start = std::chrono::steady_clock::now();
        auto hold_next = hold_start;
        std::cout << "Holding final position"
                  << (opt.hold_s < 0.0 ? " until signal" : " after successful run")
                  << ".\n";
        while (!g_stop_requested.load()) {
            udp.Recv();
            udp.GetRecv(state);
            std::string reason;
            if (!a1_base::unitree::validate_low_state(state, reason)) {
                rt.fault = true;
                rt.fault_reason = std::string("hold LowState invalid: ") + reason;
                break;
            }
            check_runtime_faults(opt, state, rt);
            if (rt.fault) {
                break;
            }
            write_position_command(opt, rt, cmd);
            safety.PositionLimit(cmd);
            if (opt.power_protect > 0) {
                safety.PowerProtect(cmd, state, opt.power_protect);
            }
            const auto send_begin = std::chrono::steady_clock::now();
            udp.SetSend(cmd);
            const auto send_call_begin = std::chrono::steady_clock::now();
            udp.Send();
            const auto send_end = std::chrono::steady_clock::now();
            if (latency.enabled) {
                latency.setsend_send_ms.add(ms_between(send_begin, send_end));
                latency.send_call_ms.add(ms_between(send_call_begin, send_end));
            }
            if (opt.hold_s > 0.0) {
                const double held = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - hold_start).count();
                if (held >= opt.hold_s) {
                    break;
                }
            }
            hold_next += std::chrono::microseconds(static_cast<int>(kLowLevelDt * 1000000.0));
            std::this_thread::sleep_until(hold_next);
        }
    }

    if (rt.fault || g_stop_requested.load() || opt.hold_s == 0.0) {
        a1_base::unitree::write_damping_command(
            cmd, static_cast<float>(opt.damping_kd));
    }
    if (opt.execute && (rt.fault || g_stop_requested.load() || opt.hold_s == 0.0)) {
        for (int i = 0; i < 250; ++i) {
            udp.SetSend(cmd);
            udp.Send();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    if (rt.initialized) {
        log_joint_summary(rt, state);
    }
    log_latency_summary(latency);
    if (rt.fault) {
        trace.log_event(opt, rt, state, std::chrono::steady_clock::now(),
                        "fault", rt.fault_reason);
    } else if (g_stop_requested.load()) {
        trace.log_event(opt, rt, state, std::chrono::steady_clock::now(),
                        "signal_stop", "stop signal requested");
    } else {
        trace.log_event(opt, rt, state, std::chrono::steady_clock::now(),
                        "finished", "runtime finished without fault");
    }
    if (rt.fault) {
        std::cerr << "FAULT: " << rt.fault_reason << std::endl;
        return 1;
    }
    std::cout << "PASS gogo a1 policy runtime finished" << std::endl;
    return 0;
}
