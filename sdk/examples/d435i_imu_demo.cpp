#include <librealsense2/rs.hpp>

#include <atomic>
#include <chrono>
#include <exception>
#include <iostream>
#include <mutex>
#include <thread>

int main() {
  try {
    rs2::pipeline pipe;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_GYRO);
    cfg.enable_stream(RS2_STREAM_ACCEL);

    std::atomic<int> gyro_count(0);
    std::atomic<int> accel_count(0);
    std::mutex print_mutex;

    std::cout << "Starting RealSense IMU stream. D435i supports IMU; D435 does not.\n";
    pipe.start(cfg, [&](const rs2::frame& frame) {
      rs2::motion_frame motion = frame.as<rs2::motion_frame>();
      if (!motion) {
        return;
      }

      const rs2_stream stream = frame.get_profile().stream_type();
      const rs2_vector data = motion.get_motion_data();
      if (stream == RS2_STREAM_GYRO) {
        const int count = ++gyro_count;
        if (count <= 10) {
          std::lock_guard<std::mutex> lock(print_mutex);
          std::cout << "gyro " << data.x << " " << data.y << " " << data.z
                    << " timestamp_ms " << frame.get_timestamp() << "\n";
        }
      } else if (stream == RS2_STREAM_ACCEL) {
        const int count = ++accel_count;
        if (count <= 10) {
          std::lock_guard<std::mutex> lock(print_mutex);
          std::cout << "accel " << data.x << " " << data.y << " " << data.z
                    << " timestamp_ms " << frame.get_timestamp() << "\n";
        }
      }
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while ((gyro_count.load() < 10 || accel_count.load() < 10) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    pipe.stop();
    if (gyro_count.load() == 0 || accel_count.load() == 0) {
      std::cerr << "FAIL no D435i IMU samples received. A D435 has no IMU streams.\n";
      return 1;
    }
    std::cout << "PASS d435i_imu_demo gyro=" << gyro_count.load()
              << " accel=" << accel_count.load() << "\n";
    return 0;
  } catch (const rs2::error& e) {
    std::cerr << "RealSense error: " << e.what()
              << ". A D435 has no IMU; use D435i for gyro/accelerometer.\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
