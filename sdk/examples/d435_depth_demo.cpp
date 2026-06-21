#include <librealsense2/rs.hpp>

#include <exception>
#include <iostream>

int main() {
  try {
    rs2::pipeline pipe;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);

    std::cout << "Starting RealSense D435/D435i depth and color stream.\n";
    pipe.start(cfg);

    int printed = 0;
    for (int attempt = 0; attempt < 120 && printed < 10; ++attempt) {
      rs2::frameset frames = pipe.wait_for_frames();
      rs2::depth_frame depth = frames.get_depth_frame();
      rs2::video_frame color = frames.get_color_frame();
      if (!depth || !color) {
        continue;
      }

      const int cx = depth.get_width() / 2;
      const int cy = depth.get_height() / 2;
      const float center_m = depth.get_distance(cx, cy);
      std::cout << "frame " << printed
                << " depth=" << depth.get_width() << "x" << depth.get_height()
                << " color=" << color.get_width() << "x" << color.get_height()
                << " center_depth_m=" << center_m
                << " timestamp_ms=" << depth.get_timestamp() << "\n";
      ++printed;
    }

    pipe.stop();
    if (printed == 0) {
      std::cerr << "FAIL no depth/color frames received\n";
      return 1;
    }
    std::cout << "PASS d435_depth_demo frames=" << printed << "\n";
    return 0;
  } catch (const rs2::error& e) {
    std::cerr << "RealSense error: " << e.what() << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
