#include "YoloPoseInfer.h"
#include "PowerRuneTracker.h"
#include "IInputMode.h"
#include "InteractiveInputMode.h"
#include "VideoInputMode.h"

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <iostream>
#include <string>
#include <chrono>
#include <memory>
#include <cstdio>



static void printUsage(const char* prog_name) {
    std::cout << "Usage:" << std::endl;
    std::cout << "  " << prog_name << "                    Interactive mode (type image paths)" << std::endl;
    std::cout << "  " << prog_name << " <video_file>        Video mode (loops automatically)" << std::endl;
    std::cout << "  " << prog_name << " -h | --help         Show this help" << std::endl;
}

int main(int argc, char** argv) {
    // --help / -h
    if (argc >= 2) {
        std::string arg1 = argv[1];
        if (arg1 == "-h" || arg1 == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    // 3. 选择输入模式
    std::unique_ptr<IInputMode> input_mode;
    try {
        if (argc >= 2) {
            input_mode = std::make_unique<VideoInputMode>(argv[1]);
        } else {
            input_mode = std::make_unique<InteractiveInputMode>();
        }
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << std::endl;
    }
    std::cout << "Input mode: " << input_mode->getName() << std::endl;

    // 4. 初始化追踪流水线
    PowerRuneTracker tracker;

    // 5. 统一主循环
    cv::Mat frame;
    int last_wait_key_delay = 0;

    while (true) {
        auto process_start = std::chrono::steady_clock::now();

        std::chrono::steady_clock::time_point frame_timestamp;
        if (!input_mode->getNextFrame(frame, frame_timestamp)) break;
        if (frame.empty()) {
            std::cout << "Warning: empty frame" << std::endl;
            continue;
        }

        // 追踪流水线: process_start ~ process_end 全部封装在 tracker.process() 中
        // 包括：设置相机位姿、推理、位姿解算、坐标转换、滤波、预测、可视化渲染
        // 所有时间点均来自 frame_timestamp，不调用 chrono::steady_clock::now()
        PowerRuneTracker::ProcessResult process_result = tracker.process(frame, frame_timestamp);
        cv::Mat display = process_result.display;
        size_t detection_count = process_result.detection_count;

        auto process_end = std::chrono::steady_clock::now();
        double process_ms = std::chrono::duration<double, std::milli>(process_end - process_start).count();
        std::string info;
        float total_fps = process_ms > 0.0f ? 1000.0f / process_ms : 0.0f;
        info = cv::format("Detections: %zu | Mode: %s | Process: %.1f ms (max %.1f FPS, sleep %d ms, delayed %.1f ms)",
                        detection_count, input_mode->getName().c_str(),
                        process_ms, total_fps, last_wait_key_delay,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frame_timestamp).count());
        putText(display, info, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

        imshow("YOLO-pose Detection", display);

        int wait_key_delay = input_mode->getWaitKeyDelay();
        if (wait_key_delay) {
            wait_key_delay = std::max(wait_key_delay - 
                static_cast<int>(std::ceil(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - frame_timestamp).count())), 
                1);
        }
        last_wait_key_delay = wait_key_delay;
        int key = cv::waitKey(wait_key_delay) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }
    }

    std::cout << "\nExiting." << std::endl;
    return 0;
}