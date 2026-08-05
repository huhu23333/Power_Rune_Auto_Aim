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
    PowerRuneTracker::ProcessResult last_result;

    while (true) {
        cv::Mat frame;
        std::chrono::steady_clock::time_point frame_timestamp;
        if (!input_mode->getNextFrame(frame, frame_timestamp)) break;
        if (frame.empty()) {
            std::cout << "Warning: empty frame" << std::endl;
            continue;
        }

        // 将帧送入流水线，画面使用移动构造
        tracker.addFrame(std::move(frame), frame_timestamp);

        // 轮询提取到时帧
        PowerRuneTracker::ProcessResult result = tracker.tryPopFrame(frame_timestamp);

        // 仅当有效时更新最后结果
        if (result.valid) {
            last_result = std::move(result);
        }

        if (!last_result.valid) continue;

        // 显示
        size_t detection_count = last_result.valid_data.detection_count;
        cv::Mat& display = last_result.valid_data.display;

        std::string info;
        info = cv::format("Detections: %zu | Mode: %s | Q[in:%d i0:%d i1:%d i2:%d out:%d]",
                        detection_count, input_mode->getName().c_str(),
                        last_result.always_valid_data.queue_input,
                        last_result.always_valid_data.queue_inter0,
                        last_result.always_valid_data.queue_inter1,
                        last_result.always_valid_data.queue_inter2,
                        last_result.always_valid_data.queue_output);
        putText(display, info, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

        imshow("YOLO-pose Detection", display);

        int key = cv::waitKey(input_mode->getWaitKeyDelay()) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }
    }

    std::cout << "\nExiting." << std::endl;
    return 0;
}