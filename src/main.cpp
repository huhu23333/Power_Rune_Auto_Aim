#include "PowerRunePipeline.h"
#include "IInputMode.h"
#include "InteractiveInputMode.h"
#include "VideoInputMode.h"
#include "FrameRateCounter.h"

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <iostream>
#include <string>
#include <chrono>
#include <memory>
#include <cstdio>
#include <thread>
#include <atomic>

static void printUsage(const char* prog_name) {
    std::cout << "Usage:" << std::endl;
    std::cout << "  " << prog_name << "                             Default video mode (demo video)" << std::endl;
    std::cout << "  " << prog_name << " --video|-v <video_file>     Custom video mode" << std::endl;
    std::cout << "  " << prog_name << " --interactive | -i          Interactive mode (type image paths)" << std::endl;
    std::cout << "  " << prog_name << " -h | --help                 Show this help" << std::endl;
}

int main(int argc, char** argv) {
    const std::string default_video = "./test_inputs/demo_video_20260804_231801.mkv";

    // --help / -h
    if (argc >= 2) {
        std::string arg1 = argv[1];
        if (arg1 == "-h" || arg1 == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    // 1. 选择输入模式
    std::unique_ptr<IInputMode> input_mode;
    bool single_image_mode = false;
    try {
        if (argc >= 2) {
            std::string arg1 = argv[1];
            if (arg1 == "--interactive" || arg1 == "-i") {
                input_mode = std::make_unique<InteractiveInputMode>();
                single_image_mode = true;
            } else if (arg1 == "--video" || arg1 == "-v") {
                if (argc < 3) {
                    std::cerr << "[ERROR] --video requires a file path argument" << std::endl;
                    printUsage(argv[0]);
                    return 1;
                }
                input_mode = std::make_unique<VideoInputMode>(argv[2]);
            } else {
                std::cerr << "[ERROR] Unknown option: " << arg1 << std::endl;
                printUsage(argv[0]);
                return 1;
            }
        } else {
            input_mode = std::make_unique<VideoInputMode>(default_video);
        }
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << std::endl;
        return 1;
    }
    std::cout << "Input mode: " << input_mode->getName() << std::endl;

    // 2. 初始化追踪流水线
    PowerRunePipeline tracker;

    // 3. 线程间共享的帧时间戳（原子变量）
    using TimePoint = std::chrono::steady_clock::time_point;
    static_assert(std::atomic<TimePoint>::is_always_lock_free,
                  "std::atomic<steady_clock::time_point> must be lock-free");
    std::atomic<TimePoint> shared_frame_timestamp{TimePoint{}};
    std::atomic<bool> t1_done{false};
    std::atomic<bool> t2_done{false};

    // 4. 输入线程：从 input_mode 取帧，送入流水线
    std::thread input_thread([&]() {
        while (!t2_done.load(std::memory_order_acquire)) {
            TimePoint time_for_delay = std::chrono::steady_clock::now();

            cv::Mat frame;
            TimePoint frame_timestamp;
            if (!input_mode->getNextFrame(frame, frame_timestamp)) break;
            if (frame.empty()) {
                std::cout << "Warning: empty frame" << std::endl;
                continue;
            }

            // 写入共享时间戳
            shared_frame_timestamp.store(frame_timestamp, std::memory_order_release);

            // 将帧送入流水线（移动构造）
            tracker.addFrame(std::move(frame), frame_timestamp);

            // 等待指定延迟
            double delay_s = input_mode->getFrameDelay() - 
                std::chrono::duration<double>(std::chrono::steady_clock::now() - time_for_delay).count();
            int delay_us = static_cast<int>(delay_s * 1e6);
            if (delay_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            }
        }
        t1_done.store(true, std::memory_order_release);
    });

    // 5. 处理/显示线程
    FrameRateCounter fps_counter_;
    std::thread process_thread([&]() {
        PowerRunePipeline::ProcessResult last_result;

        while (!t1_done.load(std::memory_order_acquire)) {
            // 读取共享时间戳
            TimePoint timestamp = shared_frame_timestamp.load(std::memory_order_acquire);
            if (timestamp == TimePoint{}) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            // 轮询提取到时帧
            PowerRunePipeline::ProcessResult result = tracker.tryPopFrame(
                single_image_mode ? 
                    timestamp + std::chrono::steady_clock::duration((uint64_t)1e12) : 
                    timestamp);

            // 统计输出帧率
            if (result.valid) {
                fps_counter_.tick();
            }

            if (!last_result.valid) {
                // 第一次读取到 valid 数据：保存到 last_result 并将其设为 valid
                if (result.valid) {
                    last_result = std::move(result);
                }
            } else {
                // 后续读取：不管是否 valid，更新 always_valid_data
                last_result.always_valid_data = result.always_valid_data;
                if (result.valid) {
                    // 数据 valid 时更新 valid_data
                    last_result.valid_data = std::move(result.valid_data);
                }
            }

            if (!last_result.valid) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            // 复制画面（不能直接在 last_result 中的画面上绘制）
            cv::Mat display_copy = last_result.valid_data.display.clone();

            // 绘制 info
            size_t detection_count = last_result.valid_data.detection_count;
            std::string info;
            info = cv::format("Detections: %zu | Mode: %s | Q[in:%d i0:%d i1:%d i2:%d out:%d] | %.2f fps",
                            detection_count, input_mode->getName().c_str(),
                            last_result.always_valid_data.queue_input,
                            last_result.always_valid_data.queue_inter0,
                            last_result.always_valid_data.queue_inter1,
                            last_result.always_valid_data.queue_inter2,
                            last_result.always_valid_data.queue_output,
                            fps_counter_.fps()
                        );
            putText(display_copy, info, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

            imshow("YOLO-pose Detection", display_copy);

            int key = cv::waitKey(1) & 0xFF;
            if (key == 'q' || key == 'Q' || key == 27) {
                t1_done.store(true, std::memory_order_release);
                break;
            }
        }
        t2_done.store(true, std::memory_order_release);
    });

    // 6. 主线程启动完成后什么都不干，等待子线程结束
    input_thread.join();
    process_thread.join();

    std::cout << "\nExiting." << std::endl;
    return 0;
}