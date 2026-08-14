#include "PowerRunePipeline.h"
#include "IInputMode.h"
#include "InteractiveInputMode.h"
#include "VideoInputMode.h"
#include "FrameRateCounter.h"
#include "PathResolver.h"

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <iostream>
#include <string>
#include <chrono>
#include <memory>
#include <cstdio>
#include <thread>
#include <atomic>


// ── backward-cpp 崩溃堆栈回溯 ──
#include "backward.hpp"
namespace {
backward::SignalHandling sh;  // 自动捕获 SIGSEGV/SIGABRT 等信号并打印堆栈
}


static void printUsage(const char* prog_name) {
    std::cout << "Usage:" << std::endl;
    std::cout << "  " << prog_name << "                                     Default video mode (demo video)" << std::endl;
    std::cout << "  " << prog_name << " --video|-v <video_file>                 Custom video mode" << std::endl;
    std::cout << "  " << prog_name << " --video|-v <video_file> --extra-info|-e <file>  Video mode with Extra info file" << std::endl;
    std::cout << "  " << prog_name << " --interactive|-i                        Interactive mode (type image paths)" << std::endl;
    std::cout << "  " << prog_name << " -h|--help                               Show this help" << std::endl;
}

int main(int argc, char** argv) {
    // 输出路径解析信息，便于调试
    std::cout << "========================================" << std::endl;
    std::cout << "Project Root: " << PathResolver::getProjectRoot() << std::endl;
    std::cout << "Executable:   " << PathResolver::getExecutablePath() << std::endl;
    std::cout << "========================================" << std::endl;

    const std::string default_video = PathResolver::resolvePath("test_inputs/demo_20260806_120235/demo_video_20260806_120235.mkv");
    const std::string default_extra_info = PathResolver::resolvePath("test_inputs/demo_20260806_120235/camera_pose.txt");

    // --- Flexible argument parsing (order-independent) ---
    std::string video_path;
    std::string extra_info_path;
    bool interactive_mode = false;
    bool help_requested = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            help_requested = true;
        } else if (arg == "--interactive" || arg == "-i") {
            interactive_mode = true;
        } else if (arg == "--video" || arg == "-v") {
            if (i + 1 >= argc) {
                std::cerr << "[ERROR] --video requires a file path argument" << std::endl;
                printUsage(argv[0]);
                return 1;
            }
            video_path = argv[++i];
        } else if (arg == "--extra-info" || arg == "-e") {
            if (i + 1 >= argc) {
                std::cerr << "[ERROR] ---extra-info requires a file path argument" << std::endl;
                printUsage(argv[0]);
                return 1;
            }
            extra_info_path = argv[++i];
        } else {
            std::cerr << "[ERROR] Unknown option: " << arg << std::endl;
            printUsage(argv[0]);
            return 1;
        }
    }

    if (help_requested) {
        printUsage(argv[0]);
        return 0;
    }

    // 1. 选择输入模式
    std::unique_ptr<IInputMode> input_mode;
    bool single_image_mode = false;
    try {
        if (interactive_mode) {
            if (!extra_info_path.empty()) {
                std::cerr << "[WARNING] --extra-info is only effective in Video mode, ignoring." << std::endl;
            }
            input_mode = std::make_unique<InteractiveInputMode>();
            single_image_mode = true;
        } else if (!video_path.empty()) {
            input_mode = std::make_unique<VideoInputMode>(video_path, extra_info_path);
        } else {
            // No arguments: use default video + default extra-info
            if (!extra_info_path.empty()) {
                std::cerr << "[WARNING] --extra-info is only effective in Video mode, ignoring." << std::endl;
            }
            input_mode = std::make_unique<VideoInputMode>(default_video,
                extra_info_path.empty() ? default_extra_info : extra_info_path);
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
            ExtraInputInfo extra_info;
            if (!input_mode->getNextFrame(frame, frame_timestamp, extra_info)) break;
            if (frame.empty()) {
                std::cout << "Warning: empty frame" << std::endl;
                continue;
            }

            // 写入共享时间戳
            shared_frame_timestamp.store(frame_timestamp, std::memory_order_release);

            // 将帧送入流水线（移动构造）
            tracker.addFrame(std::move(frame), frame_timestamp, extra_info);

            // 等待指定延迟
            float delay_s = input_mode->getFrameDelay() - 
                std::chrono::duration<float>(std::chrono::steady_clock::now() - time_for_delay).count();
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
            info = cv::format("Detections: %zu | Mode: %s | Q[in:%d i0:%d i1:%d i2:%d i3:%d i4:%d out:%d] | %.2f fps",
                            detection_count, input_mode->getName().c_str(),
                            last_result.always_valid_data.queue_input,
                            last_result.always_valid_data.queue_inter0,
                            last_result.always_valid_data.queue_inter1,
                            last_result.always_valid_data.queue_inter2,
                            last_result.always_valid_data.queue_inter3,
                            last_result.always_valid_data.queue_inter4,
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