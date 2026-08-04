#include "YoloPoseInfer.h"
#include "PowerRuneTracker.h"
#include "PowerRuneVisualizer.h"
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

using namespace cv;
using namespace std;

// ==================== 硬编码模型路径 ====================
const string ONNX_MODEL_PATH = "Model/power_rune.onnx";

// ==================== 相机参数 ====================
static const CameraIntrinsics intrinsics{
    650, 650,
    960, 540,
    1920, 1080
};

static void printUsage(const char* prog_name) {
    cout << "Usage:" << endl;
    cout << "  " << prog_name << "                    Interactive mode (type image paths)" << endl;
    cout << "  " << prog_name << " <video_file>        Video mode (loops automatically)" << endl;
    cout << "  " << prog_name << " -h | --help         Show this help" << endl;
}

int main(int argc, char** argv) {
    // --help / -h
    if (argc >= 2) {
        string arg1 = argv[1];
        if (arg1 == "-h" || arg1 == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    // 1. 检查 ONNX 模型
    if (FILE* f = fopen(ONNX_MODEL_PATH.c_str(), "r")) {
        fclose(f);
    } else {
        cerr << "[ERROR] ONNX model not found: " << ONNX_MODEL_PATH << endl;
        return -1;
    }

    // 2. 初始化推理器
    string device = "GPU";
    float conf_threshold = 0.5f;
    YoloPoseInfer infer(ONNX_MODEL_PATH, device);
    cout << "========================================" << endl;
    cout << "   YOLO-pose Image Inference Demo" << endl;
    cout << "========================================" << endl;
    cout << "Model: " << ONNX_MODEL_PATH << endl;
    cout << "Device: " << device << endl;
    cout << "Confidence threshold: " << conf_threshold << endl;

    // 3. 初始化追踪器 (纯数据处理)
    PowerRuneTracker tracker(intrinsics);

    // 4. 初始化可视化器 (纯绘制)
    PowerRuneVisualizer visualizer;

    // 5. 选择输入模式
    unique_ptr<IInputMode> input_mode;
    try {
        if (argc >= 2) {
            // Video mode: argument treated as video file path
            input_mode = make_unique<VideoInputMode>(argv[1]);
        } else {
            // Interactive mode (default)
            input_mode = make_unique<InteractiveInputMode>();
        }
    } catch (const exception& ex) {
        cerr << "[ERROR] " << ex.what() << endl;
        return -1;
    }

    cout << "Input mode: " << input_mode->getName() << endl;

    // 6. 统一主循环
    Mat frame;
    int last_wait_key_delay = 0;
    while (true) {
        auto process_start = chrono::steady_clock::now();

        std::chrono::steady_clock::time_point frame_timestamp;
        if (!input_mode->getNextFrame(frame, frame_timestamp)) break;
        if (frame.empty()) {
            std::cout << "Warning: empty frame" << std::endl;
            continue;
        }

        // 推理
        vector<PoseDetection> detections = infer.infer(frame, conf_threshold);

        // 数据处理: 位姿解算 + 坐标转换 + 滤波 + 预测
        TrackerResult tracker_result = tracker.process(detections, frame_timestamp);

        // 打包可视化数据
        VisualizationData vis_data;
        if (tracker_result.valid) {
            vis_data.world_pos       = tracker_result.world_pos;
            vis_data.world_euler     = tracker_result.world_euler;
            vis_data.filtered_omega  = tracker_result.filtered_omega;
            vis_data.jump_a          = tracker_result.jump_a;
            vis_data.flip            = tracker_result.flip;
            vis_data.filtered_pos    = tracker_result.filtered_pos;
            vis_data.filtered_R      = tracker_result.filtered_R;
            vis_data.predicted_R     = tracker_result.predicted_R;
            vis_data.raw_world_pos      = tracker_result.world_pos;
            vis_data.raw_world_rot_mat  = tracker_result.world_rot_mat;
            vis_data.detections     = detections;
        }

        // 可视化绘制
        Mat display = frame.clone();
        visualizer.render(display, vis_data,
                          tracker.getCoordinateTransform(),
                          tracker.getPoseSolver());

        auto process_end = chrono::steady_clock::now();
        double process_ms = chrono::duration<double, milli>(process_end - process_start).count();
        string info;
        float total_fps = process_ms > 0.0f ? 1000.0f / process_ms : 0.0f;
        info = format("Detections: %zu | Mode: %s | Process: %.1f ms (max %.1f FPS, sleep %d ms, delayed %.1f ms)",
                        detections.size(), input_mode->getName().c_str(),
                        process_ms, total_fps, last_wait_key_delay,
                        chrono::duration<double, milli>(chrono::steady_clock::now() - frame_timestamp).count());
        putText(display, info, Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);

        imshow("YOLO-pose Detection", display);

        int wait_key_delay = input_mode->getWaitKeyDelay();
        if (wait_key_delay) {
            wait_key_delay = std::max(wait_key_delay - 
                static_cast<int>(std::ceil(chrono::duration<double, milli>(
                    chrono::steady_clock::now() - frame_timestamp).count())), 
                1);
        }
        last_wait_key_delay = wait_key_delay;
        int key = waitKey(wait_key_delay) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }
    }

    cout << "\nExiting." << endl;
    return 0;
}