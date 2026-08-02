#include "YoloPoseInfer.h"
#include "PowerRunePoseSolver.h"
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <iostream>
#include <string>
#include <chrono>
#include <cstdio>   // for remove

using namespace cv;
using namespace std;

// ==================== 硬编码模型路径 ====================
const string ONNX_MODEL_PATH = "Model/power_rune.onnx";   // 你的 ONNX 模型路径

// 类别名称（根据 dataset.yaml 定义，共8类）
static const char* CLASS_NAMES[] = {
    "R_red", "target_red", "arrow_red", "small_activating_red", 
    "R_blue", "target_blue", "arrow_blue", "small_activating_blue"
};

static const Scalar COLOR_WHITE = Scalar(255, 255, 255);
static const Scalar COLOR_BLACK = Scalar(0, 0, 0);

// 6 种高饱和颜色供每个物体实例使用 (BGR)
static const Scalar OBJECT_PALETTE[] = {
    Scalar(0, 0, 255),      // 红
    Scalar(0, 255, 0),      // 绿
    Scalar(255, 0, 0),      // 蓝
    Scalar(0, 255, 255),    // 黄
    Scalar(255, 0, 255),    // 品红
    Scalar(255, 255, 0),    // 青
};
static const int OBJECT_PALETTE_SIZE = sizeof(OBJECT_PALETTE) / sizeof(OBJECT_PALETTE[0]);

// ==================== 相机参数 ====================
constexpr float LOGICAL_WIDTH  = 640;
constexpr float LOGICAL_HEIGHT = 640;

static const CameraIntrinsics intrinsics{
    1300, 1300,
    LOGICAL_WIDTH / 2.0f, LOGICAL_HEIGHT / 2.0f,
    LOGICAL_WIDTH, LOGICAL_HEIGHT
};

static const DistortionCoefficients distortion{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

// 位姿解算器（全局单例）
static const PowerRunePoseSolver pose_solver(intrinsics, distortion);

// 绘制检测结果（不画骨架连线）
static void drawResults(Mat& image, const vector<PoseDetection>& detections, float conf_threshold) {
    int obj_index = 0;
    for (const auto& det : detections) {
        if (det.confidence < conf_threshold) continue;
        Scalar obj_color = OBJECT_PALETTE[obj_index % OBJECT_PALETTE_SIZE];
        ++obj_index;
        const char* class_name = (det.class_id >= 0 && det.class_id <= 7) ? CLASS_NAMES[det.class_id] : ("Unknown:" + std::to_string(det.class_id)).c_str();

        // 边界框
        rectangle(image, det.rect, obj_color, 2);

        // 标签
        string label = format("%s %.1f%%", class_name, det.confidence * 100.0f);
        int baseline;
        Size label_sz = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        Rect label_bg(det.rect.x, det.rect.y - label_sz.height - 5, label_sz.width + 10, label_sz.height + 5);
        if (label_bg.y < 0) label_bg.y = det.rect.y + det.rect.height + 5;
        rectangle(image, label_bg, obj_color, FILLED);
        putText(image, label, Point(det.rect.x + 5, label_bg.y + label_sz.height - 2),
                FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1);

        // 关键点（可见性 > 0.5 才绘制）
        for (const auto& kpt : det.keypoints) {
            if (kpt.z < 0.5f) continue;
            circle(image, Point2f(kpt.x, kpt.y), 4, obj_color, -1);
            circle(image, Point2f(kpt.x, kpt.y), 2, COLOR_BLACK, 1);
        }

        // PnP 解算物体3D位姿并投影五边形
        try {
            pose_solver.estimateSinglePose(image, det, obj_color);
        } catch (const std::exception&) {
            // 忽略异常，继续下一个检测
        }
    }

    // 联合 PnP 解算，绘制白色五边形
    try {
        CombinedPoseResult combined_pose = pose_solver.estimateCombinedPose(image, detections);
        if (combined_pose.valid()) {
            std::cout << "Combined pose solved successfully" << std::endl;
            // combined_pose.rvec 和 combined_pose.tvec 可用于后续处理
        } else {
            std::cout << "Combined pose failed, error_code: " << combined_pose.error_code << std::endl;
        }
    } catch (const std::exception&) {
        // 忽略异常
    }
}

// 去除字符串首尾引号
static string stripQuotes(const string& s) {
    if (s.empty()) return s;
    size_t start = 0, end = s.size() - 1;
    string temp = s;
    while (temp.front() == '\'' || temp.front() == ' ' || temp.front() == '"' || temp.front() == '\n')
    {
        temp = temp.substr(1, temp.size() - 1);
    }
    while (temp.back() == '\'' || temp.back() == ' ' || temp.back() == '"' || temp.back() == '\n')
    {
        temp = temp.substr(0, temp.size() - 1);
    }
    return temp;
}

int main(int argc, char** argv) {
    // 1. 检查 ONNX 模型是否存在
    if (FILE* f = fopen(ONNX_MODEL_PATH.c_str(), "r")) {
        fclose(f);
    } else {
        cerr << "[ERROR] ONNX model not found: " << ONNX_MODEL_PATH << endl;
        return -1;
    }

    // 2. 初始化推理器（自动检测并转换 IR）
    string device = "CPU";
    float conf_threshold = 0.5f;
    YoloPoseInfer infer(ONNX_MODEL_PATH, device);
    cout << "========================================" << endl;
    cout << "   YOLO-pose Image Inference Demo" << endl;
    cout << "========================================" << endl;
    cout << "Model: " << ONNX_MODEL_PATH << endl;
    cout << "Device: " << device << endl;
    cout << "Confidence threshold: " << conf_threshold << endl;

    // 4. 交互循环
    string input_path;
    cout << "\nEnter image path (type 'q' to quit):" << endl;
    while (true) {
        cout << "> ";
        getline(cin, input_path);
        if (input_path.empty()) continue;

        input_path = stripQuotes(input_path);
        if (input_path == "q" || input_path == "Q" || input_path == "quit") break;

        Mat img = imread(input_path);
        if (img.empty()) {
            cerr << "Failed to read image: " << input_path << endl;
            continue;
        }

        auto start = chrono::steady_clock::now();
        vector<PoseDetection> detections = infer.infer(img, conf_threshold);
        auto end = chrono::steady_clock::now();
        double infer_ms = chrono::duration<double, milli>(end - start).count();

        Mat display = img.clone();
        drawResults(display, detections, conf_threshold);
        string info = format("Inference: %.1f ms | Detections: %zu", infer_ms, detections.size());
        putText(display, info, Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 0), 2);

        imshow("YOLO-pose Detection", display);
        cout << "Press 'n' for next image, 'q' to quit." << endl;
        int key = waitKey(0);
        if (key == 'n' || key == 'N') {
            // destroyWindow("YOLO-pose Detection");
            continue;
        } else if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }
    }
    return 0;
}
