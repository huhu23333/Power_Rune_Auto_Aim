#include "YoloPoseInfer.h"
#include "generated_code/world_keypoints.hpp"
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <iostream>
#include <string>
#include <chrono>
#include <cmath>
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

struct CameraIntrinsics {
    float fx, fy, cx, cy;
    float width, height;
};

struct DistortionCoefficients {
    float k1, k2, p1, p2, k3;
};

static const CameraIntrinsics intrinsics{
    1300, 1300,
    LOGICAL_WIDTH / 2.0f, LOGICAL_HEIGHT / 2.0f,
    LOGICAL_WIDTH, LOGICAL_HEIGHT
};

static const DistortionCoefficients distortion{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

// 生成局部物体坐标系中的五边形点 (XY平面, z=0)
// 中心在原点, 第一个点距中心0.6996在Y轴负半轴
static std::vector<cv::Point3f> generatePentagonPoints() {
    constexpr float PI = 3.14159265358979323846f;
    constexpr float radius = 0.6996f;
    constexpr float angle_step = 2.0f * PI / 5.0f;
    std::vector<cv::Point3f> pts;
    for (int i = 0; i < 5; ++i) {
        float angle = -PI / 2.0f + i * angle_step;
        pts.emplace_back(radius * std::cos(angle), radius * std::sin(angle), 0.0f);
    }
    return pts;
}

static const std::vector<cv::Point3f> pentagon_local = generatePentagonPoints();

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

        // --- PnP 解算物体3D位姿并投影五边形 ---
        {
            // 将关键点转为 Point2f 向量 (只取 x, y)
            std::vector<cv::Point2f> all_kpts_2d;
            all_kpts_2d.reserve(det.keypoints.size());
            for (const auto& kpt : det.keypoints) {
                all_kpts_2d.emplace_back(kpt.x, kpt.y);
            }

            try {
                auto extracted = power_rune_keypoints::extract_keypoints(det.class_id, all_kpts_2d);
                if (extracted.world_keypoints != nullptr &&
                    extracted.world_keypoints->size() >= 4 &&
                    extracted.world_keypoints->size() == extracted.image_keypoints.size())
                {
                    cv::Mat cameraMatrix = (cv::Mat_<float>(3, 3) <<
                        intrinsics.fx, 0.0f, intrinsics.cx,
                        0.0f, intrinsics.fy, intrinsics.cy,
                        0.0f, 0.0f, 1.0f);

                    cv::Mat distCoeffs = (cv::Mat_<float>(5, 1) <<
                        distortion.k1, distortion.k2, distortion.p1,
                        distortion.p2, distortion.k3);

                    cv::Mat rvec, tvec;
                    bool pnp_ok = cv::solvePnP(
                        *extracted.world_keypoints,
                        extracted.image_keypoints,
                        cameraMatrix, distCoeffs,
                        rvec, tvec,
                        false, cv::SOLVEPNP_IPPE);

                    if (pnp_ok) {
                        // 投影局部五边形到图像
                        std::vector<cv::Point2f> projected_pentagon;
                        cv::projectPoints(pentagon_local, rvec, tvec,
                                          cameraMatrix, distCoeffs,
                                          projected_pentagon);

                        // 绘制五边形边
                        for (size_t j = 0; j < projected_pentagon.size(); ++j) {
                            size_t next = (j + 1) % projected_pentagon.size();
                            cv::line(image, projected_pentagon[j], projected_pentagon[next],
                                     obj_color, 2);
                        }

                        // 绘制物体中心点 (3D原点投影)
                        std::vector<cv::Point3f> center_3d = {cv::Point3f(0, 0, 0)};
                        std::vector<cv::Point2f> center_proj;
                        cv::projectPoints(center_3d, rvec, tvec,
                                          cameraMatrix, distCoeffs, center_proj);
                        if (!center_proj.empty()) {
                            cv::circle(image, center_proj[0], 5, obj_color, -1);
                        }
                    }
                }
            } catch (const std::exception&) {
                // 忽略 extract_keypoints 等异常，继续下一个检测
            }
        }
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

// ==================== ONNX → IR 转换函数 ====================
pair<string, string> convertOnnxToIR(const string& onnx_path) {
    ov::Core core;
    cout << "[INFO] Loading ONNX model: " << onnx_path << endl;
    auto model = core.read_model(onnx_path);

    string base_path = onnx_path;
    size_t dot_pos = base_path.rfind(".onnx");
    if (dot_pos != string::npos) base_path = base_path.substr(0, dot_pos);
    string xml_path = base_path + ".xml";
    string bin_path = base_path + ".bin";

    cout << "[INFO] Serializing model to IR format..." << endl;
    ov::serialize(model, xml_path, bin_path);
    cout << "[INFO] IR files generated: " << xml_path << ", " << bin_path << endl;

    return {xml_path, bin_path};
}

int main(int argc, char** argv) {
    // 1. 检查 ONNX 模型是否存在
    if (FILE* f = fopen(ONNX_MODEL_PATH.c_str(), "r")) {
        fclose(f);
    } else {
        cerr << "[ERROR] ONNX model not found: " << ONNX_MODEL_PATH << endl;
        return -1;
    }

    // 2. 检查对应的 IR 文件是否存在，不存在则转换
    string base_path = ONNX_MODEL_PATH;
    size_t dot_pos = base_path.rfind(".onnx");
    if (dot_pos != string::npos) base_path = base_path.substr(0, dot_pos);
    string xml_path = base_path + ".xml";
    string bin_path = base_path + ".bin";

    bool need_convert = true;
    FILE* f_xml = fopen(xml_path.c_str(), "r");
    FILE* f_bin = fopen(bin_path.c_str(), "r");
    if (f_xml && f_bin) {
        need_convert = false;
        cout << "[INFO] IR files already exist, skipping conversion." << endl;
    }
    if (f_xml) fclose(f_xml);
    if (f_bin) fclose(f_bin);

    if (need_convert) {
        auto [xml, bin] = convertOnnxToIR(ONNX_MODEL_PATH);
        xml_path = xml;
        bin_path = bin;
    }

    // 3. 初始化推理器
    string device = "CPU";
    float conf_threshold = 0.5f;
    YoloPoseInfer infer(xml_path, bin_path, device);
    cout << "========================================" << endl;
    cout << "   YOLO-pose Image Inference Demo" << endl;
    cout << "========================================" << endl;
    cout << "Model: " << xml_path << endl;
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
