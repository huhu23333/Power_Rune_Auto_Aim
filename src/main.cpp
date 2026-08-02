#include "YoloPoseInfer.h"
#include "PowerRunePoseSolver.h"
#include "IInputMode.h"
#include "InteractiveInputMode.h"
#include "VideoInputMode.h"
#include "CoordinateTransform.h"
#include "YAxisFilter.h"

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

// 类别名称
static const char* CLASS_NAMES[] = {
    "R_red", "target_red", "arrow_red", "small_activating_red",
    "R_blue", "target_blue", "arrow_blue", "small_activating_blue"
};

static const Scalar COLOR_WHITE = Scalar(255, 255, 255);
static const Scalar COLOR_BLACK = Scalar(0, 0, 0);

// 6 种高饱和颜色 (BGR)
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
static const CameraIntrinsics intrinsics{
    650, 650,
    960, 540,
    1920, 1080
};

static const DistortionCoefficients distortion{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

// 位姿解算器（全局单例）
static const PowerRunePoseSolver pose_solver(intrinsics, distortion);

CoordinateTransform coordinate_transform;

YAxisFilter y_axis_filter;
bool y_axis_filter_inited = false;

// 绘制检测结果
static void drawResults(Mat& image, const vector<PoseDetection>& detections, float conf_threshold) {
    int obj_index = 0;
    for (const auto& det : detections) {
        if (det.confidence < conf_threshold) continue;
        Scalar obj_color = OBJECT_PALETTE[obj_index % OBJECT_PALETTE_SIZE];
        ++obj_index;
        const char* class_name = (det.class_id >= 0 && det.class_id <= 7)
            ? CLASS_NAMES[det.class_id]
            : ("Unknown:" + to_string(det.class_id)).c_str();

        rectangle(image, det.rect, obj_color, 2);

        string label = format("%s %.1f%%", class_name, det.confidence * 100.0f);
        int baseline;
        Size label_sz = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        Rect label_bg(det.rect.x, det.rect.y - label_sz.height - 5,
                      label_sz.width + 10, label_sz.height + 5);
        if (label_bg.y < 0)
            label_bg.y = det.rect.y + det.rect.height + 5;
        rectangle(image, label_bg, obj_color, FILLED);
        putText(image, label, Point(det.rect.x + 5, label_bg.y + label_sz.height - 2),
                FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1);

        for (const auto& kpt : det.keypoints) {
            if (kpt.z < 0.5f) continue;
            circle(image, Point2f(kpt.x, kpt.y), 4, obj_color, -1);
            circle(image, Point2f(kpt.x, kpt.y), 2, COLOR_BLACK, 1);
        }

        // if (det.class_id % 4 != 0) {
        //     try {
        //         pose_solver.estimateSinglePose(image, det, obj_color);
        //     } catch (const exception&) {}
        // }
    }

    try {
        CombinedPoseResult combined_pose = pose_solver.estimateCombinedPose(image, detections);
        if (combined_pose.valid()) {
            cout << "Combined pose solved successfully" << endl;
            cv::Vec3f pr_pnp_posi = coordinate_transform.pnpTvecToPosi(combined_pose.tvec);
            cv::Vec3f pr_cam_posi = coordinate_transform.pnpToCam_posi(pr_pnp_posi);
            cv::Vec3f pr_world_posi = coordinate_transform.camToWorld_posi(pr_cam_posi);

            cv::Vec3f pr_cam_euler = coordinate_transform.pnpRvecToEuler(combined_pose.rvec);
            cv::Vec3f pr_world_euler = coordinate_transform.camToWorld_euler(pr_cam_euler);

            string label = format("%.3f   %.3f   %.3f", pr_world_posi[0], pr_world_posi[1], pr_world_posi[2]);
            putText(image, label, Point(20, 80),
                FONT_HERSHEY_SIMPLEX, 1, COLOR_WHITE, 2);
            label = format("%.3f   %.3f   %.3f", pr_world_euler[0], pr_world_euler[1], pr_world_euler[2]);
            putText(image, label, Point(20, 120),
                FONT_HERSHEY_SIMPLEX, 1, COLOR_WHITE, 2);


            struct ArrorLine {
                cv::Vec3f pt_s;
                cv::Vec3f pt_e;
            };
            cv::Mat pr_world_rot_mat = coordinate_transform.eulerToRotationMatrix(pr_world_euler);
            if (y_axis_filter_inited) {
                y_axis_filter.initialize(pr_world_posi, pr_world_rot_mat);
            } else {
                y_axis_filter.update(pr_world_posi, pr_world_rot_mat);
            }
            cv::Vec3f filtered_pos = y_axis_filter.getPosition();
            cv::Mat filtered_R = y_axis_filter.getRotation();
            for (auto& [color, vec] : std::vector<std::pair<cv::Scalar, cv::Vec3f>>({
                {{0, 255, 255}, {1.0f, 0.0f, 0.0f}},
                {{255, 0, 255}, {0.0f, 1.0f, 0.0f}},
                {{255, 255, 0}, {0.0f, 0.0f, 1.0f}},
            })) {
                ArrorLine world_al;
                world_al.pt_s = filtered_pos;
                cv::Mat world_vec = filtered_R * cv::Mat(vec);
                world_al.pt_e = cv::Vec3f(
                    filtered_pos[0] + world_vec.at<float>(0, 0),
                    filtered_pos[1] + world_vec.at<float>(1, 0),
                    filtered_pos[2] + world_vec.at<float>(2, 0)
                );

                ArrorLine cam_al;
                cam_al.pt_s = coordinate_transform.worldToCam_posi(world_al.pt_s);
                cam_al.pt_e = coordinate_transform.worldToCam_posi(world_al.pt_e);

                ArrorLine pnp_al;
                pnp_al.pt_s = coordinate_transform.camToPnp_posi(cam_al.pt_s);
                pnp_al.pt_e = coordinate_transform.camToPnp_posi(cam_al.pt_e);

                std::vector<cv::Point2f> line_2d = pose_solver.projectPoints({
                    cv::Point3f(pnp_al.pt_s[0], pnp_al.pt_s[1], pnp_al.pt_s[2]),
                    cv::Point3f(pnp_al.pt_e[0], pnp_al.pt_e[1], pnp_al.pt_e[2])
                });

                cv::line(image, line_2d[0], line_2d[1], color, 5);
            }
            for (auto& [color, vec] : std::vector<std::pair<cv::Scalar, cv::Vec3f>>({
                {{255, 0, 0}, {1.0f, 0.0f, 0.0f}},
                {{0, 255, 0}, {0.0f, 1.0f, 0.0f}},
                {{0, 0, 255}, {0.0f, 0.0f, 1.0f}},
            })) {
                ArrorLine world_al;
                world_al.pt_s = pr_world_posi;
                cv::Mat world_vec = pr_world_rot_mat * cv::Mat(vec);
                world_al.pt_e = cv::Vec3f(
                    pr_world_posi[0] + world_vec.at<float>(0, 0),
                    pr_world_posi[1] + world_vec.at<float>(1, 0),
                    pr_world_posi[2] + world_vec.at<float>(2, 0)
                );

                ArrorLine cam_al;
                cam_al.pt_s = coordinate_transform.worldToCam_posi(world_al.pt_s);
                cam_al.pt_e = coordinate_transform.worldToCam_posi(world_al.pt_e);

                ArrorLine pnp_al;
                pnp_al.pt_s = coordinate_transform.camToPnp_posi(cam_al.pt_s);
                pnp_al.pt_e = coordinate_transform.camToPnp_posi(cam_al.pt_e);

                std::vector<cv::Point2f> line_2d = pose_solver.projectPoints({
                    cv::Point3f(pnp_al.pt_s[0], pnp_al.pt_s[1], pnp_al.pt_s[2]),
                    cv::Point3f(pnp_al.pt_e[0], pnp_al.pt_e[1], pnp_al.pt_e[2])
                });

                cv::line(image, line_2d[0], line_2d[1], color, 2);
            }

        } else {
            cout << "Combined pose failed, error_code: " << combined_pose.error_code << endl;
        }
    } catch (const exception&) {}
}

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

    // 3. 选择输入模式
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

    // 4. 统一主循环
    Mat frame;
    while (input_mode->getNextFrame(frame)) {
        if (frame.empty()) continue;

        // 动态设置参数（占位符）
        coordinate_transform.updateCamOrientation(0.0f, 0.0f, 0.0f);
        coordinate_transform.updateCamPosition(0.0f, 0.0f, 0.0f);

        auto start = chrono::steady_clock::now();
        vector<PoseDetection> detections = infer.infer(frame, conf_threshold);
        auto end = chrono::steady_clock::now();
        double infer_ms = chrono::duration<double, milli>(end - start).count();

        Mat display = frame.clone();
        drawResults(display, detections, conf_threshold);
        string info = format("Inference: %.1f ms | Detections: %zu | Mode: %s",
                             infer_ms, detections.size(), input_mode->getName().c_str());
        putText(display, info, Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);

        imshow("YOLO-pose Detection", display);

        int key = waitKey(input_mode->getWaitKeyDelay()) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }
        // In interactive mode, 'n' advances to next image (handled by getNextFrame returning next frame)
        // In video mode, frames auto-advance via waitKey delay
    }

    cout << "\nExiting." << endl;
    return 0;
}