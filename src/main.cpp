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
#include <array>
#include <cmath>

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
static const Scalar COLOR_GRAY  = Scalar(128, 128, 128);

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

// ==================== 五边形生成 ====================
static std::vector<cv::Point3f> generatePentagonPoints() {
    constexpr float PI = 3.14159265358979323846f;
    constexpr float radius = 0.7f;
    constexpr float angle_step = 2.0f * PI / 5.0f;
    std::vector<cv::Point3f> pts;
    for (int i = 0; i < 5; ++i) {
        float angle = i * angle_step;
        pts.emplace_back(radius * std::sin(angle), 0.0f, radius * std::cos(angle));
    }
    return pts;
}

static const std::vector<cv::Point3f> pentagon_local = generatePentagonPoints();

// 由世界坐标位置和旋转矩阵投影并绘制五边形与三轴
//   所有顶点(五边形/三轴终点/中心点)均通过 world→cam→PnP→image 流程投影
//   pentagon_color: 五边形颜色，若为纯黑(Scalar(0,0,0))则不绘制五边形
//   pentagon_thickness: 五边形线宽
//   axis_colors: 三轴颜色数组(3个Scalar)
//   axis_thickness: 三轴线宽
//   center_color: 中心点颜色
//   center_radius: 中心点半径
static void drawPoseAxes(
    Mat& image,
    const cv::Vec3f& world_pos,
    const cv::Mat& world_rot_mat,
    const cv::Scalar& pentagon_color,
    int pentagon_thickness,
    const std::array<cv::Scalar, 3>& axis_colors,
    int axis_thickness,
    const cv::Scalar& center_color,
    int center_radius,
    const CoordinateTransform& coordinate_transform,
    const PowerRunePoseSolver& pose_solver)
{
    // 将世界坐标点投影到图像平面的辅助函数
    auto worldToImage = [&](const cv::Vec3f& p_world) -> cv::Point2f {
        cv::Vec3f p_cam = coordinate_transform.worldToCam_posi(p_world);
        cv::Vec3f p_pnp = coordinate_transform.camToPnp_posi(p_cam);
        std::vector<cv::Point2f> proj = pose_solver.projectPoints({
            cv::Point3f(p_pnp[0], p_pnp[1], p_pnp[2])
        });
        return proj.empty() ? cv::Point2f(-1, -1) : proj[0];
    };

    // 绘制五边形（世界坐标）
    if (pentagon_color != cv::Scalar(0, 0, 0)) {
        std::vector<cv::Point2f> pentagon_img;
        for (const auto& pt_local : pentagon_local) {
            cv::Mat world_vec = world_rot_mat * cv::Mat(cv::Vec3f(pt_local.x, pt_local.y, pt_local.z));
            cv::Vec3f world_pt(
                world_pos[0] + world_vec.at<float>(0, 0),
                world_pos[1] + world_vec.at<float>(1, 0),
                world_pos[2] + world_vec.at<float>(2, 0)
            );
            cv::Point2f img_pt = worldToImage(world_pt);
            pentagon_img.push_back(img_pt);
        }
        if (pentagon_thickness)
        for (size_t j = 0; j < pentagon_img.size(); ++j) {
            size_t next = (j + 1) % pentagon_img.size();
            cv::line(image, pentagon_img[j], pentagon_img[next], pentagon_color, pentagon_thickness);
        }
    }

    // 绘制中心点（世界坐标原点 = world_pos）
    cv::Point2f center_img = worldToImage(world_pos);
    if (center_img.x >= 0 && axis_thickness) {
        cv::circle(image, center_img, center_radius, center_color, -1);
    }

    // 绘制三轴
    static const std::array<cv::Vec3f, 3> axis_vectors = {
        cv::Vec3f(1.0f, 0.0f, 0.0f),
        cv::Vec3f(0.0f, 1.0f, 0.0f),
        cv::Vec3f(0.0f, 0.0f, 1.0f)
    };

    if (axis_thickness)
    for (int i = 0; i < 3; ++i) {
        // 起点: world_pos
        cv::Point2f img_start = worldToImage(world_pos);

        // 终点: world_pos + R * axis
        cv::Mat world_vec = world_rot_mat * cv::Mat(axis_vectors[i]);
        cv::Vec3f world_end(
            world_pos[0] + world_vec.at<float>(0, 0),
            world_pos[1] + world_vec.at<float>(1, 0),
            world_pos[2] + world_vec.at<float>(2, 0)
        );
        cv::Point2f img_end = worldToImage(world_end);

        if (img_start.x >= 0 && img_end.x >= 0) {
            cv::line(image, img_start, img_end, axis_colors[i], axis_thickness);
        }
    }
}

void draw_detections(Mat& image, const vector<PoseDetection>& detections) {
    int obj_index = 0;
    for (const auto& det : detections) {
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
    }
}

// 处理检测结果
static void process(Mat& image, const vector<PoseDetection>& detections, const chrono::steady_clock::time_point time) {
    
    static const DistortionCoefficients distortion{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    static const PowerRunePoseSolver pose_solver(intrinsics, distortion);
    static CoordinateTransform coordinate_transform;
    static YAxisFilter y_axis_filter;
    static bool y_axis_filter_inited = false;
    static std::chrono::steady_clock::time_point y_axis_filter_last_time;

    // 动态设置参数（占位符）
    coordinate_transform.updateCamOrientation(0.0f, 0.0f, 0.0f);
    coordinate_transform.updateCamPosition(0.0f, 0.0f, 0.0f);

    // draw_detections(image, detections);

    try {
        CombinedPoseResult combined_pose = pose_solver.estimateCombinedPose(detections);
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

            cv::Mat pr_world_rot_mat = coordinate_transform.eulerToRotationMatrix(pr_world_euler);

            // 更新滤波器
            static struct {
                bool flip = 0;
                int a = 0;
            } update_infos_static;
            auto now = time;
            if (!y_axis_filter_inited) {
                y_axis_filter.initialize(pr_world_posi, pr_world_rot_mat);
                y_axis_filter_inited = true;
                y_axis_filter_last_time = now;
            } else {
                float dt = std::chrono::duration<float>(now - y_axis_filter_last_time).count();
                y_axis_filter_last_time = now;
                auto update_infos = y_axis_filter.update(pr_world_posi, pr_world_rot_mat, dt);
                if (update_infos.jumped) {
                    update_infos_static.flip = !update_infos_static.flip;
                    update_infos_static.a += update_infos.jump_a;
                }
            }

            // ====== 先绘制滤波后的位姿（在下层）：白色五边形 + CMY 三轴(粗线) ======
            cv::Vec3f filtered_pos = y_axis_filter.getPosition();
            cv::Mat filtered_R = y_axis_filter.getRotation();
            cv::Mat predicted_R = y_axis_filter.predictRotation(0.3f);
            float filtered_omega = y_axis_filter.getAngularVelocity();

            label = format("%.3f", filtered_omega);
            putText(image, label, Point(20, 160),
                FONT_HERSHEY_SIMPLEX, 1, COLOR_WHITE, 2);
            label = format("%d", update_infos_static.a);
            putText(image, label, Point(200, 160),
                FONT_HERSHEY_SIMPLEX, 1, update_infos_static.flip ? Scalar(255, 0, 255) : Scalar(0, 255, 0), 2);
            
            drawPoseAxes(
                image, filtered_pos, filtered_R,
                COLOR_WHITE, 3,                             // 白色五边形, 线宽3
                {cv::Scalar(0, 255, 255),
                 cv::Scalar(255, 0, 255),
                 cv::Scalar(255, 255, 0)}, 5,                // CMY 三轴, 线宽5
                COLOR_WHITE, 7,                               // 白色中心点, 半径7
                coordinate_transform, pose_solver
            );

            drawPoseAxes(
                image, filtered_pos, predicted_R,
                COLOR_WHITE, 0,                             // 白色五边形, 线宽0
                {cv::Scalar(0, 255, 255),
                 cv::Scalar(255, 0, 255),
                 cv::Scalar(255, 255, 0)}, 2,                // CMY 三轴, 线宽2
                COLOR_WHITE, 0,                               // 白色中心点, 半径0
                coordinate_transform, pose_solver
            );

            // // ====== 后绘制滤波前的位姿（在上层）：灰色五边形 + RGB 三轴(细线) ======
            // drawPoseAxes(
            //     image, pr_world_posi, pr_world_rot_mat,
            //     COLOR_GRAY, 2,                               // 灰色五边形, 线宽2
            //     {cv::Scalar(255, 0, 0),
            //      cv::Scalar(0, 255, 0),
            //      cv::Scalar(0, 0, 255)}, 2,                  // RGB 三轴, 线宽2
            //     COLOR_GRAY, 5,                                // 灰色中心点, 半径5
            //     coordinate_transform, pose_solver
            // );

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
    auto last_time = chrono::steady_clock::now();
    int last_wait_key_delay = 0;
    while (input_mode->getNextFrame(frame)) {
        auto time_for_wait_key = chrono::steady_clock::now();
        auto time = chrono::steady_clock::now();

        if (frame.empty()) continue;

        auto infer_start = chrono::steady_clock::now();
        vector<PoseDetection> detections = infer.infer(frame, conf_threshold);
        auto infer_end = chrono::steady_clock::now();
        double infer_ms = chrono::duration<double, milli>(infer_end - infer_start).count();

        Mat display = frame.clone();
        process(display, detections, time);

        double total_ms = chrono::duration<double, milli>(time - last_time).count();
        last_time = time;

        string info;
        if (total_ms > 0.0) {
            double total_fps = 1000.0 / total_ms;
            info = format("Inference: %.1f ms | Detections: %zu | Mode: %s | Total: %.1f ms (%.1f FPS, sleep %d ms)",
                          infer_ms, detections.size(), input_mode->getName().c_str(),
                          total_ms, total_fps, last_wait_key_delay);
        } else {
            info = format("Inference: %.1f ms | Detections: %zu | Mode: %s",
                          infer_ms, detections.size(), input_mode->getName().c_str());
        }
        putText(display, info, Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);

        imshow("YOLO-pose Detection", display);

        int wait_key_delay = input_mode->getWaitKeyDelay();
        if (wait_key_delay) {
            wait_key_delay = std::max(wait_key_delay - 
                static_cast<int>(std::ceil(chrono::duration<double, milli>(chrono::steady_clock::now() - time_for_wait_key).count())), 
                1);
        }
        last_wait_key_delay = wait_key_delay;
        int key = waitKey(wait_key_delay) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }
        // In interactive mode, 'n' advances to next image (handled by getNextFrame returning next frame)
        // In video mode, frames auto-advance via waitKey delay
    }

    cout << "\nExiting." << endl;
    return 0;
}