#include "PowerRuneTracker.h"
#include <iostream>

using namespace cv;
using namespace std;

// ==================== 静态颜色常量定义 ====================
const Scalar PowerRuneTracker::COLOR_WHITE = Scalar(255, 255, 255);
const Scalar PowerRuneTracker::COLOR_BLACK = Scalar(0, 0, 0);
const Scalar PowerRuneTracker::COLOR_GRAY  = Scalar(128, 128, 128);

// 6 种高饱和颜色 (BGR)
const Scalar PowerRuneTracker::OBJECT_PALETTE[] = {
    Scalar(0, 0, 255),      // 红
    Scalar(0, 255, 0),      // 绿
    Scalar(255, 0, 0),      // 蓝
    Scalar(0, 255, 255),    // 黄
    Scalar(255, 0, 255),    // 品红
    Scalar(255, 255, 0),    // 青
};

// ==================== 五边形顶点(局部坐标) ====================
vector<cv::Point3f> PowerRuneTracker::generatePentagonPoints() {
    constexpr float PI = 3.14159265358979323846f;
    constexpr float radius = 0.7f;
    constexpr float angle_step = 2.0f * PI / 5.0f;
    vector<cv::Point3f> pts;
    for (int i = 0; i < 5; ++i) {
        float angle = i * angle_step;
        pts.emplace_back(radius * sin(angle), 0.0f, radius * cos(angle));
    }
    return pts;
}

const vector<cv::Point3f> PowerRuneTracker::pentagon_local_ =
    PowerRuneTracker::generatePentagonPoints();

// ==================== 构造函数 ====================
PowerRuneTracker::PowerRuneTracker(const CameraIntrinsics& intrinsics)
    : intrinsics_(intrinsics)
    , distortion_{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}
    , pose_solver_(intrinsics_, distortion_)
    , coordinate_transform_()
    , y_axis_filter_()
    , y_axis_filter_inited_(false)
    , y_axis_filter_last_time_()
    , update_infos_static_{}
{
}

// ==================== process ====================
void PowerRuneTracker::process(Mat& image,
                                const vector<PoseDetection>& detections,
                                const chrono::steady_clock::time_point time) {
    // 动态设置参数（占位符）
    coordinate_transform_.updateCamOrientation(0.0f, 0.0f, 0.0f);
    coordinate_transform_.updateCamPosition(0.0f, 0.0f, 0.0f);

    // drawDetections(image, detections);

    try {
        CombinedPoseResult combined_pose = pose_solver_.estimateCombinedPose(detections);
        if (combined_pose.valid()) {
            cv::Vec3f pr_pnp_posi = coordinate_transform_.pnpTvecToPosi(combined_pose.tvec);
            cv::Vec3f pr_cam_posi = coordinate_transform_.pnpToCam_posi(pr_pnp_posi);
            cv::Vec3f pr_world_posi = coordinate_transform_.camToWorld_posi(pr_cam_posi);

            cv::Vec3f pr_cam_euler = coordinate_transform_.pnpRvecToEuler(combined_pose.rvec);
            cv::Vec3f pr_world_euler = coordinate_transform_.camToWorld_euler(pr_cam_euler);

            string label = format("%.3f   %.3f   %.3f", pr_world_posi[0], pr_world_posi[1], pr_world_posi[2]);
            putText(image, label, Point(20, 80),
                FONT_HERSHEY_SIMPLEX, 1, COLOR_WHITE, 2);
            label = format("%.3f   %.3f   %.3f", pr_world_euler[0], pr_world_euler[1], pr_world_euler[2]);
            putText(image, label, Point(20, 120),
                FONT_HERSHEY_SIMPLEX, 1, COLOR_WHITE, 2);

            cv::Mat pr_world_rot_mat = coordinate_transform_.eulerToRotationMatrix(pr_world_euler);

            // 更新滤波器
            auto now = time;
            if (!y_axis_filter_inited_) {
                y_axis_filter_.initialize(pr_world_posi, pr_world_rot_mat);
                y_axis_filter_inited_ = true;
                y_axis_filter_last_time_ = now;
            } else {
                float dt = chrono::duration<float>(now - y_axis_filter_last_time_).count();
                y_axis_filter_last_time_ = now;
                auto update_infos = y_axis_filter_.update(pr_world_posi, pr_world_rot_mat, dt);
                if (update_infos.jumped) {
                    update_infos_static_.flip = !update_infos_static_.flip;
                    update_infos_static_.a += update_infos.jump_a;
                }
            }

            // ====== 先绘制滤波后的位姿（在下层）：白色五边形 + CMY 三轴(粗线) ======
            cv::Vec3f filtered_pos = y_axis_filter_.getPosition();
            cv::Mat filtered_R = y_axis_filter_.getRotation();
            cv::Mat predicted_R = y_axis_filter_.predictRotation(0.3f);
            float filtered_omega = y_axis_filter_.getAngularVelocity();

            label = format("%.3f", filtered_omega);
            putText(image, label, Point(20, 160),
                FONT_HERSHEY_SIMPLEX, 1, COLOR_WHITE, 2);
            label = format("%d", update_infos_static_.a);
            putText(image, label, Point(200, 160),
                FONT_HERSHEY_SIMPLEX, 1, update_infos_static_.flip ? Scalar(255, 0, 255) : Scalar(0, 255, 0), 2);
            
            drawPoseAxes(
                image, filtered_pos, filtered_R,
                COLOR_WHITE, 3,                             // 白色五边形, 线宽3
                {cv::Scalar(0, 255, 255),
                 cv::Scalar(255, 0, 255),
                 cv::Scalar(255, 255, 0)}, 5,                // CMY 三轴, 线宽5
                COLOR_WHITE, 7,                               // 白色中心点, 半径7
                coordinate_transform_, pose_solver_
            );

            drawPoseAxes(
                image, filtered_pos, predicted_R,
                COLOR_WHITE, 0,                             // 白色五边形, 线宽0
                {cv::Scalar(0, 255, 255),
                 cv::Scalar(255, 0, 255),
                 cv::Scalar(255, 255, 0)}, 2,                // CMY 三轴, 线宽2
                COLOR_WHITE, 0,                               // 白色中心点, 半径0
                coordinate_transform_, pose_solver_
            );

            // // ====== 后绘制滤波前的位姿（在上层）：灰色五边形 + RGB 三轴(细线) ======
            // drawPoseAxes(
            //     image, pr_world_posi, pr_world_rot_mat,
            //     COLOR_GRAY, 2,                               // 灰色五边形, 线宽2
            //     {cv::Scalar(255, 0, 0),
            //      cv::Scalar(0, 255, 0),
            //      cv::Scalar(0, 0, 255)}, 2,                  // RGB 三轴, 线宽2
            //     COLOR_GRAY, 5,                                // 灰色中心点, 半径5
            //     coordinate_transform_, pose_solver_
            // );

            // cout << "Combined pose solved successfully" << endl;

        } else {
            // cout << "Combined pose failed, error_code: " << combined_pose.error_code << endl;
        }
    } catch (const exception&) {}
}

// ==================== drawDetections ====================
void PowerRuneTracker::drawDetections(Mat& image,
                                       const vector<PoseDetection>& detections) {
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

// ==================== drawPoseAxes ====================
void PowerRuneTracker::drawPoseAxes(
    Mat& image,
    const cv::Vec3f& world_pos,
    const cv::Mat& world_rot_mat,
    const cv::Scalar& pentagon_color,
    int pentagon_thickness,
    const array<cv::Scalar, 3>& axis_colors,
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
        vector<cv::Point2f> proj = pose_solver.projectPoints({
            cv::Point3f(p_pnp[0], p_pnp[1], p_pnp[2])
        });
        return proj.empty() ? cv::Point2f(-1, -1) : proj[0];
    };

    // 绘制五边形（世界坐标）
    if (pentagon_thickness) {
        vector<cv::Point2f> pentagon_img;
        for (const auto& pt_local : pentagon_local_) {
            cv::Mat world_vec = world_rot_mat * cv::Mat(cv::Vec3f(pt_local.x, pt_local.y, pt_local.z));
            cv::Vec3f world_pt(
                world_pos[0] + world_vec.at<float>(0, 0),
                world_pos[1] + world_vec.at<float>(1, 0),
                world_pos[2] + world_vec.at<float>(2, 0)
            );
            cv::Point2f img_pt = worldToImage(world_pt);
            pentagon_img.push_back(img_pt);
        }
        for (size_t j = 0; j < pentagon_img.size(); ++j) {
            size_t next = (j + 1) % pentagon_img.size();
            cv::line(image, pentagon_img[j], pentagon_img[next], pentagon_color, pentagon_thickness);
        }
    }

    // 绘制中心点（世界坐标原点 = world_pos）
    if (center_radius) {
        cv::Point2f center_img = worldToImage(world_pos);
        if (center_img.x >= 0) {
            cv::circle(image, center_img, center_radius, center_color, -1);
        }
    }

    // 绘制三轴
    static const array<cv::Vec3f, 3> axis_vectors = {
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