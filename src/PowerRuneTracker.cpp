#include "PowerRuneTracker.h"
#include <iostream>

using namespace cv;
using namespace std;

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
TrackerResult PowerRuneTracker::process(
    const vector<PoseDetection>& detections,
    const chrono::steady_clock::time_point time)
{
    TrackerResult result;

    // 动态设置参数（占位符）
    coordinate_transform_.updateCamOrientation(0.0f, 0.0f, 0.0f);
    coordinate_transform_.updateCamPosition(0.0f, 0.0f, 0.0f);

    try {
        CombinedPoseResult combined_pose = pose_solver_.estimateCombinedPose(detections);
        if (combined_pose.valid()) {
            cv::Vec3f pr_pnp_posi = coordinate_transform_.pnpTvecToPosi(combined_pose.tvec);
            cv::Vec3f pr_cam_posi = coordinate_transform_.pnpToCam_posi(pr_pnp_posi);
            cv::Vec3f pr_world_posi = coordinate_transform_.camToWorld_posi(pr_cam_posi);

            cv::Vec3f pr_cam_euler = coordinate_transform_.pnpRvecToEuler(combined_pose.rvec);
            cv::Vec3f pr_world_euler = coordinate_transform_.camToWorld_euler(pr_cam_euler);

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

            // 组装结果
            result.valid            = true;
            result.world_pos        = pr_world_posi;
            result.world_euler      = pr_world_euler;
            result.world_rot_mat    = pr_world_rot_mat;
            result.filtered_pos     = y_axis_filter_.getPosition();
            result.filtered_R       = y_axis_filter_.getRotation();
            result.predicted_R      = y_axis_filter_.predictRotation(0.3f);
            result.filtered_omega   = y_axis_filter_.getAngularVelocity();
            result.jump_a           = update_infos_static_.a;
            result.flip             = update_infos_static_.flip;
        }
    } catch (const exception&) {}

    return result;
}