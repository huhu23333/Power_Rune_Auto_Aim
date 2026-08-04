#include "PowerRuneTracker.h"

PowerRuneTracker::PowerRuneTracker(YoloPoseInfer& infer,
                                   const CameraIntrinsics& intrinsics,
                                   const DistortionCoefficients& distortion,
                                   float conf_threshold)
    : infer_(infer)
    , conf_threshold_(conf_threshold)
    , pose_solver_(intrinsics, distortion)
    , coordinate_transform_()
    , y_axis_filter_()
    , visualizer_()
    , first_frame_(true)
{}

PowerRuneTracker::ProcessResult
PowerRuneTracker::process(const cv::Mat& frame,
                          const std::chrono::steady_clock::time_point& frame_timestamp)
{
    ProcessResult result;

    float dt = 0.0f;
    if (!first_frame_) {
        dt = std::chrono::duration<float>(frame_timestamp - last_frame_timestamp_).count();
    }
    last_frame_timestamp_ = frame_timestamp;
    first_frame_ = false;

    // 动态设置相机位姿（占位符）
    coordinate_transform_.updateCamOrientation(0.0f, 0.25f, 0.0f);
    coordinate_transform_.updateCamPosition(0.0f, 0.0f, 0.0f);

    // 推理
    std::vector<PoseDetection> detections = infer_.infer(frame, conf_threshold_);

    // 打包可视化数据
    VisualizationData vis_data;
    vis_data.detection.detections = detections;

    // 数据处理: 位姿解算 + 坐标转换 + 滤波 + 预测
    CombinedPoseResult combined_pose = pose_solver_.estimateCombinedPose(detections);
    if (combined_pose.valid()) {
        // 多步连续转换: tvec → 世界位置
        cv::Vec3f pr_world_posi = coordinate_transform_.pnpTvecToWorldPosi(combined_pose.tvec);
        // 多步连续转换: rvec → 世界欧拉角
        cv::Vec3f pr_world_euler = coordinate_transform_.pnpRvecToWorldEuler(combined_pose.rvec);
        cv::Mat pr_world_rot_mat = CoordinateTransform::eulerToRotationMatrix(pr_world_euler);

        // 填充可视化数据
        vis_data.raw_pose.world_pos   = pr_world_posi;
        vis_data.raw_pose.world_euler = pr_world_euler;
        vis_data.raw_pose.world_tvec  = combined_pose.tvec;
        vis_data.raw_pose.world_rot_mat = pr_world_rot_mat;

        // Y轴滤波 (自动初始化 + 更新，dt 在 filter 内部自动计算)
        if (std::chrono::duration<float>(frame_timestamp - last_valid_timestamp_).count() < 0.1f) {
            y_axis_filter_.update(pr_world_posi, pr_world_rot_mat, frame_timestamp, true);
        } else {
            y_axis_filter_.update(pr_world_posi, pr_world_rot_mat, frame_timestamp, false);
        }
        last_valid_timestamp_ = frame_timestamp;

        // 填充可视化数据
        vis_data.filtered_pose.filtered_omega = y_axis_filter_.getAngularVelocity();
        vis_data.filtered_pose.jump_a         = y_axis_filter_.getJumpA();
        vis_data.filtered_pose.flip           = y_axis_filter_.getFlip();
        vis_data.filtered_pose.filtered_pos   = y_axis_filter_.getPosition();
        vis_data.filtered_pose.filtered_R     = y_axis_filter_.getRotation(true);
        vis_data.predicted_pose.predicted_R   = y_axis_filter_.predictRotation(0.3f, true);
    } else {
        if (std::chrono::duration<float>(frame_timestamp - last_valid_timestamp_).count() > 3.0f) {
            y_axis_filter_.reset();
        }
    }


    // 可视化绘制
    cv::Mat display = frame.clone();
    visualizer_.render(display, vis_data,
                       coordinate_transform_,
                       pose_solver_);

    result.display = display;
    result.detection_count = detections.size();
    return result;
}