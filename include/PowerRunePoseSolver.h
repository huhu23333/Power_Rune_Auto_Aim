#ifndef POWER_RUNE_POSE_SOLVER_H
#define POWER_RUNE_POSE_SOLVER_H

#include <opencv2/opencv.hpp>
#include <vector>
#include "YoloPoseInfer.h"

struct CameraIntrinsics {
    float fx, fy, cx, cy;
    float width, height;
};

struct DistortionCoefficients {
    float k1, k2, p1, p2, k3;
};

// 联合位姿解算结果
struct CombinedPoseResult {
    cv::Mat rvec;   // 联合解算的旋转向量
    cv::Mat tvec;   // 联合解算的平移向量
    int error_code; // 0 表示成功，非零表示失败类型

    CombinedPoseResult() : error_code(1) {}
    bool valid() const { return error_code == 0; }
};

class PowerRunePoseSolver {
public:
    PowerRunePoseSolver(const CameraIntrinsics& intrinsics,
                        const DistortionCoefficients& distortion);

    // 对单个检测结果执行 PnP 位姿解算并绘制五边形投影
    void estimateSinglePose(cv::Mat& image, const PoseDetection& det,
                            const cv::Scalar& color) const;

    // 对所有检测结果执行联合 PnP 位姿解算，返回联合位姿并绘制白色五边形投影
    CombinedPoseResult estimateCombinedPose(
        cv::Mat& image,
        const std::vector<PoseDetection>& detections) const;

    std::vector<cv::Point2f> projectPoints(std::vector<cv::Point3f> pnp_points_3d) const;

private:
    CameraIntrinsics intrinsics_;
    DistortionCoefficients distortion_;
    cv::Mat camera_matrix_;
    cv::Mat dist_coeffs_;
    std::vector<cv::Point3f> pentagon_local_;

    static std::vector<cv::Point3f> generatePentagonPoints();

    // 从 rvec 中提取物体局部坐标系的 z 轴单位向量（在相机坐标系下）
    static cv::Vec3f getObjectZAxis(const cv::Mat& rvec);

    // 从 rvec 中提取物体局部坐标系的 -y 轴单位向量（在相机坐标系下）
    static cv::Vec3f getObjectNegYAxis(const cv::Mat& rvec);

    // Rodrigues 旋转公式：将向量 v 绕单位轴 k 旋转 angle 弧度
    static cv::Vec3f rotateVector(const cv::Vec3f& v, const cv::Vec3f& axis, float angle);

    // 将向量 v 投影到以 normal 为法向的平面上
    static cv::Vec3f projectToPlane(const cv::Vec3f& v, const cv::Vec3f& normal);

    // 绕 z 轴旋转 3D 点
    static cv::Point3f rotateAroundZ(const cv::Point3f& pt, float angle);
};

#endif // POWER_RUNE_POSE_SOLVER_H