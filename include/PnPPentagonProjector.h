#ifndef PNP_PENTAGON_PROJECTOR_H
#define PNP_PENTAGON_PROJECTOR_H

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

class PnPPentagonProjector {
public:
    PnPPentagonProjector(const CameraIntrinsics& intrinsics,
                         const DistortionCoefficients& distortion);

    // 对单个检测结果执行 PnP 解算并绘制五边形投影
    void drawPentagon(cv::Mat& image, const PoseDetection& det,
                      const cv::Scalar& color) const;

    // 对所有检测结果执行联合 PnP 解算并绘制白色五边形投影
    int drawCombinedPentagon(cv::Mat& image,
                              const std::vector<PoseDetection>& detections) const;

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

#endif // PNP_PENTAGON_PROJECTOR_H