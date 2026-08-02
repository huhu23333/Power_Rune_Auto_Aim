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

private:
    CameraIntrinsics intrinsics_;
    DistortionCoefficients distortion_;
    cv::Mat camera_matrix_;
    cv::Mat dist_coeffs_;
    std::vector<cv::Point3f> pentagon_local_;

    static std::vector<cv::Point3f> generatePentagonPoints();
};

#endif // PNP_PENTAGON_PROJECTOR_H