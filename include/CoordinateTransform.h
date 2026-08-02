// CoordinateTransform.h
#ifndef COORDINATE_TRANSFORM_H
#define COORDINATE_TRANSFORM_H

#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

class CoordinateTransform {
public:
    CoordinateTransform() : camera_yaw(0), camera_pitch(0), camera_roll(0), camera_x(0), camera_y(0), camera_z(0) {}
    ~CoordinateTransform() {}

    std::vector<float> pnpRvecToEuler(cv::Mat rvec);
    std::vector<float> pnpTvecToPosi(cv::Mat tvec);

    std::vector<float> rotationMatrixToEuler(const std::vector<std::vector<float>>& R);
    std::vector<std::vector<float>> eulerToRotationMatrix(float yaw, float pitch, float roll);
    std::vector<std::vector<float>> eulerToRotationMatrix(std::vector<float> euler) {
        return eulerToRotationMatrix(euler[0], euler[1], euler[2]);
    };
    
    void updateCamOrientation(float yaw, float pitch, float roll);
    void updateCamPosition(float x, float y, float z);

    std::vector<float> getCamOrientation();
    std::vector<float> getCamPosition();

    std::vector<float> pnpToCam_posi(float x_pnp, float y_pnp, float z_pnp);
    std::vector<float> pnpToCam_posi(std::vector<float> posi_pnp) {
        return pnpToCam_posi(posi_pnp[0], posi_pnp[1], posi_pnp[2]);
    };
    std::vector<float> camToPnp_posi(float x_cam, float y_cam, float z_cam);
    std::vector<float> camToPnp_posi(std::vector<float> posi_cam) {
        return camToPnp_posi(posi_cam[0], posi_cam[1], posi_cam[2]);
    };

    std::vector<float> camToWorld_posi(float x_cam, float y_cam, float z_cam);
    std::vector<float> camToWorld_posi(std::vector<float> posi_cam) {
        return camToWorld_posi(posi_cam[0], posi_cam[1], posi_cam[2]);
    };
    std::vector<float> worldToCam_posi(float x_world, float y_world, float z_world);
    std::vector<float> worldToCam_posi(std::vector<float> posi_world) {
        return worldToCam_posi(posi_world[0], posi_world[1], posi_world[2]);
    };

    std::vector<float> camToWorld_euler(float yaw_cam, float pitch_cam, float roll_cam);
    std::vector<float> camToWorld_euler(std::vector<float> euler_cam) {
        return camToWorld_euler(euler_cam[0], euler_cam[1], euler_cam[2]);
    };
    std::vector<float> worldToCam_euler(float yaw_world, float pitch_world, float roll_world);
    std::vector<float> worldToCam_euler(std::vector<float> euler_world) {
        return worldToCam_euler(euler_world[0], euler_world[1], euler_world[2]);
    };

    // 添加辅助函数
    std::vector<std::vector<float>> multiplyMatrixAndMatrix(
        const std::vector<std::vector<float>>& A, 
        const std::vector<std::vector<float>>& B);

    std::vector<float> multiplyMatrixAndVector(
        const std::vector<std::vector<float>>& A, 
        const std::vector<float>& v);

    std::vector<std::vector<float>> transposeMatrix(
        const std::vector<std::vector<float>>& A);

private:
    float camera_yaw;
    float camera_pitch;
    float camera_roll;
    float camera_x;
    float camera_y;
    float camera_z;
    
};

#endif // COORDINATE_TRANSFORMATION_H