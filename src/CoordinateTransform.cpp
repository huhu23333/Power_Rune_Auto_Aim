// CoordinateTransform.cpp
#include "CoordinateTransform.h"
#include <stdexcept>

// 坐标系定义(CamFrame)：
// x：向右，y：向前，z：向上
// yaw：绕z轴 从上方看逆时针 x轴转向y轴，pitch：绕x轴 抬头 y轴转向z轴，roll：绕y轴 从画面看顺时针 z轴转向x轴

std::vector<float> CoordinateTransform::pnpRvecToEuler(cv::Mat rvec) {
    // 此处获得的欧拉角为RestFrame中定义的坐标系的欧拉角，即：
    // x：向右，y：向前，z：向上
    // yaw：绕z轴 从上方看逆时针 x轴转向y轴，pitch：绕x轴 抬头 y轴转向z轴，roll：绕y轴 从画面看顺时针 z轴转向x轴
    std::vector<float> result = {0.0, 0.0, 0.0};
    if (rvec.empty()) return result;
    cv::Mat rmat;
    cv::Rodrigues(rvec, rmat); // 从旋转向量得到旋转矩阵

    float yaw, pitch, roll;
    pitch = std::asin(-rmat.at<double>(1, 2));
    const float epsilon = 1e-6;
    if (std::abs(std::cos(pitch)) > epsilon) {
        yaw = std::atan2(-rmat.at<double>(0, 2), rmat.at<double>(2, 2));
        roll = std::atan2(rmat.at<double>(1, 0), rmat.at<double>(1, 1));
    } else {
        roll = 0.0f;
        yaw = std::atan2(rmat.at<double>(2, 0), rmat.at<double>(0, 0));
    }
    result = {yaw, pitch, roll};
    return result;
}

std::vector<float> CoordinateTransform::pnpTvecToPosi(cv::Mat tvec) {
    std::vector<float> result =  {
        static_cast<float>(tvec.at<double>(0)), 
        static_cast<float>(tvec.at<double>(1)), 
        static_cast<float>(tvec.at<double>(2))
    };
    return result;
}

std::vector<float> CoordinateTransform::rotationMatrixToEuler(const std::vector<std::vector<float>>& R) {
    // 检查矩阵尺寸
    if (R.size() != 3 || R[0].size() != 3 || R[1].size() != 3 || R[2].size() != 3) {
        throw std::invalid_argument("Input matrix must be 3x3");
    }
    
    // 提取矩阵元素
    float M00 = R[0][0];
    float M01 = R[0][1];
    float M02 = R[0][2];
    float M10 = R[1][0];
    float M11 = R[1][1];
    float M12 = R[1][2];
    float M20 = R[2][0];
    float M21 = R[2][1];
    float M22 = R[2][2];
    
    float yaw, pitch, roll;
    
    // 计算pitch from M21
    pitch = std::asin(std::clamp(M21, -1.0f, 1.0f));
    
    // 检查万向节死锁（cos(pitch)是否接近零）
    const float epsilon = 1e-6;
    if (std::fabs(std::cos(pitch)) > epsilon) {
        // 正常情况
        yaw = std::atan2(-M01, M11);
        roll = std::atan2(-M20, M22);
    } else {
        // 万向节死锁处理
        roll = 0.0f;
        yaw = std::atan2(M10, M00);
    }
    
    // 返回欧拉角向量 [yaw, pitch, roll]
    return {yaw, pitch, roll};
}

std::vector<std::vector<float>> CoordinateTransform::eulerToRotationMatrix(float yaw, float pitch, float roll) {
    float cy = std::cos(yaw);
    float sy = std::sin(yaw);
    float cp = std::cos(pitch);
    float sp = std::sin(pitch);
    float cr = std::cos(roll);
    float sr = std::sin(roll);

    return {
        {cy * cr - sy * sp * sr, - sy * cp, cy * sr + sy * sp * cr},
        {sy * cr + cy * sp * sr, cy * cp, sy * sr - cy * sp * cr},
        {- cp * sr, sp, cp * cr}
    };
}

void CoordinateTransform::updateCamOrientation(float yaw, float pitch, float roll) {
    camera_yaw = yaw;
    camera_pitch = pitch;
    camera_roll = roll;
}

void CoordinateTransform::updateCamPosition(float x, float y, float z) {
    camera_x = x;
    camera_y = y;
    camera_z = z;
}

std::vector<float> CoordinateTransform::getCamOrientation() {
    return {camera_yaw, camera_pitch, camera_roll};
}

std::vector<float> CoordinateTransform::getCamPosition() {
    return {camera_x, camera_y, camera_z};
}

std::vector<float> CoordinateTransform::pnpToCam_posi(float x_pnp, float y_pnp, float z_pnp) {
    return {x_pnp, z_pnp, -y_pnp};
}

std::vector<float> CoordinateTransform::camToPnp_posi(float x_cam, float y_cam, float z_cam) {
    return {x_cam, -z_cam, y_cam};
}

std::vector<float> CoordinateTransform::camToWorld_posi(float x_cam, float y_cam, float z_cam) {
    // 使用旋转矩阵方法
    auto R = eulerToRotationMatrix(camera_yaw, camera_pitch, camera_roll);
    std::vector<float> v = {x_cam, y_cam, z_cam};
    std::vector<float> v_rotated = multiplyMatrixAndVector(R, v);
    
    return {v_rotated[0] + camera_x, v_rotated[1] + camera_y, v_rotated[2] + camera_z};
}

std::vector<float> CoordinateTransform::worldToCam_posi(float x_world, float y_world, float z_world) {
    // 使用旋转矩阵方法
    auto R = eulerToRotationMatrix(camera_yaw, camera_pitch, camera_roll);
    std::vector<float> v = {x_world - camera_x, y_world - camera_y, z_world - camera_z};
    // 使用旋转矩阵的转置（逆）
    std::vector<float> v_rotated = multiplyMatrixAndVector(transposeMatrix(R), v);
    
    return v_rotated;
}

std::vector<std::vector<float>> CoordinateTransform::multiplyMatrixAndMatrix(
    const std::vector<std::vector<float>>& A, 
    const std::vector<std::vector<float>>& B) 
{
    if (A.size() != 3 || B.size() != 3 || A[0].size() != 3 || B[0].size() != 3) {
        throw std::invalid_argument("Matrices must be 3x3");
    }

    std::vector<std::vector<float>> result(3, std::vector<float>(3, 0.0f));
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                result[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return result;
}

std::vector<float> CoordinateTransform::multiplyMatrixAndVector(
    const std::vector<std::vector<float>>& A, 
    const std::vector<float>& v) 
{
    if (A.size() != 3 || v.size() != 3 || A[0].size() != 3) {
        throw std::invalid_argument("Matrices must be 3x3 and Vector must be 3");
    }

    std::vector<float> result(3, 0.0f);
    
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            result[i] += A[i][j] * v[j];
        }
    }
    
    return result;
}

std::vector<std::vector<float>> CoordinateTransform::transposeMatrix(
    const std::vector<std::vector<float>>& A) 
{
    if (A.size() != 3 || A[0].size() != 3) {
        throw std::invalid_argument("Matrices must be 3x3");
    }

    std::vector<std::vector<float>> result(3, std::vector<float>(3, 0.0f));
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
                result[i][j] += A[j][i];
        }
    }
    return result;
}

// 修正后的函数
std::vector<float> CoordinateTransform::camToWorld_euler(float yaw_cam, float pitch_cam, float roll_cam) {
    auto camRotationMatrix = eulerToRotationMatrix(camera_yaw, camera_pitch, camera_roll);
    auto objectRotationMatrix = eulerToRotationMatrix(yaw_cam, pitch_cam, roll_cam);
    auto worldRotationMatrix = multiplyMatrixAndMatrix(camRotationMatrix, objectRotationMatrix);
    
    // 使用正确的欧拉角提取方法
    return rotationMatrixToEuler(worldRotationMatrix);
}

// 修正后的函数
std::vector<float> CoordinateTransform::worldToCam_euler(float yaw_world, float pitch_world, float roll_world) {
    auto camRotationMatrix = eulerToRotationMatrix(camera_yaw, camera_pitch, camera_roll);
    // 计算相机旋转矩阵的逆（转置）
    std::vector<std::vector<float>> camRotationMatrixInv = transposeMatrix(camRotationMatrix);
    
    auto objectRotationMatrix = eulerToRotationMatrix(yaw_world, pitch_world, roll_world);
    auto camRotationResult = multiplyMatrixAndMatrix(camRotationMatrixInv, objectRotationMatrix);
    
    // 使用正确的欧拉角提取方法
    return rotationMatrixToEuler(camRotationResult);
}
