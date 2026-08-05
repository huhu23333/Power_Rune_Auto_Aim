#ifndef TARGET_POSITION_CALCULATOR_H
#define TARGET_POSITION_CALCULATOR_H

#include <opencv2/opencv.hpp>
#include <vector>

/**
 * @brief 根据位置、姿态旋转矩阵和旋转次数，计算目标点在世界坐标系中的位置。
 *
 * 对于每个 rotation_count，将输入姿态绕其本地 Y 轴旋转 2π/5 * count，
 * 取旋转后姿态下本地坐标 (0.0, 0.0, 0.7) 在全局坐标中的位置，加上输入位置。
 */
class TargetPositionCalculator {
public:
    /**
     * @brief 计算目标世界坐标
     * @param position         世界坐标系下的位置
     * @param rotation_matrix  3x3 浮点旋转矩阵 (CV_32F)
     * @param rotation_counts  旋转次数向量
     * @return 按顺序排列的世界坐标点向量
     */
    static std::vector<cv::Vec3f> calculate(
        const cv::Vec3f& position,
        const cv::Mat& rotation_matrix,
        const std::vector<int>& rotation_counts);
};

#endif // TARGET_POSITION_CALCULATOR_H