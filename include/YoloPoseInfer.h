#ifndef YOLOPOSEINFER_H
#define YOLOPOSEINFER_H

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include "TaskPool.h"
#include <vector>
#include <string>
#include <utility>

struct PoseDetection {
    cv::Rect2f rect;                 // 边界框 (x, y, width, height) 基于原图尺寸
    int class_id;                    // 类别ID (0~7)
    float confidence;                // 置信度 (0~1)
    std::vector<cv::Point3f> keypoints; // 关键点: (x, y, visibility) 基于原图尺寸
};

/// YoloPose 命名空间：预处理类 与 推理类 共享的常量
namespace YoloPose {

// ---- 共享参数 ----
constexpr int INPUT_WIDTH   = 512;
constexpr int INPUT_HEIGHT  = 512;
constexpr int MAX_DET       = 300;
constexpr int NUM_KEYPOINTS = 32;
constexpr int NUM_CLASSES   = 8;   // 类别数（当前模型 8 分类）
constexpr int OUTPUT_DIM    = 6 + NUM_KEYPOINTS * 3;
constexpr int RAW_OUTPUT_DIM = 4 + NUM_CLASSES + NUM_KEYPOINTS * 3;  // 无 NMS 导出的原始输出通道数 (108)

// ==========================================================================
// YoloPosePreprocessor – 批量预处理（多线程 resize）
// ==========================================================================
class YoloPosePreprocessor {
public:
    /// @param num_threads  内部 TaskPool 线程数, 0 = 自动
    explicit YoloPosePreprocessor(int num_threads = 0);

    /// 批量预处理：将原始图像 resize 到 INPUT_WIDTH × INPUT_HEIGHT
    /// @param imgs  原始图像 (const 指针, 大小可不同)
    /// @param out   预处理结果写入的目标 cv::Mat (指针来自 PipelineData, 会被 resize 覆盖)
    void preprocess(const std::vector<const cv::Mat*>& imgs,
                    std::vector<cv::Mat*>& out);

private:
    TaskPool pool_;
};

// ==========================================================================
// YoloPoseInfer – 推理（接收已预处理的图像）
// ==========================================================================
class YoloPoseInfer {
public:
    YoloPoseInfer(const std::string& model_path_xml,
                  const std::string& model_path_bin,
                  const std::string& device,
                  int max_batch = 4,
                  bool manual_nms = false);

    YoloPoseInfer(const std::string& model_path_onnx,
                  const std::string& device,
                  int max_batch = 4,
                  bool manual_nms = false);

    /// 主推理接口：接收已预处理（resize 到 INPUT_WIDTH×INPUT_HEIGHT）的图像指针向量
    /// @param preprocessed_imgs  已预处理的图像指针 (尺寸统一为 INPUT_WIDTH×INPUT_HEIGHT)
    /// @param orig_ws            各原始图像的宽度 (用于后处理坐标缩放)
    /// @param orig_hs            各原始图像的高度 (用于后处理坐标缩放)
    /// @param conf_threshold     置信度阈值
    std::vector<std::vector<PoseDetection>> runInference(
        const std::vector<const cv::Mat*>& preprocessed_imgs,
        const std::vector<int>& orig_ws,
        const std::vector<int>& orig_hs,
        float conf_threshold = 0.5f);

private:
    ov::Core core;
    int max_batch_;
    bool manual_nms_ = false;   // true: 模型为无 NMS 的原始输出，需要手动 NMS
    // index i 对应 batch_size = i+1
    std::vector<ov::CompiledModel> compiled_models_;
    std::vector<ov::InferRequest> infer_requests_;

    void init(const std::string& model_path_xml,
              const std::string& model_path_bin,
              const std::string& device,
              int max_batch,
              bool manual_nms);

    static std::pair<std::string, std::string> convertOnnxToIR(const std::string& onnx_path);

    std::vector<PoseDetection> postprocess(const float* data, int num_dets,
                                            int orig_w, int orig_h,
                                            float conf_threshold);

    /// 手动 NMS 后处理（无 NMS 导出的原始输出）
    /// @param data 布局 (RAW_OUTPUT_DIM, num_anchors) 通道优先
    std::vector<PoseDetection> postprocessRaw(const float* data, int num_anchors,
                                               int orig_w, int orig_h,
                                               float conf_threshold);

    /// 执行单次批量推理（图像已预处理）
    std::vector<std::vector<PoseDetection>> inferBatch(
        const std::vector<const cv::Mat*>& preprocessed_imgs,
        int batch_idx,
        const std::vector<int>& orig_w_list,
        const std::vector<int>& orig_h_list,
        float conf_threshold);
};

} // namespace YoloPose

#endif // YOLOPOSEINFER_H
