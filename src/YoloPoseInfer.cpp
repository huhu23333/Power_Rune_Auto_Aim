#include "YoloPoseInfer.h"
#include <iostream>
#include <cstdio>
#include <cstring>
#include <algorithm>

using namespace YoloPose;

// ==========================================================================
// YoloPosePreprocessor 实现
// ==========================================================================

YoloPosePreprocessor::YoloPosePreprocessor(int num_threads)
    : pool_(num_threads) {}

void YoloPosePreprocessor::preprocess(const std::vector<const cv::Mat*>& imgs,
                                       std::vector<cv::Mat*>& out) {
    int n = (int)imgs.size();
    pool_.run_parallel(n, [&](int i) {
        cv::resize(*imgs[i], *out[i], cv::Size(INPUT_WIDTH, INPUT_HEIGHT));
    });
}

// ==========================================================================
// YoloPoseInfer 实现
// ==========================================================================

void YoloPoseInfer::init(const std::string& model_path_xml,
                         const std::string& model_path_bin,
                         const std::string& device,
                         int max_batch,
                         bool manual_nms) {
    max_batch_ = max_batch;
    manual_nms_ = manual_nms;
    compiled_models_.reserve(max_batch_);
    infer_requests_.reserve(max_batch_);

    // 为每种 batch_size (1..max_batch_) 编译一个静态模型
    for (int bs = 1; bs <= max_batch_; ++bs) {
        auto model = core.read_model(model_path_xml, model_path_bin);

        // reshape 到固定的 batch size（此时模型还是 NCHW）
        model->reshape({{model->input().get_any_name(),
                         ov::Shape{(size_t)bs, 3, (size_t)INPUT_HEIGHT, (size_t)INPUT_WIDTH}}});

        ov::preprocess::PrePostProcessor ppp(model);
        ppp.input().tensor()
            .set_element_type(ov::element::u8)
            .set_layout("NHWC")
            .set_color_format(ov::preprocess::ColorFormat::BGR);
        ppp.input().preprocess()
            .convert_element_type(ov::element::f32)
            .convert_color(ov::preprocess::ColorFormat::RGB)
            .scale({255.f, 255.f, 255.f});
        ppp.input().model().set_layout("NCHW");
        ppp.output().tensor().set_element_type(ov::element::f32);
        model = ppp.build();

        auto compiled = core.compile_model(model, device, ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));
        auto request = compiled.create_infer_request();

        compiled_models_.push_back(std::move(compiled));
        infer_requests_.push_back(std::move(request));

        std::cout << "[YoloPose] Compiled batch=" << bs
                  << "  Input: " << compiled_models_.back().input().get_shape()
                  << "  Output: " << compiled_models_.back().output().get_shape() << std::endl;
    }

    // 预热：每种 batch 跑一次全白图像推理
    for (int bs = 1; bs <= max_batch_; ++bs) {
        cv::Mat white(INPUT_HEIGHT, INPUT_WIDTH, CV_8UC3, cv::Scalar(255, 255, 255));
        size_t single_size = (size_t)INPUT_HEIGHT * INPUT_WIDTH * 3;
        std::vector<uint8_t> blob(bs * single_size);
        for (int i = 0; i < bs; ++i)
            std::memcpy(blob.data() + i * single_size, white.data, single_size);

        ov::Tensor input_tensor(ov::element::u8,
                                {(size_t)bs, (size_t)INPUT_HEIGHT, (size_t)INPUT_WIDTH, 3},
                                blob.data());
        infer_requests_[bs - 1].set_input_tensor(input_tensor);
        infer_requests_[bs - 1].infer();
        std::cout << "[YoloPose] Warm-up batch=" << bs << " done." << std::endl;
    }
    std::cout << "[YoloPose] All " << max_batch_ << " batch models compiled and warmed up." << std::endl;
}

YoloPoseInfer::YoloPoseInfer(const std::string& model_path_xml,
                               const std::string& model_path_bin,
                               const std::string& device,
                               int max_batch,
                               bool manual_nms) {
    init(model_path_xml, model_path_bin, device, max_batch, manual_nms);
}

YoloPoseInfer::YoloPoseInfer(const std::string& model_path_onnx,
                               const std::string& device,
                               int max_batch,
                               bool manual_nms) {
    // 检查 IR 文件是否已存在
    std::string base_path = model_path_onnx;
    size_t dot_pos = base_path.rfind(".onnx");
    if (dot_pos != std::string::npos)
        base_path = base_path.substr(0, dot_pos);
    std::string xml_path = base_path + ".xml";
    std::string bin_path = base_path + ".bin";

    bool need_convert = true;
    FILE* f_xml = fopen(xml_path.c_str(), "r");
    FILE* f_bin = fopen(bin_path.c_str(), "r");
    if (f_xml && f_bin) {
        need_convert = false;
        std::cout << "[INFO] IR files already exist, skipping conversion." << std::endl;
    }
    if (f_xml) fclose(f_xml);
    if (f_bin) fclose(f_bin);

    if (need_convert) {
        auto [xml, bin] = convertOnnxToIR(model_path_onnx);
        xml_path = xml;
        bin_path = bin;
    }

    init(xml_path, bin_path, device, max_batch, manual_nms);
}

std::pair<std::string, std::string> YoloPoseInfer::convertOnnxToIR(const std::string& onnx_path) {
    ov::Core core;
    std::cout << "[INFO] Loading ONNX model: " << onnx_path << std::endl;
    auto model = core.read_model(onnx_path);

    std::string base_path = onnx_path;
    size_t dot_pos = base_path.rfind(".onnx");
    if (dot_pos != std::string::npos)
        base_path = base_path.substr(0, dot_pos);
    std::string xml_path = base_path + ".xml";
    std::string bin_path = base_path + ".bin";

    std::cout << "[INFO] Serializing model to IR format..." << std::endl;
    ov::serialize(model, xml_path, bin_path);
    std::cout << "[INFO] IR files generated: " << xml_path << ", " << bin_path << std::endl;

    return {xml_path, bin_path};
}

// 执行一次确定 batch 的推理，返回 bs 个 PoseDetection vector
std::vector<std::vector<PoseDetection>> YoloPoseInfer::inferBatch(
    const std::vector<const cv::Mat*>& preprocessed_imgs,
    int batch_idx,
    const std::vector<int>& orig_w_list,
    const std::vector<int>& orig_h_list,
    float conf_threshold) {
    int bs = batch_idx + 1;  // batch_idx 0 → batch=1
    if (bs != static_cast<int>(preprocessed_imgs.size())) {
        std::cerr << "[ERROR] inferBatch: input size mismatch" << std::endl;
        return {};
    }

    size_t single_img_size = (size_t)INPUT_HEIGHT * INPUT_WIDTH * 3;
    std::vector<uint8_t> blob(bs * single_img_size);

    // 直接拼接已预处理的图像（无需 resize）
    for (int i = 0; i < bs; ++i) {
        std::memcpy(blob.data() + i * single_img_size,
                    preprocessed_imgs[i]->data, single_img_size);
    }

    ov::Tensor input_tensor(ov::element::u8,
                            {(size_t)bs, (size_t)INPUT_HEIGHT, (size_t)INPUT_WIDTH, 3},
                            blob.data());
    auto& request = infer_requests_[batch_idx];
    request.set_input_tensor(input_tensor);
    request.infer();

    ov::Tensor output_tensor = request.get_output_tensor();
    auto shape = output_tensor.get_shape();
    if (shape.size() != 3 || shape[0] != (size_t)bs) {
        std::cerr << "[ERROR] Unexpected output shape!" << std::endl;
        return {};
    }

    float* data = output_tensor.data<float>();
    int dim1 = (int)shape[1];
    int dim2 = (int)shape[2];

    std::vector<std::vector<PoseDetection>> per_image_results;
    per_image_results.reserve(bs);

    if (manual_nms_) {
        // 无 NMS 导出的原始输出: (bs, RAW_OUTPUT_DIM, num_anchors)，通道优先
        if (dim1 != RAW_OUTPUT_DIM) {
            std::cerr << "[ERROR] Raw output channel mismatch! expected " << RAW_OUTPUT_DIM
                      << " got " << dim1 << std::endl;
            return {};
        }
        int num_anchors = dim2;
        for (int i = 0; i < bs; ++i) {
            float* batch_data = data + i * RAW_OUTPUT_DIM * num_anchors;
            per_image_results.push_back(postprocessRaw(batch_data, num_anchors,
                                                       orig_w_list[i], orig_h_list[i],
                                                       conf_threshold));
        }
    } else {
        // NMS 已内嵌的输出: (bs, num_dets, OUTPUT_DIM)
        if (dim2 != OUTPUT_DIM) {
            std::cerr << "[ERROR] NMS output dim mismatch! expected " << OUTPUT_DIM
                      << " got " << dim2 << std::endl;
            return {};
        }
        int num_dets = dim1;
        for (int i = 0; i < bs; ++i) {
            float* batch_data = data + i * num_dets * OUTPUT_DIM;
            per_image_results.push_back(postprocess(batch_data, num_dets,
                                                    orig_w_list[i], orig_h_list[i],
                                                    conf_threshold));
        }
    }
    return per_image_results;
}

std::vector<std::vector<PoseDetection>> YoloPoseInfer::runInference(
    const std::vector<const cv::Mat*>& preprocessed_imgs,
    const std::vector<int>& orig_ws,
    const std::vector<int>& orig_hs,
    float conf_threshold) {
    std::vector<std::vector<PoseDetection>> all_results;
    size_t total = preprocessed_imgs.size();
    if (total == 0)
        return all_results;

    all_results.reserve(total);

    // 贪心拆分为最优 batch 组合：尽量用 max_batch_，剩余部分取最大可能的 batch
    size_t cursor = 0;
    while (cursor < total) {
        size_t remaining = total - cursor;
        int take = static_cast<int>(std::min(remaining, (size_t)max_batch_));

        std::vector<const cv::Mat*> batch;
        std::vector<int> batch_orig_ws, batch_orig_hs;
        batch.reserve(take);
        batch_orig_ws.reserve(take);
        batch_orig_hs.reserve(take);
        for (int i = 0; i < take; ++i) {
            batch.push_back(preprocessed_imgs[cursor + i]);
            batch_orig_ws.push_back(orig_ws[cursor + i]);
            batch_orig_hs.push_back(orig_hs[cursor + i]);
        }

        auto batch_results = inferBatch(batch, take - 1,
                                        batch_orig_ws, batch_orig_hs,
                                        conf_threshold);
        for (auto& dets : batch_results)
            all_results.push_back(std::move(dets));

        cursor += take;
    }

    return all_results;
}

std::vector<PoseDetection> YoloPoseInfer::postprocess(const float* data, int num_dets,
                                                        int orig_w, int orig_h,
                                                        float conf_threshold) {
    std::vector<PoseDetection> detections;
    float scale_x = (float)orig_w / INPUT_WIDTH;
    float scale_y = (float)orig_h / INPUT_HEIGHT;

    for (int i = 0; i < num_dets; ++i) {
        const float* det = data + i * OUTPUT_DIM;
        float x1 = det[0], y1 = det[1], x2 = det[2], y2 = det[3];
        float confidence = det[4];
        int class_id = static_cast<int>(std::round(det[5]));

        if (confidence < conf_threshold || x2 <= x1 || y2 <= y1)
            continue;

        cv::Rect2f rect;
        rect.x = x1 * scale_x;
        rect.y = y1 * scale_y;
        rect.width = (x2 - x1) * scale_x;
        rect.height = (y2 - y1) * scale_y;

        std::vector<cv::Point3f> kpts;
        kpts.reserve(NUM_KEYPOINTS);
        for (int k = 0; k < NUM_KEYPOINTS; ++k) {
            float kx = det[6 + k*3 + 0] * scale_x;
            float ky = det[6 + k*3 + 1] * scale_y;
            float vis = det[6 + k*3 + 2];
            kpts.emplace_back(kx, ky, vis);
        }

        detections.push_back({rect, class_id, confidence, std::move(kpts)});
    }
    return detections;
}

std::vector<PoseDetection> YoloPoseInfer::postprocessRaw(const float* data, int num_anchors,
                                                         int orig_w, int orig_h,
                                                         float conf_threshold) {
    // data 布局 (RAW_OUTPUT_DIM, num_anchors)，通道优先：
    //   [0:4]              box (cx, cy, w, h)，已是 512 空间像素坐标
    //   [4:4+NUM_CLASSES]  类别分数（已 sigmoid）
    //   [12:...]           关键点 (x, y, vis)，x/y 为像素坐标，vis 已 sigmoid
    const float* box_ch = data;
    const float* cls_ch = data + 4 * num_anchors;
    const float* kpt_ch = data + (4 + NUM_CLASSES) * num_anchors;

    const float scale_x = (float)orig_w / INPUT_WIDTH;
    const float scale_y = (float)orig_h / INPUT_HEIGHT;

    struct Candidate {
        cv::Rect2f rect;
        int class_id = 0;
        float confidence = 0.0f;
        std::vector<cv::Point3f> keypoints;
    };
    std::vector<Candidate> candidates;

    for (int a = 0; a < num_anchors; ++a) {
        // 取 8 类中分数最大的类别
        float max_score = -1.0f;
        int cls_id = -1;
        for (int c = 0; c < NUM_CLASSES; ++c) {
            float s = cls_ch[c * num_anchors + a];
            if (s > max_score) {
                max_score = s;
                cls_id = c;
            }
        }
        if (max_score < conf_threshold) continue;

        float cx = box_ch[0 * num_anchors + a];
        float cy = box_ch[1 * num_anchors + a];
        float w  = box_ch[2 * num_anchors + a];
        float h  = box_ch[3 * num_anchors + a];
        float x1 = cx - w * 0.5f;
        float y1 = cy - h * 0.5f;
        float x2 = cx + w * 0.5f;
        float y2 = cy + h * 0.5f;
        if (x2 <= x1 || y2 <= y1) continue;

        Candidate cand;
        cand.class_id = cls_id;
        cand.confidence = max_score;
        cand.rect = cv::Rect2f(x1 * scale_x, y1 * scale_y, (x2 - x1) * scale_x, (y2 - y1) * scale_y);
        cand.keypoints.reserve(NUM_KEYPOINTS);
        for (int k = 0; k < NUM_KEYPOINTS; ++k) {
            float kx = kpt_ch[(k * 3 + 0) * num_anchors + a] * scale_x;
            float ky = kpt_ch[(k * 3 + 1) * num_anchors + a] * scale_y;
            float vis = kpt_ch[(k * 3 + 2) * num_anchors + a];
            cand.keypoints.emplace_back(kx, ky, vis);
        }
        candidates.push_back(std::move(cand));
    }

    // 按置信度降序排序，做类内 NMS
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.confidence > b.confidence; });

    constexpr float kIouThreshold = 0.7f;  // 与导出时 iou=0.7 保持一致
    std::vector<Candidate> kept;
    kept.reserve(candidates.size());
    for (const Candidate& cand : candidates) {
        bool suppressed = false;
        for (const Candidate& k : kept) {
            if (k.class_id != cand.class_id) continue;  // 仅同类之间做 NMS
            float ix1 = std::max(cand.rect.x, k.rect.x);
            float iy1 = std::max(cand.rect.y, k.rect.y);
            float ix2 = std::min(cand.rect.x + cand.rect.width, k.rect.x + k.rect.width);
            float iy2 = std::min(cand.rect.y + cand.rect.height, k.rect.y + k.rect.height);
            float iw = std::max(0.0f, ix2 - ix1);
            float ih = std::max(0.0f, iy2 - iy1);
            float inter = iw * ih;
            float area_c = cand.rect.width * cand.rect.height;
            float area_k = k.rect.width * k.rect.height;
            float iou = inter / (area_c + area_k - inter + 1e-6f);
            if (iou > kIouThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(cand);
            if ((int)kept.size() >= MAX_DET) break;
        }
    }

    std::vector<PoseDetection> detections;
    detections.reserve(kept.size());
    for (const Candidate& k : kept) {
        PoseDetection d;
        d.rect = k.rect;
        d.class_id = k.class_id;
        d.confidence = k.confidence;
        d.keypoints = k.keypoints;
        detections.push_back(std::move(d));
    }
    return detections;
}