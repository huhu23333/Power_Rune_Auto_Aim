import os, sys
from ultralytics import YOLO

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "Model"
)
# 加载训练好的模型
input_pt_name = "best.pt"   # 替换为您的 .pt 文件路径
output_model_name = "SECDO-plussmall.onnx"
assert os.path.exists(os.path.join(MODEL_DIR, input_pt_name)) or os.path.exists(os.path.join(MODEL_DIR, output_model_name.replace(".onnx", ".pt")))
remove_path_list = [
    os.path.join(MODEL_DIR, output_model_name),
    os.path.join(MODEL_DIR, output_model_name.replace(".onnx", ".bin")),
    os.path.join(MODEL_DIR, output_model_name.replace(".onnx", ".xml"))
]
if os.path.exists(os.path.join(MODEL_DIR, input_pt_name)):
    remove_path_list.append(os.path.join(MODEL_DIR, output_model_name.replace(".onnx", ".pt")))
for n in remove_path_list:
    try:
        os.remove(n)
    except FileNotFoundError:
        pass
if os.path.exists(os.path.join(MODEL_DIR, input_pt_name)):
    os.rename(os.path.join(MODEL_DIR, input_pt_name), os.path.join(MODEL_DIR, output_model_name.replace(".onnx", ".pt")))

model = YOLO(os.path.join(MODEL_DIR, output_model_name.replace(".onnx", ".pt"))).to("cpu")

import cv2
results = model(cv2.imread("./test_inputs/000031_test.jpg"), conf=0.5)
cv2.imshow("1", results[0].plot())
cv2.waitKey(0)

# 导出 ONNX，使用静态形状、opset=11
success = model.export(
    format="onnx",
    imgsz=512,
    half=False,
    dynamic=True,
    simplify=True,
    opset=16,           # 使用 opset 11
    int8=False,
    nms=False,          # yolo26不导出 NMS
    agnostic_nms=False,
    # topk_per_class=300,
    # topk_all=300,
    iou=0.7,
    conf=0.25,
    max_det=300,
)

print(f"ONNX exported to: {success}")
