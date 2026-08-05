一个基于yolo-pose的能量机关识别及预测模块

模型训练数据及generated_code中的坐标数据来自 https://github.com/huhu23333/RM_Power_Rune_Sim 生成

使用openvino进行推理，可参考 https://github.com/huhu23333/RobotDetectionModel 中的部分安装openvino及Intel GPU驱动

编译后需在工作空间根目录下运行

不加参数运行默认使用内置视频进行测试；`-i`为参数,进入交互式图片输入模式，输入图片路径后进行单次处理并显示；`-v <视频路径>`为参数，连续识别并追踪能量机关，播放完自动重播
