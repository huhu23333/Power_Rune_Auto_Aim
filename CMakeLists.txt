cmake_minimum_required(VERSION 3.16)
project(YoloPoseDemo)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_BUILD_TYPE Release)

# 查找 OpenVINO
find_package(OpenVINO REQUIRED)

# 查找 OpenCV
find_package(OpenCV REQUIRED)

find_package(Eigen3 REQUIRED)

include_directories(
    ${PROJECT_SOURCE_DIR}/generated_code
    ${PROJECT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

# 源文件
set(SOURCES
    src/main.cpp
    src/YoloPoseInfer.cpp
    src/PowerRunePoseSolver.cpp
    src/InteractiveInputMode.cpp
    src/VideoInputMode.cpp
    src/CoordinateTransform.cpp
    src/YAxisFilter.cpp
)

add_executable(yolo_pose_demo ${SOURCES})

target_link_libraries(yolo_pose_demo
    ${OpenCV_LIBS}
    openvino::runtime
)

# # 可选：安装规则
# install(TARGETS yolo_pose_demo RUNTIME DESTINATION bin)
# install(DIRECTORY Model/ DESTINATION bin/Model)
