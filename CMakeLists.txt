cmake_minimum_required(VERSION 3.16)
project(PowerRuneAutoAim)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_BUILD_TYPE Release)

# 将可执行文件输出到项目根目录的 bin/ 文件夹
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)

# 查找 OpenVINO
find_package(OpenVINO REQUIRED)

# 查找 OpenCV
find_package(OpenCV REQUIRED)

find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)

include_directories(
    ${PROJECT_SOURCE_DIR}/generated_code
    ${PROJECT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

# 源文件
set(SOURCES
    src/main.cpp
    src/PathResolver.cpp
    src/YoloPoseInfer.cpp
    src/PowerRunePoseSolver.cpp
    src/PowerRuneVisualizer.cpp
    src/PowerRunePipeline.cpp
    src/RollPredictor.cpp
    src/InteractiveInputMode.cpp
    src/VideoInputMode.cpp
    src/CoordinateTransform.cpp
    src/YAxisFilter.cpp
    src/FrameRateCounter.cpp
    src/TargetPositionCalculator.cpp
    src/TaskPool.cpp
)

add_executable(power_rune_tracker_demo ${SOURCES})

target_link_libraries(power_rune_tracker_demo
    ${OpenCV_LIBS}
    openvino::runtime
    Ceres::ceres
)
