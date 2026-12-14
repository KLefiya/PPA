cmake_minimum_required(VERSION 3.18)
project(sem_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs photo)

# ONNX Runtime: point ONNXRUNTIME_DIR at an unpacked release
# (https://github.com/microsoft/onnxruntime/releases, onnxruntime-linux-x64-<ver>.tgz).
set(ONNXRUNTIME_DIR "" CACHE PATH "Root of an ONNX Runtime release (include/ and lib/)")
find_path(ORT_INCLUDE onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_DIR}/include REQUIRED)
find_library(ORT_LIB onnxruntime HINTS ${ONNXRUNTIME_DIR}/lib REQUIRED)

add_library(semcore src/preprocess.cpp src/classical.cpp src/classifier.cpp src/gate.cpp)
target_include_directories(semcore PUBLIC include ${ORT_INCLUDE})
target_link_libraries(semcore PUBLIC ${OpenCV_LIBS} ${ORT_LIB})
target_compile_options(semcore PRIVATE -Wall -Wextra -Wpedantic)

add_executable(sem_infer src/main.cpp)
target_link_libraries(sem_infer PRIVATE semcore)
target_compile_options(sem_infer PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(sem_infer PROPERTIES BUILD_RPATH "${ONNXRUNTIME_DIR}/lib")
