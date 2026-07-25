cmake_minimum_required(VERSION 3.16)
project(Qwen3ASR_ncnn CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- ncnn 路径（通过 -DNCNN_DIR=... 传入，或环境变量）----
if(NOT DEFINED NCNN_DIR)
  if(DEFINED ENV{NCNN_DIR})
    set(NCNN_DIR $ENV{NCNN_DIR})
  else()
    set(NCNN_DIR "F:/TencentOCR/ncnn" CACHE PATH "ncnn source root")
  endif()
endif()

set(NCNN_SRC ${NCNN_DIR})
set(NCNN_BUILD ${NCNN_DIR}/build-ncnn-omp)   # omp CPU 构建

include_directories(
  ${NCNN_SRC}/src
  ${NCNN_BUILD}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/example
)

# ncnn 静态库
add_library(ncnn_static STATIC IMPORTED)
set_target_properties(ncnn_static PROPERTIES
  IMPORTED_LOCATION ${NCNN_BUILD}/src/libncnn.a)

# ---- 公共源 ----
set(CORE_SRC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/asr_model.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizer.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/audio_frontend.cpp
)

add_library(qasr_core STATIC ${CORE_SRC})
target_link_libraries(qasr_core ncnn_static)
target_compile_definitions(qasr_core PRIVATE NCNN_VULKAN=0 ASR_PRINT_TOKENS=1)

# OpenMP（ncnn omp 构建依赖）
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(qasr_core OpenMP::OpenMP_CXX)
endif()

# AVX2 + FMA 指令集（本机支持；加速自有 C++ 循环：音频塔 / 前端 mel / 重采样）
target_compile_options(qasr_core PRIVATE -mavx2 -mfma)

# ---- 纯文本续写测试 ----
add_executable(test_text_decode ${CMAKE_CURRENT_SOURCE_DIR}/example/test_text_decode.cpp)
target_link_libraries(test_text_decode qasr_core)

# ---- 音频塔数值验证 ----
add_executable(test_audio ${CMAKE_CURRENT_SOURCE_DIR}/example/test_audio.cpp)
set_target_properties(test_audio PROPERTIES OUTPUT_NAME test_audio_run)
target_link_libraries(test_audio qasr_core)

# ---- conv warm-up 状态验证 ----
add_executable(test_conv_warmup ${CMAKE_CURRENT_SOURCE_DIR}/example/test_conv_warmup.cpp)
target_link_libraries(test_conv_warmup qasr_core)

# ---- 仅卷积阶段（跳过 encoder）快速隔离 ----
add_executable(test_conv_stage ${CMAKE_CURRENT_SOURCE_DIR}/example/test_conv_stage.cpp)
target_link_libraries(test_conv_stage qasr_core)

# ---- 完整 ASR 主程序 ----
add_executable(asr_main ${CMAKE_CURRENT_SOURCE_DIR}/example/asr_main.cpp)
target_link_libraries(asr_main qasr_core)

# ---- 流式 ASR 主程序（逐 token 打印；配合 Release/AVX2/OMP 构建）----
# 输出名用 asr_stream.exe：避开 Defender/运行中进程对 asr_main_stream.exe 的持锁
add_executable(asr_main_stream ${CMAKE_CURRENT_SOURCE_DIR}/example/asr_main.cpp)
set_target_properties(asr_main_stream PROPERTIES OUTPUT_NAME asr_stream)
target_link_libraries(asr_main_stream qasr_core)
target_compile_definitions(asr_main_stream PRIVATE ASR_PRINT_TOKENS=1)

# ---- 链接（Windows 需 pthread / kernel32 等）----
if(WIN32)
  target_link_libraries(qasr_core kernel32 user32)
endif()
