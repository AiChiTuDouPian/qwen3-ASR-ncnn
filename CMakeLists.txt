cmake_minimum_required(VERSION 3.16)
project(Qwen3ASR_ncnn CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- ncnn install prefix (pass -DNCNN_DIR=<prefix>) ----
# CPU build:  cmake -B build -DNCNN_DIR=/path/to/ncnn/install_cpu
# GPU build:  cmake -B build -DNCNN_DIR=/path/to/ncnn/install
# Default: CPU-only (ASR benefits little from GPU)
if(NOT NCNN_DIR)
  if(DEFINED ENV{NCNN_DIR})
    set(NCNN_DIR $ENV{NCNN_DIR})
  else()
    set(NCNN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../ncnn/install_cpu" CACHE PATH "ncnn install prefix")
  endif()
endif()
set(ncnn_DIR "${NCNN_DIR}/lib/cmake/ncnn" CACHE PATH "" FORCE)
find_package(glslang CONFIG PATHS ${NCNN_DIR}/lib/cmake/glslang NO_DEFAULT_PATH)

find_package(ncnn CONFIG REQUIRED)
message(STATUS "ncnn ${ncnn_VERSION}  Vulkan=${NCNN_VULKAN}  prefix=${NCNN_DIR}")

# ---- SIMD optimization (optional, x86 only) ----
option(QASR_ENABLE_SIMD "Enable AVX2/FMA for audio frontend loops (x86 only)" ON)
if(QASR_ENABLE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|i386|i686" AND NOT MSVC)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-mavx2" HAS_AVX2)
  check_cxx_compiler_flag("-mfma"  HAS_FMA)
  if(HAS_AVX2)
    add_compile_options(-mavx2)
  endif()
  if(HAS_FMA)
    add_compile_options(-mfma)
  endif()
endif()

# ---- sources ----
set(CORE_SRC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/asr_model.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizer.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/audio_frontend.cpp
)

add_library(qasr_core STATIC ${CORE_SRC})
target_include_directories(qasr_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qasr_core PUBLIC ncnn)

# ncnn brings OpenMP / Threads automatically; add compile definition for ASR printing
target_compile_definitions(qasr_core PRIVATE ASR_PRINT_TOKENS=1)

# OpenMP (extra, for own loops; ncnn already brings it via find_package)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(qasr_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---- executables ----
add_executable(test_text_decode  ${CMAKE_CURRENT_SOURCE_DIR}/example/test_text_decode.cpp)
target_link_libraries(test_text_decode PRIVATE qasr_core)

add_executable(test_audio        ${CMAKE_CURRENT_SOURCE_DIR}/example/test_audio.cpp)
set_target_properties(test_audio PROPERTIES OUTPUT_NAME test_audio_run)
target_link_libraries(test_audio PRIVATE qasr_core)

add_executable(test_conv_warmup  ${CMAKE_CURRENT_SOURCE_DIR}/example/test_conv_warmup.cpp)
target_link_libraries(test_conv_warmup PRIVATE qasr_core)

add_executable(test_conv_stage   ${CMAKE_CURRENT_SOURCE_DIR}/example/test_conv_stage.cpp)
target_link_libraries(test_conv_stage PRIVATE qasr_core)

add_executable(asr_main          ${CMAKE_CURRENT_SOURCE_DIR}/example/asr_main.cpp)
target_link_libraries(asr_main PRIVATE qasr_core)

add_executable(asr_main_stream   ${CMAKE_CURRENT_SOURCE_DIR}/example/asr_main.cpp)
set_target_properties(asr_main_stream PROPERTIES OUTPUT_NAME asr_stream)
target_link_libraries(asr_main_stream PRIVATE qasr_core)
target_compile_definitions(asr_main_stream PRIVATE ASR_PRINT_TOKENS=1)

if(WIN32)
  target_link_libraries(qasr_core PUBLIC kernel32 user32)
endif()
