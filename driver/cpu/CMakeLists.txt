cmake_minimum_required(VERSION 3.13)
project(audio_cpu_frontend LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_SKIP_RPATH TRUE)
set(ORT_LIBRARY "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")

add_library(fastenhance SHARED ../ns/src/fastenhancer.cpp ../ns/src/fastenhance_c_api.cpp)
target_include_directories(fastenhance PRIVATE ../ns/include "${ONNXRUNTIME_ROOT}/include")
target_link_libraries(fastenhance PRIVATE "${ORT_LIBRARY}")

set(TEN_VAD ../vad/cpu/vendor)
add_library(ten-vad-cpu SHARED
    ${TEN_VAD}/ten_vad.cc ${TEN_VAD}/aed.cc ${TEN_VAD}/biquad.cc
    ${TEN_VAD}/fftw.c ${TEN_VAD}/fscvrt.cc ${TEN_VAD}/pitch_est.cc ${TEN_VAD}/stft.cc)
target_include_directories(ten-vad-cpu PRIVATE ../vad/include "${ONNXRUNTIME_ROOT}/include")
target_link_libraries(ten-vad-cpu PRIVATE "${ORT_LIBRARY}" m)
