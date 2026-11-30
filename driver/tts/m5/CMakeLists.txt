cmake_minimum_required(VERSION 3.13)
project(m5_tts_worker LANGUAGES CXX)

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
add_executable(m5-tts-worker vendor/main.cpp)
target_compile_features(m5-tts-worker PRIVATE cxx_std_17)
target_include_directories(m5-tts-worker PRIVATE "${AX650_SDK_DIR}/include")
target_link_libraries(m5-tts-worker PRIVATE
    "${AX650_SDK_DIR}/lib/libax_engine.so" "${AX650_SDK_DIR}/lib/libax_sys.so"
    OpenMP::OpenMP_CXX Threads::Threads)
target_link_options(m5-tts-worker PRIVATE "-Wl,-rpath-link,${AX650_SDK_DIR}/lib")
target_compile_options(m5-tts-worker PRIVATE -mcpu=cortex-a55)
set_target_properties(m5-tts-worker PROPERTIES SKIP_BUILD_RPATH TRUE)
