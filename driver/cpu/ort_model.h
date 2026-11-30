#pragma once

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpu_inference {

// The frontend exports have fixed float32 tensors. Retain the input and output
// allocations for every audio hop, including recurrent state.
class FloatModel {
 public:
  explicit FloatModel(const std::string& path)
      : session_(Environment(), path.c_str(), Options()) {
    Initialize(true, &inputs_, &input_names_, &input_values_);
    Initialize(false, &outputs_, &output_names_, &output_values_);
  }

  std::size_t InputSize(const char* name) {
    return Find(inputs_, name).data.size();
  }

  std::size_t OutputSize(const char* name) {
    return Find(outputs_, name).data.size();
  }

  void SetInput(const char* name, const float* data, std::size_t count) {
    auto& tensor = Find(inputs_, name);
    if (count != tensor.data.size()) throw std::runtime_error("ONNX input size mismatch");
    std::copy_n(data, count, tensor.data.begin());
  }

  const std::vector<float>& Output(const char* name) {
    return Find(outputs_, name).data;
  }

  void ResetInputs() {
    for (auto& tensor : inputs_) std::fill(tensor.data.begin(), tensor.data.end(), 0.0f);
  }

  void Run() {
    session_.Run(Ort::RunOptions{nullptr}, input_names_.data(), input_values_.data(),
                 inputs_.size(), output_names_.data(), output_values_.data(), outputs_.size());
  }

 private:
  struct Tensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
  };

  static Ort::Env& Environment() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ax-audio-frontend");
    return env;
  }

  static Ort::SessionOptions Options() {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetExecutionMode(ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    return options;
  }

  static Tensor& Find(std::vector<Tensor>& tensors, const char* name) {
    for (auto& tensor : tensors)
      if (tensor.name == name) return tensor;
    throw std::runtime_error(std::string("missing ONNX tensor: ") + name);
  }

  void Initialize(bool input, std::vector<Tensor>* tensors,
                  std::vector<const char*>* names, std::vector<Ort::Value>* values) {
    const auto count = input ? session_.GetInputCount() : session_.GetOutputCount();
    tensors->reserve(count);
    Ort::AllocatorWithDefaultOptions allocator;
    for (std::size_t i = 0; i < count; ++i) {
      const auto name = input ? session_.GetInputNameAllocated(i, allocator)
                              : session_.GetOutputNameAllocated(i, allocator);
      const auto type = input ? session_.GetInputTypeInfo(i) : session_.GetOutputTypeInfo(i);
      const auto info = type.GetTensorTypeAndShapeInfo();
      auto shape = info.GetShape();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          std::any_of(shape.begin(), shape.end(), [](int64_t dim) { return dim <= 0; }))
        throw std::runtime_error(std::string("expected static float32 tensor: ") + name.get());
      tensors->push_back({name.get(), std::move(shape),
                          std::vector<float>(info.GetElementCount())});
    }
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    for (auto& tensor : *tensors) {
      names->push_back(tensor.name.c_str());
      values->push_back(Ort::Value::CreateTensor<float>(
          memory, tensor.data.data(), tensor.data.size(), tensor.shape.data(), tensor.shape.size()));
    }
  }

  Ort::Session session_;
  std::vector<Tensor> inputs_, outputs_;
  std::vector<const char*> input_names_, output_names_;
  std::vector<Ort::Value> input_values_, output_values_;
};

}  // namespace cpu_inference
