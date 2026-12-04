// Light dispatch for our Metal kernels.
//
// mx::fast::metal_kernel rebuilds the kernel's full source (header included) on every call and
// hashes it again at encode time to find the compiled library: a few µs of CPU per node, and a
// verify step has ~1,000 of them. Kernel wraps such a function: the first call with a given
// input/output signature compiles through MLX once (on zero inputs), keeps the pipeline, and
// every later call makes a small primitive that only binds buffers and dispatches.
// INKSPEED_DISPATCH=mlx keeps MLX's path.
#pragma once
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include "mlx/fast.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace inkling {

struct CompiledKernel;

class Kernel {
 public:
  Kernel(mx::fast::CustomKernelFunction fn) : fn_(std::move(fn)) {}
  // The kernel writes through an input (e.g. the K/V cache): compile it on zero copies only.
  Kernel& writes_inputs() {
    writes_inputs_ = true;
    return *this;
  }

  std::vector<mx::array> operator()(
      const std::vector<mx::array>& inputs, const std::vector<mx::Shape>& output_shapes,
      const std::vector<mx::Dtype>& output_dtypes, std::tuple<int, int, int> grid,
      std::tuple<int, int, int> threadgroup,
      const std::vector<std::pair<std::string, mx::fast::TemplateArg>>& template_args = {},
      std::optional<float> init_value = std::nullopt, bool verbose = false,
      mx::StreamOrDevice s = {});

 private:
  mx::fast::CustomKernelFunction fn_;
  bool writes_inputs_ = false;
  std::vector<std::shared_ptr<CompiledKernel>> variants_;
};

}  // namespace inkling
