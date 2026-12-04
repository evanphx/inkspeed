#include "dispatch.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "mlx/backend/metal/device.h"
#include "mlx/fast_primitives.h"

namespace inkling {

// What MLX's generated source depends on: per input its dtype and how it's passed (scalar,
// constant (< 8 elements) or device), per output its dtype.
static constexpr int kMaxSig = 48;
struct Sig {
  int n = 0;
  uint8_t v[kMaxSig];
  bool operator==(const Sig& o) const { return n == o.n && std::memcmp(v, o.v, n) == 0; }
};

struct CompiledKernel {
  Sig sig;
  std::string name;
  MTL::ComputePipelineState* pso = nullptr;
  std::vector<std::tuple<bool, bool, bool>> shape_infos;
};

namespace {

bool use_mlx() {
  static bool v = [] {
    const char* e = std::getenv("INKSPEED_DISPATCH");
    return e && std::strcmp(e, "mlx") == 0;
  }();
  return v;
}

bool make_sig(const std::vector<mx::array>& in, const std::vector<mx::Dtype>& out, Sig& s) {
  if (in.size() + out.size() > kMaxSig) return false;
  for (auto& a : in) {
    int pass = a.ndim() == 0 ? 0 : a.size() < 8 ? 1 : 2;
    s.v[s.n++] = static_cast<uint8_t>(static_cast<int>(a.dtype().val()) * 4 + pass);
  }
  for (auto& d : out) s.v[s.n++] = static_cast<uint8_t>(128 + static_cast<int>(d.val()));
  return true;
}

class Dispatch : public mx::Primitive {
 public:
  Dispatch(mx::Stream s, std::shared_ptr<CompiledKernel> k, std::tuple<int, int, int> grid,
           std::tuple<int, int, int> tg)
      : mx::Primitive(s), k_(std::move(k)), grid_(grid), tg_(tg) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("inkspeed kernels run on the GPU only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    for (auto& o : outputs) o.set_data(mx::allocator::malloc(o.nbytes()));
    auto& enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(k_->pso);
    int idx = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& in = inputs[i];
      if (!in.flags().row_contiguous)
        throw std::runtime_error("inkspeed kernel " + k_->name + ": input " + std::to_string(i) +
                                 " is not row-contiguous");
      enc.set_input_array(in, idx++);
      if (in.ndim() > 0) {
        auto [sh, st, nd] = k_->shape_infos[i];
        int ndim = in.ndim();
        if (sh) enc.set_vector_bytes(in.shape(), ndim, idx++);
        if (st) enc.set_vector_bytes(in.strides(), ndim, idx++);
        if (nd) enc.set_bytes(ndim, idx++);
      }
    }
    for (auto& o : outputs) enc.set_output_array(o, idx++);
    auto [gx, gy, gz] = grid_;
    auto [tx, ty, tz] = tg_;
    enc.dispatch_threads(MTL::Size(gx, gy, gz),
                         MTL::Size(std::min(tx, gx), std::min(ty, gy), std::min(tz, gz)));
  }

  const char* name() const override { return k_->name.c_str(); }

 private:
  std::shared_ptr<CompiledKernel> k_;
  std::tuple<int, int, int> grid_, tg_;
};

}  // namespace

std::vector<mx::array> Kernel::operator()(
    const std::vector<mx::array>& inputs, const std::vector<mx::Shape>& output_shapes,
    const std::vector<mx::Dtype>& output_dtypes, std::tuple<int, int, int> grid,
    std::tuple<int, int, int> threadgroup,
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>>& template_args,
    std::optional<float> init_value, bool verbose, mx::StreamOrDevice s) {
  Sig sig;
  if (use_mlx() || !template_args.empty() || init_value || verbose ||
      !std::holds_alternative<std::monostate>(s) || !make_sig(inputs, output_dtypes, sig))
    return fn_(inputs, output_shapes, output_dtypes, grid, threadgroup, template_args, init_value,
               verbose, s);

  std::shared_ptr<CompiledKernel> k;
  for (auto& v : variants_)
    if (v->sig == sig) {
      k = v;
      break;
    }
  if (!k) {
    // Compile through MLX once by running its kernel. Small inputs become zeros of the same
    // shape; large ones (weights) are passed as they are, so the compile doesn't allocate a copy
    // of a 200 MB weight. A kernel that writes through an input (writes_inputs) gets zeros only.
    std::vector<mx::array> zeros;
    for (auto& a : inputs)
      zeros.push_back(!writes_inputs_ && a.nbytes() > (16u << 20) ? a : mx::zeros(a.shape(), a.dtype()));
    auto outs = fn_(zeros, output_shapes, output_dtypes, grid, threadgroup, {}, std::nullopt,
                    false, {});
    auto prim = outs[0].primitive_ptr();  // (before eval: evaluation detaches the graph)
    mx::eval(outs);
    if (std::strcmp(prim->name(), "CustomKernel") != 0) throw std::runtime_error("inkspeed dispatch: unexpected primitive");
    auto state = std::static_pointer_cast<mx::fast::CustomKernel>(prim)->state();
    k = std::make_shared<CompiledKernel>();
    k->sig = sig;
    k->name = std::get<0>(state);
    const std::string& source = std::get<1>(state);
    k->shape_infos = std::get<4>(state);
    int copts = std::get<10>(state);
    char hash[32];
    std::snprintf(hash, sizeof hash, "%zx", std::hash<std::string>{}(source));
    std::string lib_name = k->name + "_" + hash + "_" + std::to_string(copts);
    auto& d = mx::metal::device(mx::Device::gpu);
    auto* lib = d.get_library(lib_name, mx::CompileOptions(copts), [&]() -> std::string {
      throw std::runtime_error("inkspeed dispatch: library " + lib_name + " was not compiled");
    });
    k->pso = d.get_kernel(k->name, lib);
    variants_.push_back(k);
  }
  return mx::array::make_arrays(
      output_shapes, output_dtypes,
      std::make_shared<Dispatch>(mx::default_stream(mx::Device::gpu), std::move(k), grid,
                                 threadgroup),
      inputs);
}

}  // namespace inkling
