// Checkpoint loading: safetensors shards, config, and MTPLX's per-matrix affine precision.
#pragma once
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

namespace inkling {

namespace mx = mlx::core;
using json = nlohmann::json;

// mx::gather_qmm across MLX versions: 0.32.4 added a `global_scale` argument ahead of
// `sorted_indices`; this picks whichever signature the MLX at hand has.
// (A is a template parameter only so the branch not taken is never compiled.)
template <typename A = mx::array>
A gather_qmm_compat(const std::type_identity_t<A>& x, const std::type_identity_t<A>& w,
                    const std::type_identity_t<A>& scales,
                    const std::type_identity_t<std::optional<A>>& biases,
                    std::type_identity_t<std::optional<A>> lhs,
                    std::type_identity_t<std::optional<A>> rhs, int group_size, int bits,
                    const std::string& mode, bool sorted) {
  if constexpr (requires { mx::gather_qmm(x, w, scales, biases, lhs, rhs, true, group_size, bits,
                                          mode, std::optional<A>{}, sorted); })
    return mx::gather_qmm(x, w, scales, biases, lhs, rhs, true, group_size, bits, mode,
                          std::optional<A>{}, sorted);
  else
    return mx::gather_qmm(x, w, scales, biases, lhs, rhs, true, group_size, bits, mode, sorted);
}

// NVFP4 (group 16, 4 bits, transposed, no biases): Inkling's experts.
inline mx::array gather_qmm_nvfp4(const mx::array& x, const mx::array& w, const mx::array& scales,
                                  std::optional<mx::array> lhs, std::optional<mx::array> rhs,
                                  bool sorted) {
  return gather_qmm_compat(x, w, scales, std::nullopt, lhs, rhs, 16, 4, "nvfp4", sorted);
}

// A matrix stored either as plain floats or as MLX affine codes (+ per-group scales/biases).
struct Weight {
  mx::array w = mx::array(0.0f);
  std::optional<mx::array> scales, biases;
  int bits = 0, group_size = 0;

  bool affine() const { return bits > 0; }
  mx::Dtype dtype() const { return affine() ? scales->dtype() : w.dtype(); }
  int out_features() const { return w.shape(0); }
};

// y = x @ W.T  (quantized_matmul for affine weights)
mx::array linear(const mx::array& x, const Weight& W);

// 8-bit affine weights (group 64) repacked for the simdgroup matrix units: per (8-row tile,
// 64-wide step) each lane's 16 bytes are exactly the B-fragment elements it holds, so a lane
// loads 16 bytes and dequantizes straight into registers (src/fast.cpp).
struct MmaWeight {
  mx::array q = mx::array(0);   // uint32 [N/8, K/64, 32 lanes, 4 words]
  mx::array sb = mx::array(0);  // float32 [N/8, K/64, 8 rows, 2] (scale, bias)
  int N = 0, K = 0;
};
MmaWeight mma_pack(const Weight& w);
// y[.., N] = x[.., K] . W^T for up to 8 rows
mx::array mma_matmul(const mx::array& h, const MmaWeight& w, mx::Dtype out_t);

struct Checkpoint {
  std::string dir;            // the pack
  json config;                // config.json
  json text;                  // config["text_config"]
  std::unordered_map<std::string, mx::array> tensors;  // "model.llm." prefix stripped
  std::map<std::string, std::pair<int, int>> affine;   // stripped key -> (bits, group_size)
  std::vector<std::string> expert_modes;                 // per layer: "nvfp4" / "mxfp8"

  static Checkpoint load(const std::string& dir, bool include_draft = false);

  bool has(const std::string& k) const { return tensors.count(k) > 0; }
  mx::array take(const std::string& k);       // remove + return a raw tensor
  Weight take_weight(const std::string& k);   // remove + return, wrapping affine codes
  std::unordered_map<std::string, mx::array> draft;  // mtp.safetensors (optional)
};

}  // namespace inkling
