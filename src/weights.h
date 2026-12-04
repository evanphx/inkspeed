// Checkpoint loading: safetensors shards, config, and MTPLX's per-matrix affine precision.
#pragma once
#include <map>
#include <optional>
#include <string>
#include <unordered_map>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

namespace inkling {
namespace mx = mlx::core;
using json = nlohmann::json;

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

struct Checkpoint {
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
