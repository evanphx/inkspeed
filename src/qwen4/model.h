// Qwen4-35B-A3B (text): a reference port on MLX ops, following mlx-lm's qwen4_exp model
// (mlx-lm PR #2140) layer for layer, so its numbers can be checked against that run.
//
//   40 layers: 30 Gated DeltaNet + 10 QSA attention (every 4th), each followed by an MoE
//   (256 experts, top 8, + 1 shared); the residual is 4 hyper-connection streams of 2048;
//   layer 1 adds a per-layer n-gram embedding (PLE) whose 11.5 GB table stays on disk.
//
// See docs/qwen4.md.
#pragma once
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine.h"
#include "mlx/mlx.h"

namespace inkling::qwen4 {

namespace mx = mlx::core;

struct Config {
  int hidden = 2048, layers = 40, vocab = 248320, eos = 248044;
  int heads = 16, kv_heads = 2, head_dim = 256, rope_dims = 64;
  float rope_theta = 1e7f, eps = 1e-6f;
  int lin_k_heads = 16, lin_v_heads = 32, lin_k_dim = 128, lin_v_dim = 128, conv_k = 4;
  int experts = 256, top_k = 8, moe_inter = 512, shared_inter = 512;
  int hc = 4, hc_lowrank = 256;
  int idx_heads = 4, idx_dim = 128, idx_budget = 2048, idx_ratio = 4;
  int ngram = 3, heads_per_ngram = 8, ngram_base = 10000000, ple_dim = 2048, ple_conv_k = 4;
  int seed = 1234;
  int group_size = 64, bits = 4;
  std::vector<bool> attention;  // per layer: QSA (true) or DeltaNet
  std::vector<int> ple_layers;  // 0-based
  static Config from(const nlohmann::json& full);
};

// One layer's context state.
struct LayerState {
  std::optional<mx::array> conv, rec;          // DeltaNet: conv tail [1,3,C], state [1,32,128,128]
  std::optional<mx::array> k, v;               // QSA: [1, kv_heads, T, 256]
  std::optional<mx::array> idx_raw, idx_keys;  // indexer: raw keys [1,T,128], block keys [1,nb,128]
  int offset = 0;                              // tokens seen
  std::optional<mx::array> ple_conv;           // PLE: conv tail [1,9,8192]
  std::optional<mx::array> ple_prev;           // PLE: the last ngram-1 token ids [ngram-1]
};

class NGramTable;

class Model {
 public:
  explicit Model(const std::string& path);
  ~Model();
  std::vector<LayerState> make_state() const;
  // logits [1,T,V] for the token ids [T] (int32; may still be computing on the GPU)
  mx::array forward(const mx::array& ids, std::vector<LayerState>& st) const;
  mx::array forward(const std::vector<int>& ids, std::vector<LayerState>& st) const;
  const Config& config() const { return cfg_; }

  struct QLinear {
    mx::array w = mx::array(0), s = mx::array(0), b = mx::array(0);
    mx::array operator()(const mx::array& x) const;
  };

 private:
  struct Layer;
  mx::array get(const std::string& name) const;
  QLinear qlinear(const std::string& prefix) const;
  using Fn = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
  std::vector<mx::array> run_fn(const std::string& key, const Fn& f,
                                const std::vector<mx::array>& in) const;
  std::vector<mx::array> mix_weights(const std::string& p) const;
  std::vector<mx::array> mix(const std::string& p, const mx::array& h) const;
  std::vector<mx::array> inject_mix(const std::string& p, const mx::array& h, const mx::array& x,
                                    const mx::array& inject, bool final) const;
  mx::array deltanet(int l, const mx::array& x, LayerState& st) const;
  mx::array attention(int l, const mx::array& x, LayerState& st) const;
  mx::array moe(int l, const mx::array& x) const;
  mx::array ple(int l, const mx::array& h, const mx::array& ids, LayerState& st) const;

  Config cfg_;
  std::unordered_map<std::string, mx::array> w_;
  std::unique_ptr<NGramTable> ngram_;
  mutable std::unordered_map<std::string, Fn> compiled_;
};

class Runner : public inkling::Runner {
 public:
  explicit Runner(const std::string& path);
  void reset() override;
  int run(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
          RunStats& stats) override;
  Model& model() { return model_; }

 private:
  Model model_;
  std::vector<LayerState> st_;
};

// `inkspeed golden` for Qwen4: compare against tools/qwen4_golden.py's mlx-lm run.
int golden(const std::string& path, const std::string& golden_file);

}  // namespace inkling::qwen4
