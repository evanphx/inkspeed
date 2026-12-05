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
#include "qwen4/dflash.h"
#include "mlx/mlx.h"

namespace inkling {
class ExpertCache;
}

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
  // A verify step's tape (forward with tape = true), for Model::commit to keep fewer rows:
  std::optional<mx::array> conv_full;          // DeltaNet: conv tail + the step's rows
  std::optional<mx::array> rec_tape;           // DeltaNet: the state after each row [S,1,32,128,128]
  std::optional<mx::array> ple_full, ple_ids;  // PLE: conv tail + rows; previous ids + the step's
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

  struct Out {
    mx::array logits;  // [1,T,V], or [1,1,V] with last_only
    mx::array hidden;  // [1,T,hc*hidden]: the streams before the final mix (the MTP's input)
    std::optional<mx::array> taps;  // [1,T,taps*hidden]: see set_taps
  };
  // tape: record what commit() needs to keep fewer than all T rows (a verify step).
  Out run(const mx::array& ids, std::vector<LayerState>& st, bool tape, bool last_only) const;
  // Keep the first `kept` of the last taped step's `rows` rows.
  void commit(std::vector<LayerState>& st, int kept, int rows) const;

  // The MTP head (mtp.safetensors; tools/fetch_qwen4_mtp.py): one more attention layer that
  // reads the streams at position t and the token at t+1, and predicts the token at t+2.
  bool has_mtp() const { return has_mtp_; }
  Out mtp(const mx::array& hidden, const mx::array& ids, LayerState& st) const;
  // Keep the first `kept` of the MTP's last `rows` rows.
  void mtp_commit(LayerState& st, int kept, int rows) const;

  // Have run() return the hidden state "after" these layers (a DFlash draft's target layers):
  // the mixed input of the next layer's attention block, concatenated in this order.
  void set_taps(const std::vector<int>& layers);
  mx::array embed(const mx::array& ids) const;      // [1,T,hidden]
  mx::array lm_head(const mx::array& x) const;      // the output head
  std::vector<mx::array> lm_head_weights() const;   // its (weight, scales, biases)

  const Config& config() const { return cfg_; }
  // Low-memory mode: experts kept per layer (0: all resident).
  int expert_slots() const;
  void report() const;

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
  void load_mtp(const std::string& path);
  mx::array deltanet(int l, const mx::array& x, LayerState& st, bool tape) const;
  mx::array attention(const std::string& p, const mx::array& x, LayerState& st) const;
  mx::array moe(const std::string& p, const mx::array& x) const;
  mx::array moe_batched(int l, const mx::array& x, const std::vector<uint32_t>& ids,
                        std::vector<int> distinct, const mx::array& weights) const;
  mx::array ple(int l, const mx::array& h, const mx::array& ids, LayerState& st, bool tape) const;
  static void truncate_attention(LayerState& st, int drop, int ratio);

  Config cfg_;
  std::unordered_map<std::string, mx::array> w_;
  std::unique_ptr<NGramTable> ngram_;
  bool has_mtp_ = false;
  std::vector<int> tap_at_;  // per layer: its index among the taps, or -1
  int ntaps_ = 0;
  std::unique_ptr<ExpertCache> experts_;  // low-memory mode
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
  size_t prefill_piece() const;
  int run_plain(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
                RunStats& stats);
  int run_mtp(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
              RunStats& stats);
  int run_dflash(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
                 RunStats& stats);
  int decode(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
             RunStats& stats);

  Model model_;
  std::vector<LayerState> st_;
  bool use_mtp_ = false;
  std::unique_ptr<Draft> draft_;  // DFlash 2 (preferred over the MTP head when present)
  // Per proposal position, how often it's kept when the ones before it were (a running
  // average), to choose how many proposals to verify.
  std::vector<double> keep_rate_;
  std::optional<mx::array> pend_taps_;  // kept rows' taps the draft hasn't read yet
  double mtp_rate_ = 0.5;     // how often the MTP head's guess is right (a running average)
  std::vector<double> cost_;  // ms a round: [rows] for the draft's, [0] for the MTP's
  // The MTP's context state, and the main model's stream rows it hasn't read yet. Row i pairs
  // with the token after it: pend_tok_[i], or for the last row the next token to be fed.
  LayerState mst_;
  std::optional<mx::array> pend_h_;
  std::vector<int> pend_tok_;
};

// `inkspeed golden` for Qwen4: compare against tools/qwen4_golden.py's mlx-lm run.
int golden(const std::string& path, const std::string& golden_file);
int rows_bench(const std::string& path);
int commit_check(const std::string& path);

}  // namespace inkling::qwen4
