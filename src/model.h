// Inkling 2 Mini target model: a 24-layer looped MoE decoder run as 48 layer visits.
//
// Ported from MTPLX 2.13.3 `mtplx/models/inkling/model.py` (the stock reference path).
#pragma once
#include "expert_cache.h"
#include <optional>
#include <vector>

#include "weights.h"

namespace inkling {

struct Config {
  int hidden = 2304, layers = 24, heads = 24, kv_heads = 8, head_dim = 128;
  int vocab = 200058, window = 1024, conv_size = 4, block_every = 6;
  int experts_per_tok = 8;
  int core_start = 6, core_end = 18, passes = 3;
  float eps = 1e-6f, qk_clip = 22.6274f, rel_clip = 8.0f, log_alpha = 0.1f, log_floor = 8192;
  float route_scale = 8.0f, gate_cap = 4.0f, up_cap = 25.0f, logit_cap = 30.0f;
  bool value_norm = true, normalize_values = true;
  std::vector<int> local_layers;
  std::vector<int> capture_visits;  // mtp_config.target_layer_ids
  static Config from(const json& text, const json& full);
  bool sliding(int layer) const;
};

// Attention state for one layer visit: a preallocated [1, H, cap, D] buffer written in place.
// Rows [0, len) are valid and chronological. A sliding visit reads only its last window-1 old
// rows plus the new ones (compacting to the front when the buffer fills); a global visit reads
// all `len` rows. Rolling back is just `len -= n` (rows past len are overwritten later).
struct KVState {
  bool sliding = false;
  int window = 0;
  int offset = 0;  // absolute tokens seen
  int len = 0;     // valid rows in the buffer
  std::optional<mx::array> k, v;
  // Append rows; return the chronological rows the reference attention reads.
  std::pair<mx::array, mx::array> update(const mx::array& k_new, const mx::array& v_new);
  // Append rows only (fast path); afterwards rows [read_start(S), len) are the keys to read.
  void append(const mx::array& k_new, const mx::array& v_new);
  // Make room for S more rows (compacting or growing the buffers as append would); the fast
  // path then writes rows [len, len + S) itself and calls advance(S).
  void reserve(int S, const mx::Shape& rows_shape, mx::Dtype dtype);
  void advance(int S) { len += S; offset += S; }
  int read_start(int new_rows) const {
    return sliding ? std::max(0, len - new_rows - (window - 1)) : 0;
  }
  void trim(int n);
};

// Per-visit state: attention KV + the four short-convolution tails.
struct VisitState {
  KVState kv;
  std::optional<mx::array> conv[4];
  std::optional<mx::array> tape[4];  // full conv input history of the last taped forward
};

using Cache = std::vector<VisitState>;

class Convolution {
 public:
  void collect(std::vector<mx::array>& out) const {
    out.push_back(weight_);
    if (dynamic_) out.push_back(dynamic_->w);
  }
  const mx::array& weight() const { return weight_; }  // [K, C] f32
  const std::optional<Weight>& dynamic() const { return dynamic_; }
  Convolution() = default;
  Convolution(Checkpoint& ck, const std::string& stem, bool dynamic);
  // out = conv(x) (+ add, cast to out_dtype when given)
  mx::array operator()(const mx::array& x, std::optional<mx::array>& state,
                       const std::optional<mx::array>& drive = std::nullopt,
                       const std::optional<mx::array>& add = std::nullopt,
                       std::optional<mx::Dtype> out_dtype = std::nullopt,
                       mx::array* history_out = nullptr) const;

 private:
  std::optional<Weight> dynamic_;
  mx::array weight_ = mx::array(0.0f);  // [size, channels] f32
  int size_ = 0;
};

void collect(const Weight& w, std::vector<mx::array>& out);

struct Controller {
  Weight down, forget, gain;
  mx::array operator()(const mx::array& x, const mx::array& message, float eps) const;
};

struct PackedExperts {
  mx::array codes = mx::array(0.0f), scales = mx::array(0.0f), outer = mx::array(0.0f);
  mx::array operator()(const mx::array& rows, const mx::array& experts,
                       const std::optional<mx::array>& row_ids, bool sorted) const;
};

class Layer {
 public:
  Layer(Checkpoint& ck, const Config& cfg, int index);
  mx::array operator()(const mx::array& x, std::vector<mx::array>& closed, VisitState& st,
                       const std::optional<mx::array>& messages, bool tape = false) const;
  void collect(std::vector<mx::array>& out) const;  // every weight array (for eager eval)
  mx::Dtype expert_scale_dtype() const { return gate_up_.scales.dtype(); }

  // Fused decode/verify visit for T <= 8 rows (src/fast.cpp). msg_states: the pass's normed
  // prior states [1, T, P, D] (core passes 2-3), msg_queries: this layer's [4, D] queries.
  mx::array fast(const mx::array& x, std::vector<mx::array>& closed, VisitState& st,
                 const std::optional<mx::array>& msg_states, const mx::array& msg_queries,
                 bool tape) const;
  struct FastWeights;
  // Benchmark hook (fast.cpp): run this layer's expert block on given inputs. mode "wide"|"mlx".
  mx::array bench_experts(const mx::array& xin, const mx::array& sc, int W,
                          const std::string& mode) const;

 private:
  // A visit is split around the KV update + attention (whose shapes grow every step) into two
  // pure, shape-stable functions that mx::compile can fuse. Input layouts:
  //   pre:  [x, tau, conv0, conv1, messages|scalar, closed...]
  //         -> [query, k_rows, v_rows, profiles, sink, gate_lin, conv0', conv1', hist0, hist1]
  //   post: [heads_first, gate_lin, x, conv2, conv3, messages|scalar, closed...]
  //         -> [out, conv2', conv3', hist2, hist3]
  // hist* are the convolutions' full input histories, kept only by a taped (verify) forward.
  std::vector<mx::array> pre(const std::vector<mx::array>& in) const;
  std::vector<mx::array> post(const std::vector<mx::array>& in) const;
  mx::array experts(const mx::array& hidden) const;
  std::function<std::vector<mx::array>(const std::vector<mx::array>&)> pre_c_, post_c_;
  mutable std::shared_ptr<FastWeights> fw_;
  const FastWeights& fast_weights() const;

  const Config& cfg_;
  int index_;
  bool sliding_, boundary_;
  std::optional<mx::array> attn_query_;
  mx::array mlp_query_ = mx::array(0.0f);
  std::vector<mx::array> qkv_norm_;
  mx::array ffn_norm_ = mx::array(0.0f);
  Weight q_, k_, v_, r_, sink_, gate_, out_;
  mx::array q_scale_ = mx::array(0.0f), r_scale_ = mx::array(0.0f), rel_basis_ = mx::array(0.0f);
  Convolution convs_[4];
  std::vector<Controller> controllers_;
  // experts
  mx::array router_ = mx::array(0.0f), router_bias_ = mx::array(0.0f);
  PackedExperts gate_up_, down_;
};

struct ForwardOut {
  mx::array hidden;                 // [B, T, D] after final norm
  std::vector<mx::array> captures;  // per capture visit, [B, T, D]
};

class Model {
 public:
  explicit Model(Checkpoint& ck);
  Cache make_cache() const;
  // tape: record what commit() needs to roll the cache back to a prefix of these rows.
  ForwardOut forward(const mx::array& ids, Cache& cache, bool capture = false,
                     bool tape = false) const;
  // Keep the first `kept` of the `total` rows of the last taped forward; discard the rest.
  void commit(Cache& cache, int kept, int total) const;
  const Weight& unembed() const { return unembed_; }
  mx::array head(const mx::array& hidden) const;  // logits [.., vocab] f32, soft-capped
  mx::array embed(const mx::array& ids) const;
  const Config& config() const { return cfg_; }
  const std::vector<int>& visits() const { return visits_; }
  const Layer& layer(int i) const { return layers_[i]; }

 private:
  Config cfg_;
  std::vector<int> visits_;
  std::vector<Layer> layers_;
  Weight embed_, unembed_;
  std::shared_ptr<ExpertCache> experts_;  // low-memory mode
  mx::array embed_norm_ = mx::array(0.0f), final_norm_ = mx::array(0.0f),
            final_query_ = mx::array(0.0f), message_queries_ = mx::array(0.0f);
};

}  // namespace inkling
