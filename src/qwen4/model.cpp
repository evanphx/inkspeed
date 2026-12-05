#include "qwen4/model.h"

#include <dispatch/dispatch.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>

#include "dispatch.h"
#include "expert_cache.h"
#include "files.h"
#include "gputime.h"
#include "weights.h"
#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/fast.h"
#include "mlx/primitives.h"

namespace inkling::qwen4 {

using json = nlohmann::json;
using clk = std::chrono::steady_clock;

namespace {

// A scalar in x's dtype: MLX's C++ scalars are float32 and would promote bf16 operands, where
// Python's (in the reference) take the other operand's dtype.
mx::array sc(const mx::array& x, double v) { return mx::array(static_cast<float>(v), x.dtype()); }

mx::array silu(const mx::array& x) { return mx::multiply(x, mx::sigmoid(x)); }

// mlx-lm's RMSNorm(dim, group_size=d): normalize each d-wide slice, then scale by the weight.
mx::array group_norm(const mx::array& x, const mx::array& w, int d, float eps) {
  auto shape = x.shape();
  auto g = shape;
  g.back() = shape.back() / d;
  g.push_back(d);
  auto y = mx::reshape(mx::fast::rms_norm(mx::reshape(x, g), std::nullopt, eps), shape);
  return mx::multiply(y, w);
}

// splitmix64 and the n-gram hash constants (mlx-lm qwen4_exp/layers.py).
constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull, kM1 = 0xBF58476D1CE4E5B9ull,
                   kM2 = 0x94D049BB133111EBull;
constexpr int kPrime1 = 10007;

uint64_t splitmix64(uint64_t v) {
  v += kGamma;
  v = (v ^ (v >> 30)) * kM1;
  v = (v ^ (v >> 27)) * kM2;
  return v ^ (v >> 31);
}

bool is_prime(int64_t v) {
  if (v < 2) return false;
  if (v % 2 == 0) return v == 2;
  for (int64_t d = 3; d * d <= v; d += 2)
    if (v % d == 0) return false;
  return true;
}

// The packed gated-delta recurrence kernel from mlx-lm (mlx_lm/kernels/gated_delta.py,
// "gated_delta_step_packed_btree", MIT), specialized to Dk = 128 and scalar gates: four lanes
// own a value row, each keeps 32 state elements in registers.
const char* kGatedDeltaSource = R"(
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) state[i] = static_cast<float>(i_state[i]);
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                         ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);
          auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out = ((part[0] + part[1]) + (part[2] + part[3])) +
                      ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) y[dv_idx] = static_cast<InT>(out);
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
          if (Tape) {  // the state after every row: [T, B*Hv, Dv, Dk]
            for (int i = 0; i < values_per_lane; ++i) o_state[i] = static_cast<StT>(state[i]);
            o_state += NS * Dv * Dk;
          }
        }
        if (!Tape)
          for (int i = 0; i < values_per_lane; ++i) o_state[i] = static_cast<StT>(state[i]);
)";

// tape: the second output is the state after each row, [T, ...state shape], instead of the last.
std::pair<mx::array, mx::array> gated_delta(const mx::array& q, const mx::array& k,
                                            const mx::array& v, const mx::array& g,
                                            const mx::array& beta, const mx::array& state,
                                            bool tape = false) {
  int T = q.shape(1), Hk = q.shape(2), Hv = v.shape(2), Dv = v.shape(3);
  static Kernel kernel = mx::fast::metal_kernel("qwen4_gated_delta",
                                                {"q", "k", "v", "g", "beta", "state_in", "T"},
                                                {"y", "state_out"}, kGatedDeltaSource);
  auto st_shape = state.shape();
  if (tape) st_shape.insert(st_shape.begin(), T);
  auto out = kernel({q, k, v, g, beta, state, mx::array(T)},
                    {{1, T, Hv, Dv}, st_shape}, {q.dtype(), state.dtype()},
                    {32, Dv / 8, Hv}, {32, 2, 1},
                    {{"InT", q.dtype()}, {"StT", state.dtype()}, {"Dk", 128}, {"Dv", Dv},
                     {"Hk", Hk}, {"Hv", Hv}, {"NS", static_cast<int>(state.size() / (Dv * 128))},
                     {"Tape", tape}});
  return {out[0], out[1]};
}

}  // namespace

Config Config::from(const json& full) {
  Config c;
  const json& t = full.contains("text_config") ? full["text_config"] : full;
  c.hidden = t.at("hidden_size");
  c.layers = t.at("num_hidden_layers");
  c.vocab = t.at("vocab_size");
  c.eos = t.at("eos_token_id").is_array() ? t["eos_token_id"][0].get<int>() : t["eos_token_id"].get<int>();
  c.heads = t.at("num_attention_heads");
  c.kv_heads = t.at("num_key_value_heads");
  c.head_dim = t.at("head_dim");
  auto& rope = t.at("rope_parameters");
  c.rope_theta = rope.at("rope_theta").get<float>();
  c.rope_dims = static_cast<int>(c.head_dim * rope.value("partial_rotary_factor", 1.0));
  c.eps = t.at("rms_norm_eps");
  c.lin_k_heads = t.at("linear_num_key_heads");
  c.lin_v_heads = t.at("linear_num_value_heads");
  c.lin_k_dim = t.at("linear_key_head_dim");
  c.lin_v_dim = t.at("linear_value_head_dim");
  c.conv_k = t.at("linear_conv_kernel_dim");
  c.experts = t.at("num_experts");
  c.top_k = t.at("num_experts_per_tok");
  c.moe_inter = t.at("moe_intermediate_size");
  c.shared_inter = t.at("shared_expert_intermediate_size");
  c.hc = t.at("hc_count");
  c.hc_lowrank = t.at("hc_lowrank");
  c.idx_heads = t.at("indexer_n_heads");
  c.idx_dim = t.at("indexer_head_dim");
  c.idx_budget = t.at("indexer_budget");
  c.idx_ratio = t.at("indexer_compress_ratio");
  c.ngram = t.at("ngram_size");
  c.heads_per_ngram = t.at("heads_per_ngram");
  c.ngram_base = t.at("ngram_vocab_size_base");
  c.ple_dim = t.at("ple_embed_dim");
  c.ple_conv_k = t.value("ple_conv_kernel_size", 4);
  c.seed = t.value("seed", 1234);
  for (auto& lt : t.at("layer_types")) {
    auto s = lt.get<std::string>();
    c.attention.push_back(s == "full_attention" || s == "indexed_attention");
  }
  for (auto& p : t.at("ple_layer_ids")) c.ple_layers.push_back(p.get<int>() - 1);  // (counts from 1)
  if (full.contains("quantization")) {
    c.group_size = full["quantization"].value("group_size", 64);
    c.bits = full["quantization"].value("bits", 4);
  }
  if (c.lin_k_dim != 128) throw std::runtime_error("qwen4: the DeltaNet kernel needs key dim 128");
  return c;
}

// ---------------------------------------------------------------------------------------------
// The n-gram embedding tables (16 heads of ~10M rows x 128, 4-bit): read from disk a row at a
// time, never loaded.

class NGramTable {
 public:
  NGramTable(const std::string& path, const Config& c, int layer, int ple_index) : c_(c) {
    auto& files = ModelFiles::at(path);
    auto index = json::parse(files.text("model.safetensors.index.json"))["weight_map"];
    int heads = (c.ngram - 1) * c.heads_per_ngram;
    // Table sizes: consecutive primes from ngram_base; hash multipliers from the seed.
    int64_t p = c.ngram_base - 1;
    for (int g = 0; g < (ple_index + 1) * heads; ++g) {
      do ++p;
      while (!is_prime(p));
      if (g >= ple_index * heads) sizes_.push_back(p);
    }
    uint64_t half = std::max<uint64_t>(1, (uint64_t(INT64_MAX) / c.vocab) / 2);
    uint64_t seed = c.seed + uint64_t(kPrime1) * ple_index;
    for (int i = 0; i < c.ngram; ++i)
      mults_.push_back(2 * (splitmix64(seed + kGamma * uint64_t(i + 1)) % half) + 1);
    std::map<std::string, std::pair<FileSlice, json>> headers;
    for (int h = 0; h < heads; ++h) {
      std::string stem = "model.layers." + std::to_string(layer) +
                         ".ple.ple_embedding.ngram_embedding." + std::to_string(h) + ".";
      Head hd;
      const char* parts[3] = {"weight", "scales", "biases"};
      for (int i = 0; i < 3; ++i) {
        std::string key = stem + parts[i];
        std::string shard = index.at(key);
        auto it = headers.find(shard);
        if (it == headers.end()) {
          auto sl = files.slice(shard);
          uint64_t n = 0;
          if (pread(sl.fd, &n, 8, sl.offset) != 8) throw std::runtime_error("bad shard " + shard);
          std::string hj(n, '\0');
          if (pread(sl.fd, hj.data(), n, sl.offset + 8) != static_cast<ssize_t>(n))
            throw std::runtime_error("bad shard header " + shard);
          sl.offset += 8 + n;  // (data starts after the header)
          it = headers.emplace(shard, std::make_pair(sl, json::parse(hj))).first;
        }
        auto& [sl, hdr] = it->second;
        auto& e = hdr.at(key);
        uint64_t b0 = e["data_offsets"][0], b1 = e["data_offsets"][1];
        int64_t rows = e["shape"][0];
        if (rows != sizes_[h]) throw std::runtime_error("qwen4: n-gram table " + key + " has the wrong size");
        hd.fd[i] = sl.fd;
        hd.off[i] = sl.offset + b0;
        hd.row[i] = (b1 - b0) / rows;
        if (i == 1) scale_dtype_ = e["dtype"] == "F16" ? mx::float16 : mx::bfloat16;
      }
      heads_.push_back(hd);
    }
  }

  // For S new tokens `ids` after the ngram-1 tokens `prev_in`: write the last ngram-1 tokens to
  // `prev_out`, and each token's table rows, in head order, packed (4-bit codes to w, scales and
  // biases to sc and bi). Runs on MLX's CPU stream (NGramLookup), reading rows from disk.
  void fill(const int32_t* ids, int S, const int32_t* prev_in, int32_t* prev_out, uint8_t* w,
            uint8_t* sc, uint8_t* bi) const {
    int n = c_.ngram, eos = c_.eos, heads = heads_.size();
    std::vector<int64_t> hist(prev_in, prev_in + (n - 1));
    hist.insert(hist.end(), ids, ids + S);
    for (int i = 0; i < n - 1; ++i) prev_out[i] = static_cast<int32_t>(hist[hist.size() - (n - 1) + i]);
    size_t wb = heads_[0].row[0], sb = heads_[0].row[1];
    std::vector<Read> reads;
    reads.reserve(size_t(S) * heads * 3);
    std::vector<int64_t> tok(n);
    for (int t = 0; t < S; ++t) {
      // tokens[s] = x[t - s]; an older token past an EOS reads as EOS
      tok[0] = hist[n - 1 + t];
      tok[1] = hist[n - 2 + t];
      for (int s = 2; s < n; ++s) tok[s] = tok[s - 1] == eos ? eos : hist[n - 1 - s + t];
      uint64_t mixed = uint64_t(tok[0]) * mults_[0];
      for (int s = 1; s < n; ++s) {
        mixed ^= uint64_t(tok[s]) * mults_[s];
        int lo = (s - 1) * c_.heads_per_ngram;
        for (int h = lo; h < lo + c_.heads_per_ngram; ++h) {
          int64_t row = int64_t(mixed % uint64_t(sizes_[h]));
          size_t i = size_t(t) * heads + h;
          auto& hd = heads_[h];
          uint8_t* dst[3] = {w + i * wb, sc + i * sb, bi + i * sb};
          for (int k = 0; k < 3; ++k)
            reads.push_back({hd.fd[k], dst[k], hd.row[k], off_t(hd.off[k] + row * hd.row[k]), false});
        }
      }
    }
    // The rows are scattered over 11.5 GB, so most reads of new text miss the page cache and
    // wait on the SSD (~0.1 ms each, 48 a token): issue them all at once.
    dispatch_apply_f(reads.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     reads.data(), [](void* ctx, size_t i) {
                       auto& r = static_cast<Read*>(ctx)[i];
                       r.failed = pread(r.fd, r.dst, r.len, r.off) != static_cast<ssize_t>(r.len);
                     });
    for (auto& r : reads)
      if (r.failed) throw std::runtime_error("qwen4: n-gram table read failed");
  }
  int heads() const { return heads_.size(); }
  int code_words() const { return heads_[0].row[0] / 4; }
  int groups() const { return heads_[0].row[1] / 2; }
  mx::Dtype scale_dtype() const { return scale_dtype_; }

 private:
  struct Read {
    int fd;
    uint8_t* dst;
    size_t len;
    off_t off;
    bool failed;
  };
  struct Head {
    int fd[3];
    uint64_t off[3], row[3];
  };
  const Config& c_;
  std::vector<int64_t> sizes_;
  std::vector<uint64_t> mults_;
  std::vector<Head> heads_;
  mx::Dtype scale_dtype_ = mx::bfloat16;
};

// ---------------------------------------------------------------------------------------------

// The n-gram lookup as an MLX operation on the CPU stream: inputs [ids [S], prev [ngram-1]] (int32,
// possibly still being computed on the GPU), outputs [codes, scales, biases, new prev]. As an op in
// the graph, the next decode step can be queued before its token is known: MLX runs the lookup
// when the token is ready, while the GPU works on the step's first layer.
class NGramLookup : public mx::Primitive {
 public:
  NGramLookup(mx::Stream s, const NGramTable* t) : mx::Primitive(s), t_(t) {}
  void eval_cpu(const std::vector<mx::array>& in, std::vector<mx::array>& out) override {
    for (auto& o : out) o.set_data(mx::allocator::malloc(o.nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    for (auto& a : in) enc.set_input_array(a);
    for (auto& o : out) enc.set_output_array(o);
    enc.dispatch([t = t_, ids = in[0], prev = in[1], w = out[0], sc = out[1], bi = out[2],
                  np = out[3]]() mutable {
      t->fill(ids.data<int32_t>(), ids.size(), prev.data<int32_t>(), np.data<int32_t>(),
              w.data<uint8_t>(), sc.data<uint8_t>(), bi.data<uint8_t>());
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("NGramLookup runs on the CPU stream");
  }
  const char* name() const override { return "NGramLookup"; }

 private:
  const NGramTable* t_;
};

// {embedding rows [S, heads * 128], new prev}
static std::pair<mx::array, mx::array> ngram_embed(const NGramTable& t, const Config& c,
                                                   const mx::array& ids, const mx::array& prev) {
  int S = ids.size(), R = S * t.heads();
  auto cpu = mx::default_stream(mx::Device::cpu);
  auto outs = mx::array::make_arrays(
      {{R, t.code_words()}, {R, t.groups()}, {R, t.groups()}, prev.shape()},
      {mx::uint32, mx::uint16, mx::uint16, mx::int32}, std::make_shared<NGramLookup>(cpu, &t),
      {mx::astype(ids, mx::int32, cpu), mx::astype(prev, mx::int32, cpu)});
  auto rows = mx::dequantize(outs[0], mx::view(outs[1], t.scale_dtype()),
                             mx::view(outs[2], t.scale_dtype()), c.group_size, c.bits);
  return {mx::reshape(rows, {S, -1}), outs[3]};
}

Model::Model(const std::string& path) {
  auto& files = ModelFiles::at(path);
  auto config = json::parse(files.text("config.json"));
  cfg_ = Config::from(config);
  auto index = json::parse(files.text("model.safetensors.index.json"))["weight_map"];
  std::set<std::string> shards;
  for (auto& [k, v] : index.items()) shards.insert(v.get<std::string>());
  // Low-memory mode: the routed experts stay on disk, and an ExpertCache keeps some of each
  // layer's in slots (docs/low-memory.md).
  int slots = expert_slots_requested();
  for (auto& shard : shards) {
    auto [arrays, meta] = mx::load_safetensors(files.reader(shard));
    for (auto& [k, a] : arrays) {
      if (k.find(".ngram_embedding.") != std::string::npos) continue;
      if (slots && k.find(".mlp.switch_mlp.") != std::string::npos) continue;
      w_.insert_or_assign(k, a);
    }
  }
  if (slots) {
    std::vector<std::vector<std::string>> keys(cfg_.layers);
    for (int l = 0; l < cfg_.layers; ++l)
      for (auto* n : {"up_proj", "gate_proj", "down_proj"})  // (moe_fn's order)
        for (auto* part : {".weight", ".scales", ".biases"})
          keys[l].push_back("model.layers." + std::to_string(l) + ".mlp.switch_mlp." + n + part);
    experts_ = std::make_unique<ExpertCache>(path, keys, cfg_.experts, slots);
  }
  if (cfg_.ple_layers.size() != 1) throw std::runtime_error("qwen4: one PLE layer expected");
  ngram_ = std::make_unique<NGramTable>(path, cfg_, cfg_.ple_layers[0], 0);
  const char* e = std::getenv("INKSPEED_MTP");
  if (files.exists("mtp.safetensors") && !(e && std::string(e) == "0")) load_mtp(path);
}

// Qwen's bf16 MTP tensors, prepared as mlx-lm's sanitize and convert prepare the main model's:
// `1 + w` norms, the block inject merged into the mix's down projection, the experts split into
// gate and up, and every linear but the router quantized (4 bits, groups of 64).
void Model::load_mtp(const std::string& path) {
  auto [raw, meta] = mx::load_safetensors(ModelFiles::at(path).reader("mtp.safetensors"));
  auto ends = [](const std::string& k, const std::string& tail) {
    return k.size() >= tail.size() && k.compare(k.size() - tail.size(), tail.size(), tail) == 0;
  };
  auto put = [&](const std::string& k, mx::array v) {
    mx::eval(v);
    w_.insert_or_assign(k, v);
  };
  auto quant = [&](const std::string& p, const mx::array& v) {
    auto q = mx::quantize(v, cfg_.group_size, cfg_.bits);
    mx::eval(q);
    w_.insert_or_assign(p + ".weight", q[0]);
    w_.insert_or_assign(p + ".scales", q[1]);
    w_.insert_or_assign(p + ".biases", q[2]);
  };
  for (auto& [k, v] : raw) {
    if (ends(k, "block_inject_weight.weight")) continue;  // (merged below)
    bool norm = false;
    for (auto* n : {"pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "hc_norm.weight",
                    "q_norm.weight", "k_norm.weight", "q_layernorm.weight", "k_layernorm.weight"})
      norm |= ends(k, n);
    if (norm) {
      put(k, mx::add(v, mx::array(1.0f, v.dtype())));
    } else if (ends(k, "mlp.gate.weight")) {
      put(k, v);
    } else if (ends(k, "experts.gate_up_proj")) {
      auto base = k.substr(0, k.size() - std::string("experts.gate_up_proj").size());
      int mid = v.shape(1) / 2;
      quant(base + "switch_mlp.gate_proj", mx::slice(v, {0, 0, 0}, {v.shape(0), mid, v.shape(2)}));
      quant(base + "switch_mlp.up_proj", mx::slice(v, {0, mid, 0}, {v.shape(0), 2 * mid, v.shape(2)}));
    } else if (ends(k, "experts.down_proj")) {
      quant(k.substr(0, k.size() - std::string("experts.down_proj").size()) + "switch_mlp.down_proj", v);
    } else if (ends(k, "input_mix_weight_down.weight")) {
      auto p = k.substr(0, k.size() - std::string("input_mix_weight_down.weight").size());
      auto inject = raw.find(p + "block_inject_weight.weight");
      quant(p + "input_mix_weight_down",
            inject == raw.end() ? v : mx::concatenate({v, inject->second}, 0));
    } else if (ends(k, ".weight")) {
      quant(k.substr(0, k.size() - 7), v);
    } else {
      throw std::runtime_error("qwen4: unexpected MTP tensor " + k);
    }
  }
  has_mtp_ = true;
}

Model::~Model() = default;

int Model::expert_slots() const { return experts_ ? experts_->slots() : 0; }

void Model::report() const {
  if (experts_) experts_->report();
}

mx::array Model::get(const std::string& name) const {
  auto it = w_.find(name);
  if (it == w_.end()) throw std::runtime_error("qwen4: missing tensor " + name);
  return it->second;
}

Model::QLinear Model::qlinear(const std::string& p) const {
  return {get(p + ".weight"), get(p + ".scales"), get(p + ".biases")};
}

mx::array Model::QLinear::operator()(const mx::array& x) const {
  return mx::quantized_matmul(x, w, s, b, /*transpose=*/true, 64, 4, "affine");
}

std::vector<LayerState> Model::make_state() const { return std::vector<LayerState>(cfg_.layers); }

// mlx-lm's GatedResidual on [h, norm_w, down (w,s,b), up (w,s,b)]: mixes the 4 streams into
// one block input, and (combine) the per-stream scales for adding the block's output back.
static std::vector<mx::array> mix_streams(const Config& c, const std::vector<mx::array>& in,
                                          size_t at, const mx::array& h, bool combine) {
  int d = c.hidden, hc = c.hc, lr = c.hc_lowrank;
  auto ql = [&](const mx::array& x, size_t i) {
    return mx::quantized_matmul(x, in[i], in[i + 1], in[i + 2], true, c.group_size, c.bits, "affine");
  };
  auto normed = group_norm(h, in[at], d, c.eps);
  auto down = ql(normed, at + 1);
  auto lead = down.shape();
  lead.pop_back();
  auto part = [&](int a, int b) {
    auto start = mx::Shape(down.ndim(), 0), stop = down.shape();
    start.back() = a;
    stop.back() = b;
    return mx::slice(down, start, stop);
  };
  auto w = silu(mx::divide(part(0, lr), sc(down, hc)));
  w = mx::sigmoid(ql(w, at + 4));
  auto shp = lead;
  shp.push_back(hc);
  shp.push_back(d);
  auto mixed = mx::mean(mx::multiply(mx::reshape(w, shp), mx::reshape(normed, shp)), -2);
  if (!combine) return {mixed};
  return {mixed, mx::multiply(sc(down, 2), mx::sigmoid(mx::divide(part(lr, lr + hc), sc(down, hc))))};
}

static mx::array inject_into(const mx::array& hyper, const mx::array& x, const mx::array& inject) {
  auto added = mx::multiply(mx::expand_dims(x, -2), mx::expand_dims(inject, -1));  // [..,hc,d]
  return mx::add(hyper, mx::reshape(added, hyper.shape()));
}

static bool fast_path() {
  static bool on = [] {
    const char* e = std::getenv("INKSPEED_FAST");
    return !(e && std::string(e) == "0");
  }();
  return on;
}

// f, compiled once under `key` (the fast path), or as it is (prompts, and INKSPEED_FAST=0: exactly
// mlx-lm's numbers; compilation fuses element-wise chains, which rounds differently).
std::vector<mx::array> Model::run_fn(const std::string& key, const Fn& f,
                                     const std::vector<mx::array>& in) const {
  // Only decode-sized inputs: fusion cuts per-op overhead, which is what limits decode; prompts
  // are GPU-bound, and some fused functions get very slow over thousands of rows.
  if (!fast_path() || in[0].shape(1) > 8) return f(in);
  auto it = compiled_.find(key);
  if (it == compiled_.end()) it = compiled_.emplace(key, mx::compile(f)).first;
  return it->second(in);
}

std::vector<mx::array> Model::mix_weights(const std::string& p) const {
  return {get(p + ".hc_norm.weight"),
          get(p + ".input_mix_weight_down.weight"), get(p + ".input_mix_weight_down.scales"),
          get(p + ".input_mix_weight_down.biases"),
          get(p + ".input_mix_weight_up.weight"), get(p + ".input_mix_weight_up.scales"),
          get(p + ".input_mix_weight_up.biases")};
}

// Mix h for the next block: {mixed, inject}.
std::vector<mx::array> Model::mix(const std::string& p, const mx::array& h) const {
  auto in = mix_weights(p);
  in.insert(in.begin(), h);
  const Config& c = cfg_;
  return run_fn("mix", [&c](const std::vector<mx::array>& in) {
    return mix_streams(c, in, 1, in[0], true);
  }, in);
}

// Add the last block's output into h, then mix for the next block: {h', mixed, inject}
// (final: {h', mixed}, the model's last mixer).
std::vector<mx::array> Model::inject_mix(const std::string& p, const mx::array& h, const mx::array& x,
                                         const mx::array& inject, bool final) const {
  auto in = mix_weights(p);
  in.insert(in.begin(), {h, x, inject});
  const Config& c = cfg_;
  return run_fn(final ? "inject_mix_final" : "inject_mix", [&c, final](const std::vector<mx::array>& in) {
    auto h2 = inject_into(in[0], in[1], in[2]);
    auto m = mix_streams(c, in, 3, h2, !final);
    m.insert(m.begin(), h2);
    return m;
  }, in);
}

// DeltaNet on [x, conv tail, state, in_proj_qkv/z/b/a (w,s,b each), conv1d, A_log, dt_bias,
// norm, out_proj (w,s,b)] -> {out, conv tail, state}.
// tape: {out, conv tail + rows, the state after each row}.
static std::vector<mx::array> deltanet_fn(const Config& c, const std::vector<mx::array>& in,
                                          bool tape) {
  const auto& x = in[0];
  int S = x.shape(1), nk = c.lin_k_heads, nv = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim,
      K = c.conv_k;
  int key_dim = nk * dk, conv_dim = key_dim * 2 + nv * dv;
  auto ql = [&](const mx::array& v, size_t i) {
    return mx::quantized_matmul(v, in[i], in[i + 1], in[i + 2], true, c.group_size, c.bits, "affine");
  };
  auto mixed = ql(x, 3);
  auto z = mx::reshape(ql(x, 6), {1, S, nv, dv});
  auto b = ql(x, 9);
  auto a = ql(x, 12);
  auto conv_in = mx::concatenate({in[1], mixed}, 1);
  int L = conv_in.shape(1);
  auto conv_tail = mx::contiguous(mx::slice(conv_in, {0, L - (K - 1), 0}, {1, L, conv_dim}));
  auto conv = silu(mx::conv1d(conv_in, in[15], 1, 0, 1, conv_dim));
  auto q = mx::reshape(mx::slice(conv, {0, 0, 0}, {1, S, key_dim}), {1, S, nk, dk});
  auto k = mx::reshape(mx::slice(conv, {0, 0, key_dim}, {1, S, 2 * key_dim}), {1, S, nk, dk});
  auto v = mx::reshape(mx::slice(conv, {0, 0, 2 * key_dim}, {1, S, conv_dim}), {1, S, nv, dv});
  // normalize_qk: L2 norm with the 1/sqrt(dk) readout scale folded into q
  double inv = 1.0 / std::sqrt(double(dk));
  float rms_eps = static_cast<float>(1e-6 * inv * inv);
  q = mx::multiply(sc(q, inv * inv), mx::fast::rms_norm(q, std::nullopt, rms_eps));
  k = mx::multiply(sc(k, inv), mx::fast::rms_norm(k, std::nullopt, rms_eps));
  auto beta = mx::sigmoid(b);
  auto A = mx::exp(mx::astype(in[16], mx::float32));
  auto sp = mx::add(a, in[17]);
  auto softplus = mx::logaddexp(sp, mx::zeros_like(sp));
  auto g = mx::exp(mx::multiply(mx::negative(A), softplus));
  auto [y, new_rec] = gated_delta(q, k, v, g, beta, in[2], tape);
  // gated RMSNorm (sigmoid gate), then out_proj
  auto normed = mx::fast::rms_norm(y, in[18], c.eps);
  auto gated = mx::astype(mx::multiply(normed, mx::sigmoid(mx::astype(z, mx::float32))), y.dtype());
  return {ql(mx::reshape(gated, {1, S, nv * dv}), 19), tape ? conv_in : conv_tail, new_rec};
}

mx::array Model::deltanet(int l, const mx::array& x, LayerState& st, bool tape) const {
  std::string p = "model.layers." + std::to_string(l) + ".linear_attn.";
  int conv_dim = cfg_.lin_k_heads * cfg_.lin_k_dim * 2 + cfg_.lin_v_heads * cfg_.lin_v_dim;
  if (!st.conv) st.conv = mx::zeros({1, cfg_.conv_k - 1, conv_dim}, x.dtype());
  if (!st.rec) st.rec = mx::zeros({1, cfg_.lin_v_heads, cfg_.lin_v_dim, cfg_.lin_k_dim}, mx::float32);
  std::vector<mx::array> in{x, *st.conv, *st.rec};
  for (auto* n : {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"})
    for (auto* part : {".weight", ".scales", ".biases"}) in.push_back(get(p + n + part));
  for (auto* n : {"conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight",
                  "out_proj.scales", "out_proj.biases"})
    in.push_back(get(p + n));
  const Config& c = cfg_;
  auto out = run_fn(tape ? "deltanet_tape" : "deltanet", [&c, tape](const std::vector<mx::array>& in) {
    return deltanet_fn(c, in, tape);
  }, in);
  if (tape) {
    int S = x.shape(1), L = out[1].shape(1), C = out[1].shape(2);
    st.conv_full = out[1];
    st.rec_tape = out[2];
    st.conv = mx::slice(out[1], {0, L - (cfg_.conv_k - 1), 0}, {1, L, C});
    st.rec = mx::take(out[2], S - 1, 0);
  } else {
    st.conv = out[1];
    st.rec = out[2];
  }
  return out[0];
}

// p: the layer's "...self_attn." prefix.
mx::array Model::attention(const std::string& p, const mx::array& x, LayerState& st) const {
  int S = x.shape(1), H = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
  int offset = st.offset;
  auto qg = mx::reshape(qlinear(p + "q_proj")(x), {1, S, H, 2 * D});
  auto q = mx::slice(qg, {0, 0, 0, 0}, {1, S, H, D});
  auto gate = mx::reshape(mx::slice(qg, {0, 0, 0, D}, {1, S, H, 2 * D}), {1, S, H * D});
  q = mx::transpose(mx::fast::rms_norm(q, get(p + "q_norm.weight"), cfg_.eps), {0, 2, 1, 3});
  auto k = mx::fast::rms_norm(mx::reshape(qlinear(p + "k_proj")(x), {1, S, KV, D}),
                              get(p + "k_norm.weight"), cfg_.eps);
  k = mx::transpose(k, {0, 2, 1, 3});
  auto v = mx::transpose(mx::reshape(qlinear(p + "v_proj")(x), {1, S, KV, D}), {0, 2, 1, 3});
  q = mx::fast::rope(q, cfg_.rope_dims, false, cfg_.rope_theta, 1.0f, offset);
  k = mx::fast::rope(k, cfg_.rope_dims, false, cfg_.rope_theta, 1.0f, offset);
  st.k = st.k ? mx::concatenate({*st.k, k}, 2) : k;
  st.v = st.v ? mx::concatenate({*st.v, v}, 2) : v;
  int kv_len = offset + S;

  // QSA indexer: keep its raw keys and the keys of complete 4-token blocks; past the budget,
  // each query attends only to its top blocks and its own partial block.
  std::string ip = p + "indexer.";
  int r = cfg_.idx_ratio, ih = cfg_.idx_heads, id = cfg_.idx_dim;
  auto qk = qlinear(ip + "index_qk_proj")(x);
  auto raw = mx::reshape(mx::slice(qk, {0, 0, ih * id}, {1, S, (ih + 1) * id}), {1, S, id});
  st.idx_raw = st.idx_raw ? mx::concatenate({*st.idx_raw, raw}, 1) : raw;
  {
    // Each new row's window of the r rows ending at it (zeros before the first token), pooled,
    // normed and rotated to the block's first position, as mlx-lm computes them; the rows that
    // end a block are the block keys.
    int start = kv_len - S - (r - 1);
    auto rows = mx::slice(*st.idx_raw, {0, std::max(start, 0), 0}, {1, kv_len, id});
    if (start < 0) rows = mx::pad(rows, {{0, 0}, {-start, 0}, {0, 0}});
    rows = mx::contiguous(rows);
    int m = rows.shape(1);
    auto windows = mx::as_strided(rows, {1, S, r, id}, {int64_t(m) * id, id, id, 1}, 0);
    auto pooled = mx::astype(mx::mean(mx::astype(windows, mx::float32), 2), raw.dtype());
    auto bk = mx::fast::rope(mx::fast::rms_norm(pooled, get(ip + "k_layernorm.weight"), cfg_.eps),
                             cfg_.rope_dims, false, cfg_.rope_theta, 1.0f, start);
    std::vector<int> ends;
    for (int i = 0; i < S; ++i)
      if ((kv_len - S + i + 1) % r == 0) ends.push_back(i);
    if (!ends.empty()) {
      auto sel = mx::take(bk, mx::array(ends.data(), {int(ends.size())}, mx::int32), 1);
      st.idx_keys = st.idx_keys ? mx::concatenate({*st.idx_keys, sel}, 1) : sel;
    }
  }
  st.offset = kv_len;

  std::string mode = S > 1 ? "causal" : "";
  std::optional<mx::array> mask;
  if (kv_len > cfg_.idx_budget) {
    int n_blocks = kv_len / r, topk = std::min(cfg_.idx_budget / r, n_blocks);
    auto iq = mx::reshape(mx::slice(qk, {0, 0, 0}, {1, S, ih * id}), {1, S, ih, id});
    iq = mx::transpose(mx::fast::rms_norm(iq, get(ip + "q_layernorm.weight"), cfg_.eps), {0, 2, 1, 3});
    iq = mx::astype(mx::fast::rope(iq, cfg_.rope_dims, false, cfg_.rope_theta, 1.0f, offset), mx::float32);
    auto kb = mx::slice(*st.idx_keys, {0, 0, 0}, {1, n_blocks, id});
    auto scores = mx::matmul(iq, mx::swapaxes(mx::expand_dims(mx::astype(kb, mx::float32), 1), -1, -2));
    scores = mx::divide(mx::sum(mx::maximum(scores, mx::array(0.0f)), 1), mx::array(std::sqrt(float(id))));
    auto qpos = mx::add(mx::arange(S), mx::array(offset + 1));
    auto n_complete = mx::floor_divide(qpos, mx::array(r));  // [S]
    auto cols = mx::arange(n_blocks);
    bool all_visible = offset + 1 >= n_blocks * r;
    if (!all_visible)
      scores = mx::where(mx::less(cols, mx::expand_dims(n_complete, -1)), scores,
                         mx::array(-INFINITY));
    auto top = mx::slice(mx::argpartition(mx::negative(scores), topk - 1, -1), {0, 0, 0}, {1, S, topk});
    auto best = mx::take_along_axis(scores, top, -1);
    auto ids = mx::concatenate({top, mx::reshape(n_complete, {1, S, 1})}, -1);
    auto tok = mx::reshape(mx::add(mx::multiply(mx::expand_dims(ids, -1), mx::array(r)), mx::arange(r)),
                           {1, S, -1});
    auto picked = mx::concatenate({mx::greater(best, mx::array(-INFINITY)), mx::ones({1, S, 1}, mx::bool_)}, -1);
    auto valid = mx::logical_and(mx::repeat(picked, r, -1),
                                 mx::less_equal(tok, mx::expand_dims(mx::arange(kv_len - S, kv_len), -1)));
    tok = mx::where(valid, mx::minimum(tok, mx::array(kv_len - 1)), mx::array(kv_len));
    auto keep = mx::zeros({1, S, kv_len + 1}, mx::bool_);
    keep = mx::put_along_axis(keep, tok, mx::array(true), -1);
    mask = mx::expand_dims(mx::slice(keep, {0, 0, 0}, {1, S, kv_len}), 1);
    mode = "array";
  }
  float scale = 1.0f / std::sqrt(float(D));
  auto out = mask ? mx::fast::scaled_dot_product_attention(q, *st.k, *st.v, scale, "array", *mask)
                  : mx::fast::scaled_dot_product_attention(q, *st.k, *st.v, scale, mode);
  out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {1, S, H * D});
  return qlinear(p + "o_proj")(mx::multiply(out, mx::sigmoid(gate)));
}

// The router: {top-k expert ids [1,S,K] (uint32), their weights}.
static std::vector<mx::array> route_fn(const Config& c, const mx::array& x, const mx::array& router) {
  int S = x.shape(1), K = c.top_k;
  auto logits = mx::matmul(mx::astype(x, mx::float32), mx::transpose(router));
  auto idx = mx::slice(mx::argpartition(mx::negative(logits), K - 1, -1), {0, 0, 0}, {1, S, K});
  auto w = mx::softmax(mx::take_along_axis(logits, idx, -1), -1, /*precise=*/false);
  return {idx, w};
}

// The shared expert, gated; in[at..]: shared gate/up/down (w,s,b each), shared gate (w,s,b).
static mx::array shared_fn(const Config& c, const mx::array& x, const std::vector<mx::array>& in,
                           size_t at) {
  auto ql = [&](const mx::array& v, size_t i) {
    return mx::quantized_matmul(v, in[i], in[i + 1], in[i + 2], true, c.group_size, c.bits, "affine");
  };
  auto shared = ql(mx::multiply(silu(ql(x, at)), ql(x, at + 3)), at + 6);
  return mx::multiply(mx::sigmoid(ql(x, at + 9)), shared);
}

// The experts for routed ids `idx` (expert numbers, or slots in low-memory mode) with weights w,
// plus the shared expert; in[at..] holds switch up/gate/down (w,s,b each), shared gate/up/down
// (w,s,b each), shared gate (w,s,b).
static mx::array experts_fn(const Config& c, const mx::array& x, const mx::array& idx,
                            const mx::array& w, const std::vector<mx::array>& in, size_t at) {
  int S = x.shape(1), K = c.top_k;
  auto ql = [&](const mx::array& v, size_t i) {
    return mx::quantized_matmul(v, in[i], in[i + 1], in[i + 2], true, c.group_size, c.bits, "affine");
  };
  // SwitchGLU: rows sorted by expert when there are many (as mlx-lm does at >= 64 pairs)
  auto xe = mx::expand_dims(x, {-2, -3});  // [1,S,1,1,D]
  bool sort = idx.size() >= 64;
  mx::array ri = idx, inv = mx::array(0);
  if (sort) {
    auto flat = mx::flatten(idx);
    auto order = mx::argsort(flat);
    inv = mx::argsort(order);
    xe = mx::take(mx::flatten(xe, 0, -3), mx::floor_divide(order, mx::array(K, mx::uint32)), 0);
    ri = mx::take(flat, order, 0);
  }
  auto sw = [&](size_t i, const mx::array& v) {
    return gather_qmm_compat(v, in[i], in[i + 1], in[i + 2], std::nullopt, ri, c.group_size,
                             c.bits, "affine", sort);
  };
  auto up = sw(at, xe), gt = sw(at + 3, xe);
  auto y = sw(at + 6, mx::multiply(silu(gt), up));
  if (sort) y = mx::unflatten(mx::take(y, inv, 0), 0, {1, S, K});
  y = mx::squeeze(y, -2);  // [1,S,K,D]
  auto routed = mx::astype(mx::sum(mx::multiply(y, mx::expand_dims(w, -1)), -2), x.dtype());
  return mx::add(routed, shared_fn(c, x, in, at + 9));
}

// MoE on [x, router, switch up/gate/down (w,s,b each), shared gate/up/down (w,s,b each),
// shared gate (w,s,b)].
static mx::array moe_fn(const Config& c, const std::vector<mx::array>& in) {
  auto r = route_fn(c, in[0], in[1]);
  return experts_fn(c, in[0], r[0], r[1], in, 2);
}

// INKSPEED_ROUTELOG=path: each decode or verify MoE pass's routed experts, one line a pass:
// "layer rows id id ..." (the MTP head is layer 40), as Inkling's; for bench/routesim.py.
static std::vector<std::pair<int, mx::array>>* route_log() {
  static auto* v = std::getenv("INKSPEED_ROUTELOG") ? new std::vector<std::pair<int, mx::array>>() : nullptr;
  return v;
}

// Append the logged passes to the file (at the end of each run; truncated at the first).
static void route_log_flush() {
  auto* v = route_log();
  if (!v || v->empty()) return;
  static bool first = true;
  FILE* f = fopen(std::getenv("INKSPEED_ROUTELOG"), first ? "w" : "a");
  first = false;
  for (auto& [layer, ex] : *v) {
    auto e = mx::contiguous(mx::astype(ex, mx::uint32));
    mx::eval(e);
    fprintf(f, "%d %d", layer, int(e.size()) / 8);
    for (size_t i = 0; i < e.size(); ++i) fprintf(f, " %u", e.data<uint32_t>()[i]);
    fprintf(f, "\n");
  }
  fclose(f);
  fprintf(stderr, "[routelog] %zu passes written\n", v->size());
  v->clear();
}

// Low-memory mode, a piece that routes to more experts than a layer keeps: run the routed
// experts in batches of at most `slots`, the resident ones first. Each batch is loaded, runs
// only the (row, choice) pairs routed to it, and adds them into the output; the GPU finishes a
// batch before the next one's loads overwrite slots.
mx::array Model::moe_batched(int l, const mx::array& x, const std::vector<uint32_t>& ids,
                             std::vector<int> distinct, const mx::array& weights) const {
  const Config& c = cfg_;
  int S = x.shape(1), D = x.shape(2), K = c.top_k, slots = experts_->slots();
  std::stable_partition(distinct.begin(), distinct.end(), [&](int e) { return experts_->resident(l, e); });
  auto x2 = mx::reshape(x, {S, 1, D});
  auto w = mx::reshape(weights, {S * K});
  auto out = mx::zeros({S, 1, D}, mx::float32);
  for (size_t a = 0; a < distinct.size(); a += slots) {
    std::vector<uint32_t> batch(distinct.begin() + a, distinct.begin() + std::min(distinct.size(), a + slots));
    auto table = experts_->ensure(l, batch);
    mx::eval(table);
    const int32_t* slot_of = table.data<int32_t>();
    std::vector<bool> in_batch(c.experts);
    for (uint32_t e : batch) in_batch[e] = true;
    // this batch's pairs, ordered by slot (gather_qmm's sorted form)
    std::vector<std::pair<int32_t, int32_t>> pairs;  // (slot, pair index)
    for (int i = 0; i < S * K; ++i)
      if (in_batch[ids[i]]) pairs.push_back({slot_of[ids[i]], i});
    std::sort(pairs.begin(), pairs.end());
    int P = pairs.size();
    std::vector<uint32_t> ri(P);
    std::vector<int32_t> pair(P), row(P);
    for (int i = 0; i < P; ++i) {
      ri[i] = pairs[i].first;
      pair[i] = pairs[i].second;
      row[i] = pairs[i].second / K;
    }
    auto rows = mx::array(row.data(), {P}, mx::int32);
    auto ria = mx::array(ri.data(), {P}, mx::uint32);
    auto xb = mx::take(x2, rows, 0);  // [P,1,D]
    auto sw = [&](int t, const mx::array& v) {
      return gather_qmm_compat(v, experts_->buffer(l, t), experts_->buffer(l, t + 1),
                               experts_->buffer(l, t + 2), std::nullopt, ria, c.group_size, c.bits,
                               "affine", true);
    };
    auto up = sw(0, xb), gt = sw(3, xb);
    auto y = sw(6, mx::multiply(silu(gt), up));  // [P,1,D]
    auto wp = mx::reshape(mx::take(w, mx::array(pair.data(), {P}, mx::int32), 0), {P, 1, 1});
    out = mx::scatter_add(out, rows, mx::expand_dims(mx::multiply(y, wp), 1), 0);
    mx::eval(out);
  }
  return mx::astype(mx::reshape(out, {1, S, D}), x.dtype());
}

// p: the layer's "...mlp." prefix.
mx::array Model::moe(const std::string& p, const mx::array& x) const {
  if (route_log() && x.shape(1) <= 8) {
    int layer = p.rfind("mtp.", 0) == 0 ? cfg_.layers : std::stoi(p.substr(std::string("model.layers.").size()));
    auto logits = mx::matmul(mx::astype(x, mx::float32), mx::transpose(get(p + "gate.weight")));
    auto idx = mx::slice(mx::argpartition(mx::negative(logits), cfg_.top_k - 1, -1), {0, 0, 0},
                         {1, x.shape(1), cfg_.top_k});
    mx::async_eval(idx);  // (not part of the step's output: otherwise it would keep the graph)
    route_log()->push_back({layer, idx});
  }
  const Config& c = cfg_;
  if (experts_ && p.rfind("model.layers.", 0) == 0) {
    // Low-memory mode: route, let the CPU see the routed experts and load the missing ones into
    // slots, then run the experts on slot numbers.
    int l = std::stoi(p.substr(std::string("model.layers.").size()));
    auto r = run_fn("router", [&c](const std::vector<mx::array>& in) {
      return route_fn(c, in[0], in[1]);
    }, {x, get(p + "gate.weight")});
    auto routed = mx::contiguous(r[0]);  // (a slice of the partition: strided for several rows)
    mx::eval(routed);
    std::vector<uint32_t> ids(routed.data<uint32_t>(), routed.data<uint32_t>() + routed.size());
    std::vector<mx::array> shared_w;
    for (auto* n : {"shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj",
                    "shared_expert_gate"})
      for (auto* part : {".weight", ".scales", ".biases"}) shared_w.push_back(get(p + n + part));
    std::vector<bool> seen(cfg_.experts);
    std::vector<int> distinct;
    for (uint32_t e : ids)
      if (!seen[e]) seen[e] = true, distinct.push_back(e);
    if (static_cast<int>(distinct.size()) > experts_->slots())
      return mx::add(moe_batched(l, x, ids, distinct, r[1]), shared_fn(c, x, shared_w, 0));
    auto slot = mx::astype(mx::take(experts_->ensure(l, ids), r[0]), mx::uint32);
    std::vector<mx::array> in{x, slot, r[1]};
    for (int t = 0; t < 9; ++t) in.push_back(experts_->buffer(l, t));
    in.insert(in.end(), shared_w.begin(), shared_w.end());
    return run_fn("moe_slots", [&c](const std::vector<mx::array>& in) {
      return std::vector<mx::array>{experts_fn(c, in[0], in[1], in[2], in, 3)};
    }, in)[0];
  }
  std::vector<mx::array> in{x, get(p + "gate.weight")};
  for (auto* n : {"switch_mlp.up_proj", "switch_mlp.gate_proj", "switch_mlp.down_proj",
                  "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj",
                  "shared_expert_gate"})
    for (auto* part : {".weight", ".scales", ".biases"}) in.push_back(get(p + n + part));
  return run_fn("moe", [&c](const std::vector<mx::array>& in) {
    return std::vector<mx::array>{moe_fn(c, in)};
  }, in)[0];
}

mx::array Model::ple(int l, const mx::array& h, const mx::array& ids, LayerState& st,
                     bool tape) const {
  std::string p = "model.layers." + std::to_string(l) + ".ple.";
  int S = ids.size(), d = cfg_.hidden, hc = cfg_.hc, hcd = d * hc;
  if (!st.ple_prev) st.ple_prev = mx::full({cfg_.ngram - 1}, cfg_.eos, mx::int32);
  auto [rows, prev] = ngram_embed(*ngram_, cfg_, ids, *st.ple_prev);
  if (tape) st.ple_ids = mx::concatenate({*st.ple_prev, mx::astype(ids, mx::int32)});
  st.ple_prev = prev;
  auto emb = mx::reshape(rows, {1, S, -1});
  auto key = group_norm(qlinear(p + "key_proj")(emb), get(p + "norm_key.weight"), d, cfg_.eps);
  key = mx::reshape(key, {1, S, hc, d});
  auto value = qlinear(p + "value_proj")(emb);
  auto query = mx::reshape(group_norm(h, get(p + "norm_query.weight"), d, cfg_.eps), {1, S, hc, d});
  auto gate = mx::divide(mx::sum(mx::multiply(key, query), -1, true), sc(key, std::sqrt(double(d))));
  gate = mx::multiply(mx::sqrt(mx::maximum(mx::abs(gate), sc(gate, 1e-6))), mx::sign(gate));
  auto gated = mx::reshape(mx::multiply(mx::sigmoid(gate), mx::expand_dims(value, -2)), {1, S, hcd});
  // dilated short convolution over the normed gated values
  int dil = cfg_.ngram, n = (cfg_.ple_conv_k - 1) * dil;
  auto xin = group_norm(gated, get(p + "norm_conv.weight"), d, cfg_.eps);
  auto state = st.ple_conv ? *st.ple_conv : mx::zeros({1, n, hcd}, xin.dtype());
  auto full = mx::concatenate({state, xin}, 1);
  if (tape) st.ple_full = full;
  int L = full.shape(1);
  st.ple_conv = mx::contiguous(mx::slice(full, {0, L - n, 0}, {1, L, hcd}));
  auto conv = silu(mx::conv1d(full, get(p + "conv1d.weight"), 1, 0, dil, hcd));
  return mx::add(gated, conv);
}

mx::array Model::forward(const std::vector<int>& ids, std::vector<LayerState>& st) const {
  return forward(mx::array(ids.data(), {static_cast<int>(ids.size())}, mx::int32), st);
}

mx::array Model::forward(const mx::array& ids, std::vector<LayerState>& st) const {
  return run(ids, st, false, false).logits;
}

mx::array Model::embed(const mx::array& ids) const {
  auto tok = mx::reshape(ids, {1, static_cast<int>(ids.size())});
  return mx::dequantize(mx::take(get("model.embed_tokens.weight"), tok, 0),
                        mx::take(get("model.embed_tokens.scales"), tok, 0),
                        mx::take(get("model.embed_tokens.biases"), tok, 0), cfg_.group_size,
                        cfg_.bits);
}

void Model::set_taps(const std::vector<int>& layers) {
  // A draft's layer i is the output of layer i: the 4 streams, read as layer i + 1 mixes them
  // for its attention block (as nanoattention reads them; reading one layer earlier or later
  // keeps fewer of the draft's proposals).
  tap_at_.assign(cfg_.layers, -1);
  for (size_t i = 0; i < layers.size(); ++i) {
    int l = layers[i] + 1;
    if (l < 1 || l >= cfg_.layers) throw std::runtime_error("qwen4: draft layer out of range");
    tap_at_[l] = i;
  }
  ntaps_ = layers.size();
}

mx::array Model::lm_head(const mx::array& x) const { return qlinear("lm_head")(x); }

std::vector<mx::array> Model::lm_head_weights() const {
  return {get("lm_head.weight"), get("lm_head.scales"), get("lm_head.biases")};
}

Model::Out Model::run(const mx::array& ids, std::vector<LayerState>& st, bool tape,
                      bool last_only) const {
  int S = ids.size();
  auto h = mx::tile(embed(ids), {1, 1, cfg_.hc});
  // Each block's output is added back into the streams by the next mix (inject_mix), so the
  // add and the mix run as one compiled function.
  std::optional<mx::array> pending_x, pending_inject;
  auto next_mix = [&](const std::string& p) {
    if (!pending_x) {
      auto m = mix(p, h);
      return std::make_pair(m[0], m[1]);
    }
    auto m = inject_mix(p, h, *pending_x, *pending_inject, false);
    h = m[0];
    return std::make_pair(m[1], m[2]);
  };
  std::vector<std::optional<mx::array>> taps(ntaps_);
  for (int l = 0; l < cfg_.layers; ++l) {
    std::string p = "model.layers." + std::to_string(l) + ".";
    if (l == cfg_.ple_layers[0]) {
      if (pending_x) h = inject_into(h, *pending_x, *pending_inject), pending_x.reset();
      h = mx::add(h, ple(l, h, ids, st[l], tape));
    }
    auto [x, inject] = next_mix(p + "attn_hyper_connection");
    if (!tap_at_.empty() && tap_at_[l] >= 0) taps[tap_at_[l]] = x;
    pending_x = cfg_.attention[l] ? attention(p + "self_attn.", x, st[l]) : deltanet(l, x, st[l], tape);
    pending_inject = inject;
    auto [x2, inject2] = next_mix(p + "mlp_hyper_connection");
    pending_x = moe(p + "mlp.", x2);
    pending_inject = inject2;
    // Prompts: one command buffer per layer. MLX cuts buffers by op count, and a few fused ops
    // over thousands of rows can outlast the GPU watchdog ("GPU Timeout Error").
    if (S > 8) mx::async_eval({h, *pending_x, *pending_inject});
  }
  auto m = inject_mix("model.hyper_connection_mixer", h, *pending_x, *pending_inject, true);
  auto out = m[1];
  if (last_only && S > 1) out = mx::slice(out, {0, S - 1, 0}, {1, S, out.shape(2)});
  Out r{qlinear("lm_head")(out), m[0], std::nullopt};
  if (ntaps_) {
    std::vector<mx::array> t;
    for (auto& x : taps) t.push_back(*x);
    r.taps = mx::concatenate(t, -1);
  }
  return r;
}

void Model::truncate_attention(LayerState& st, int drop, int ratio) {
  if (drop <= 0) return;
  int n = st.offset - drop;
  auto cut = [](std::optional<mx::array>& a, int axis, int len) {
    if (!a) return;
    if (len <= 0) return a.reset();
    auto stop = a->shape();
    if (stop[axis] <= len) return;
    stop[axis] = len;
    a = mx::slice(*a, mx::Shape(a->ndim(), 0), stop);
  };
  cut(st.k, 2, n);
  cut(st.v, 2, n);
  cut(st.idx_raw, 1, n);
  cut(st.idx_keys, 1, n / ratio);
  st.offset = n;
}

void Model::commit(std::vector<LayerState>& st, int kept, int rows) const {
  if (kept == rows) return;
  int drop = rows - kept;
  for (int l = 0; l < cfg_.layers; ++l) {
    auto& s = st[l];
    if (cfg_.attention[l]) {
      truncate_attention(s, drop, cfg_.idx_ratio);
    } else {
      int C = s.conv_full->shape(2);
      s.conv = mx::slice(*s.conv_full, {0, kept, 0}, {1, kept + cfg_.conv_k - 1, C});
      s.rec = mx::take(*s.rec_tape, kept - 1, 0);
    }
    if (s.ple_full) {
      int n = (cfg_.ple_conv_k - 1) * cfg_.ngram, D = s.ple_full->shape(2);
      s.ple_conv = mx::slice(*s.ple_full, {0, kept, 0}, {1, kept + n, D});
      s.ple_prev = mx::slice(*s.ple_ids, {kept}, {kept + cfg_.ngram - 1});
    }
  }
}

// vLLM's Qwen4 MTP (qwen4_exp/nvidia/mtp.py): the embedding of the token at t+1, normed and
// projected, is added to every stream of the main model's streams at t (normed as one
// 8192-wide row, each stream projected by fc_hidden); then one QSA layer and MoE, and the final
// mixer feeds the shared lm_head. Returns the logits and the MTP's own streams.
Model::Out Model::mtp(const mx::array& hidden, const mx::array& ids, LayerState& st) const {
  int S = ids.size(), d = cfg_.hidden, hc = cfg_.hc;
  auto e = mx::fast::rms_norm(embed(ids), get("mtp.pre_fc_norm_embedding.weight"), cfg_.eps);
  auto hn = mx::fast::rms_norm(hidden, get("mtp.pre_fc_norm_hidden.weight"), cfg_.eps);
  auto x = qlinear("mtp.fc_embedding")(e);
  auto h = mx::reshape(qlinear("mtp.fc_hidden")(mx::reshape(hn, {1, S, hc, d})), {1, S, hc * d});
  // no injection weights here: the embedding goes into every stream with weight 1
  auto m = inject_mix("mtp.layers.0.attn_hyper_connection", h, x, mx::ones({1, S, hc}, h.dtype()), false);
  auto a = attention("mtp.layers.0.self_attn.", m[1], st);
  auto m2 = inject_mix("mtp.layers.0.mlp_hyper_connection", m[0], a, m[2], false);
  auto y = moe("mtp.layers.0.mlp.", m2[1]);
  auto f = inject_mix("mtp.hyper_connection_mixer", m2[0], y, m2[2], true);
  return {qlinear("lm_head")(f[1]), f[0]};
}

void Model::mtp_commit(LayerState& st, int kept, int rows) const {
  truncate_attention(st, rows - kept, cfg_.idx_ratio);
}

// ---------------------------------------------------------------------------------------------

// Prompt piece size: mlx-lm's 2048 (INKSPEED_PREFILL=N). Low-memory mode: 1024. A piece that
// routes to more experts than a layer keeps runs them in batches (moe_batched), so each piece
// reads a layer's experts about once; smaller pieces peak lower but read more (a 4K prompt at 76
// slots: 512 rows 8.6 GB peak / 85 GB read, 1024 9.2 / 54, 2048 10.1 / 45).
size_t Runner::prefill_piece() const {
  if (const char* e = std::getenv("INKSPEED_PREFILL")) return std::max(1, std::atoi(e));
  return model_.expert_slots() ? 1024 : 2048;
}

// The DFlash 2 draft: $INKSPEED_DRAFT, or dflash2/ in the model directory
// (download_model.sh qwen4 fetches it). INKSPEED_DFLASH=0 turns it off.
static std::string draft_dir(const std::string& path, bool lowmem) {
  const char* off = std::getenv("INKSPEED_DFLASH");
  if (off && std::string(off) == "0") return "";
  if (const char* e = std::getenv("INKSPEED_DRAFT")) return e;
  // Low-memory mode: verifying 8 rows routes to ~4x the experts of the MTP's 2, each a read
  // from disk when it isn't resident; the MTP head does better there (INKSPEED_DFLASH=1 forces it).
  if (lowmem && !(off && std::string(off) == "1")) return "";
  std::string d = path + "/dflash2";
  return access((d + "/model.safetensors").c_str(), R_OK) == 0 ? d : "";
}

Runner::Runner(const std::string& path) : model_(path) {
  if (auto d = draft_dir(path, model_.expert_slots() > 0); !d.empty()) {
    draft_ = std::make_unique<Draft>(d);
    model_.set_taps(draft_->target_layers());
  }
  use_mtp_ = model_.has_mtp();
  // Warm up: compile the decode functions (and the Metal kernels) now, on a throwaway context,
  // so the first answer doesn't pay for it.
  st_ = model_.make_state();
  int eos = model_.config().eos;
  mx::eval(model_.forward(std::vector<int>{eos}, st_));
  if (use_mtp_) {  // a verify step and the MTP after it
    std::vector<int> two{eos, eos};
    auto ids = mx::array(two.data(), {2}, mx::int32);
    auto v = model_.run(ids, st_, true, false);
    auto m = model_.mtp(v.hidden, ids, mst_);
    model_.commit(st_, 1, 2);
    mx::eval({v.logits, m.logits, *st_[0].rec});
  }
  if (draft_) {  // a draft, a verify step of a whole block, and a rollback
    st_ = model_.make_state();
    std::vector<int> one{eos};
    auto out = model_.run(mx::array(one.data(), {1}, mx::int32), st_, false, false);
    draft_->add_context(*out.taps);
    auto y = mx::array(one.data(), {1}, mx::int32);
    auto p = draft_->propose(model_, y, 0);
    auto v = model_.run(mx::concatenate({y, p.tokens}), st_, true, false);
    model_.commit(st_, 1, draft_->block());
    mx::eval({v.logits, *v.taps, *st_[0].rec});
  }
  reset();
}

void Runner::reset() {
  st_ = model_.make_state();
  mst_ = LayerState{};
  pend_h_.reset();
  pend_tok_.clear();
  if (draft_) draft_->reset();
  pend_taps_.reset();
}

int Runner::decode(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
                   RunStats& stats) {
  if (draft_) return run_dflash(feed, temp, emit, stats);
  return use_mtp_ ? run_mtp(feed, temp, emit, stats) : run_plain(feed, temp, emit, stats);
}

int Runner::run(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
                RunStats& stats) {
  struct Flush {
    const Model& m;
    ~Flush() {
      route_log_flush();
      if (std::getenv("INKSPEED_TIMING")) {
        m.report();
        fprintf(stderr, "[qwen4] peak memory %.2f GB\n", mx::get_peak_memory() / 1e9);
      }
    }
  } flush{model_};
  // INKSPEED_CHECK=1 (greedy, fresh context): afterwards, read the whole text again in one pass
  // and check that each emitted token was the target's choice (or a near-tie).
  static bool check = std::getenv("INKSPEED_CHECK") != nullptr;
  if (!check) return decode(feed, temp, emit, stats);
  std::vector<int> all(feed);
  size_t n_prompt = feed.size();
  std::function<bool(int)> rec = [&](int id) { all.push_back(id); return emit(id); };
  int pending = decode(feed, temp, rec, stats);
  auto& m = model_;
  if (temp <= 0) {
    auto fresh = m.make_state();
    std::vector<int> in(all.begin(), all.end() - 1);
    auto l = mx::squeeze(m.forward(in, fresh), 0);  // row i predicts all[i+1]
    auto best = mx::argmax(l, -1);
    mx::eval(l, best);
    int bad = 0, n = 0;
    float worst = 0;
    for (size_t i = n_prompt; i < all.size(); ++i, ++n) {
      int row = i - 1, want = best.data<uint32_t>()[row];
      if (want == all[i]) continue;
      ++bad;
      auto r = mx::astype(mx::take(l, row, 0), mx::float32);
      float gap = (mx::take(r, want, 0) - mx::take(r, all[i], 0)).item<float>();
      if (gap > worst) worst = gap;
      if (gap > 0.6f)
        fprintf(stderr, "[check] token %zu: emitted %d, one-pass top %d, logit gap %.3f\n",
                i - n_prompt, all[i], want, gap);
    }
    fprintf(stderr, "[check] %d of %d emitted tokens differ from a one-pass read, largest gap %.3f\n",
            bad, n, worst);
    // INKSPEED_CHECK=2: also against reading it a token at a time (as plain decoding does); the
    // one-pass read rounds differently, by up to a few logits here and there.
    if (std::string(std::getenv("INKSPEED_CHECK")) == "2") {
      auto st1 = m.make_state();
      std::vector<int> pre(all.begin(), all.begin() + n_prompt);
      auto lg = m.forward(pre, st1);
      int bad1 = 0;
      float worst1 = 0;
      for (size_t i = n_prompt; i < all.size(); ++i) {
        auto r = mx::astype(mx::reshape(mx::slice(lg, {0, lg.shape(1) - 1, 0}, {1, lg.shape(1), lg.shape(2)}), {-1}), mx::float32);
        int want = mx::argmax(r).item<uint32_t>();
        if (want != all[i]) {
          ++bad1;
          float gap = (mx::take(r, want, 0) - mx::take(r, all[i], 0)).item<float>();
          worst1 = std::max(worst1, gap);
          if (gap > 0.6f)
            fprintf(stderr, "[check1] token %zu: emitted %d, replay top %d, logit gap %.3f\n",
                    i - n_prompt, all[i], want, gap);
        }
        std::vector<int> one{all[i]};
        lg = m.forward(one, st1);
      }
      fprintf(stderr, "[check1] %d of %d emitted tokens differ from a token-at-a-time replay, largest gap %.3f\n",
              bad1, n, worst1);
    }
  }
  return pending;
}

// Speculative decoding with the MTP head, one guess a round. Each round verifies [y, guess]:
// y is the last emitted token, the guess the MTP's prediction after it. The target's token at
// row 0 is emitted; when it equals the guess, the guess was right, and row 1's token follows.
// The next guess is queued on the GPU, with the acceptance still there, before the CPU reads
// this round's result: the MTP reads both rows, (streams at y, token 0) and (streams at the
// guess, token 1), and the right row's prediction is picked; a wrong guess's row is dropped
// afterwards. Sampled (temp > 0), a guess g is kept with probability p(g), and a rejected row
// resamples from p without g: the output follows the target's distribution exactly.
int Runner::run_mtp(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
                    RunStats& stats) {
  auto& m = model_;
  // The MTP reads main-model rows once the token after each is known.
  auto add_rows = [&](const mx::array& h, const std::vector<int>& toks) {
    // a pending last row pairs with the first token; with none, that pairing was already read
    if (pend_h_) pend_tok_.push_back(toks[0]);
    pend_tok_.insert(pend_tok_.end(), toks.begin() + 1, toks.end());
    pend_h_ = pend_h_ ? mx::concatenate({*pend_h_, h}, 1) : h;
  };
  // Run the MTP over the pending rows, the last paired with `next` (or all but the last row).
  auto read_rows = [&](std::optional<mx::array> next) -> std::optional<mx::array> {
    int r = pend_h_ ? pend_h_->shape(1) : 0;
    int n = next ? r : r - 1;
    if (n <= 0) return std::nullopt;
    auto toks = mx::array(pend_tok_.data(), {n - (next ? 1 : 0)}, mx::int32);
    if (next) toks = mx::concatenate({toks, mx::reshape(*next, {1})});
    auto rows = mx::slice(*pend_h_, {0, 0, 0}, {1, n, pend_h_->shape(2)});
    auto out = m.mtp(rows, toks, mst_);
    if (n == r) {
      pend_h_.reset();
      pend_tok_.clear();
    } else {
      pend_h_ = mx::slice(*pend_h_, {0, n, 0}, pend_h_->shape());
      pend_tok_.erase(pend_tok_.begin(), pend_tok_.begin() + n);
    }
    return mx::slice(out.logits, {0, n - 1, 0}, {1, n, out.logits.shape(2)});
  };
  auto keep_state = [&](std::vector<mx::array>& keep) {
    for (auto* s : {&mst_}) for (auto* o : {&s->k, &s->v, &s->idx_raw, &s->idx_keys}) if (*o) keep.push_back(**o);
    for (auto& s : st_)
      for (auto* o : {&s.conv, &s.rec, &s.k, &s.v, &s.idx_raw, &s.idx_keys, &s.ple_conv, &s.ple_prev})
        if (*o) keep.push_back(**o);
    if (pend_h_) keep.push_back(*pend_h_);
  };
  auto flat = [](const mx::array& logits) { return mx::reshape(logits, {-1}); };
  auto sample = [&](const mx::array& l) {  // l: [V]
    auto t = temp <= 0 ? mx::argmax(l, -1)
                       : mx::random::categorical(mx::multiply(mx::astype(l, mx::float32),
                                                              mx::array(1.0f / temp)), -1);
    return mx::reshape(mx::astype(t, mx::int32), {1});
  };

  auto t0 = clk::now();
  size_t piece_n = prefill_piece();
  std::optional<mx::array> y;
  for (size_t a = 0; a < feed.size(); a += piece_n) {
    std::vector<int> piece(feed.begin() + a, feed.begin() + std::min(feed.size(), a + piece_n));
    auto out = m.run(mx::array(piece.data(), {int(piece.size())}, mx::int32), st_, false, true);
    add_rows(out.hidden, piece);
    read_rows(std::nullopt);
    if (a + piece_n >= feed.size()) y = sample(flat(out.logits));
    std::vector<mx::array> keep{out.logits};
    keep_state(keep);
    mx::eval(keep);
  }
  int yid = y->item<int>();
  auto t1 = clk::now();
  stats.prefill_s = std::chrono::duration<double>(t1 - t0).count();
  if (emit(yid)) {
    stats.decode_s = 0;
    return 1;
  }
  auto guess = mx::astype(mx::argmax(flat(*read_rows(*y)), -1), mx::int32);
  guess = mx::reshape(guess, {1});
  static bool timing = std::getenv("INKSPEED_TIMING") != nullptr;
  int tokens = 0, accepted = 0, pending = 1;
  double t_build = 0, t_wait = 0;
  while (true) {
    auto a = clk::now();
    auto v = m.run(mx::concatenate({*y, guess}), st_, /*tape=*/true, false);
    auto L = mx::squeeze(v.logits, 0);  // [2,V]
    auto row0 = mx::take(L, 0, 0), row1 = mx::take(L, 1, 0);
    mx::array ok = mx::array(false), tok0 = mx::array(0), tok1 = sample(row1);
    if (temp <= 0) {
      tok0 = sample(row0);
      ok = mx::equal(tok0, guess);
    } else {
      auto p = mx::softmax(mx::multiply(mx::astype(row0, mx::float32), mx::array(1.0f / temp)), -1);
      auto pg = mx::take(p, guess, 0);
      ok = mx::less(mx::random::uniform({1}), pg);
      auto others = mx::multiply(p, mx::not_equal(mx::arange(p.shape(0), mx::int32), guess));
      auto redo = mx::reshape(mx::astype(mx::random::categorical(mx::log(others), -1), mx::int32), {1});
      tok0 = mx::where(ok, guess, redo);
    }
    auto toks = mx::concatenate({tok0, tok1});
    auto next_y = mx::where(ok, tok1, tok0);
    auto mo = m.mtp(v.hidden, toks, mst_);
    auto g = mx::astype(mx::argmax(mx::squeeze(mo.logits, 0), -1), mx::int32);  // [2]
    auto next_guess = mx::where(ok, mx::slice(g, {1}, {2}), mx::slice(g, {0}, {1}));
    auto b = clk::now();
    mx::async_eval({next_guess, next_y, ok, toks});
    mx::eval({ok, toks});
    auto c = clk::now();
    bool acc = ok.item<bool>();
    int k0 = toks.data<int>()[0], k1 = toks.data<int>()[1];
    if (stats.rounds >= 3) t_build += std::chrono::duration<double>(b - a).count(),
                           t_wait += std::chrono::duration<double>(c - b).count();
    ++stats.rounds;
    accepted += acc;
    int kept = acc ? 2 : 1;
    bool stop = emit(k0);
    ++tokens;
    if (acc && stop) {
      pending = 0;  // stopped at the guess, which was fed: the MTP's row after it is dropped
    } else if (acc) {
      stop = emit(k1);
      ++tokens;
    }
    m.commit(st_, kept, 2);
    if (acc && pending == 0) {
      m.mtp_commit(mst_, 1, 2);
      pend_h_ = mx::slice(v.hidden, {0, 1, 0}, {1, 2, v.hidden.shape(2)});
    } else {
      m.mtp_commit(mst_, kept, 2);
    }
    if (stop) break;
    y = next_y;
    guess = next_guess;
  }
  if (timing && stats.rounds > 4) {
    int n = stats.rounds - 3;
    fprintf(stderr, "[qwen4 mtp] %d rounds, %d of %d guesses right (%.0f%%), %.2f tokens a round | "
            "per round: build %.2f ms, wait %.2f ms\n", stats.rounds, accepted, stats.rounds,
            100.0 * accepted / stats.rounds, double(tokens) / stats.rounds, 1e3 * t_build / n,
            1e3 * t_wait / n);
  }
  stats.decode_s = std::chrono::duration<double>(clk::now() - t1).count();
  return pending;
}

// Speculative decoding with the DFlash 2 draft, and the MTP head when there is one. Each round
// verifies [y, proposals] in one taped pass (y: the last emitted token, not yet fed):
// proposals are kept while they match the target's choice, then the target's own token at the
// first miss (or after the last proposal) is emitted too, and the rows after the kept ones are
// rolled back (commit). The proposals are either the draft's (up to block-1 from one draft
// pass) or the MTP head's one guess, whichever is making more tokens per millisecond: the draft
// wins on predictable text (code), the MTP head, cheaper per round, on prose. Both are kept
// up to date every round, whichever proposed: the kept rows' tapped hidden states become the
// draft's context, and the MTP head reads the kept rows (its guess for the next round comes
// out of that read, so its hit rate is measured every round).
//
// Sampled (temp > 0): each proposal d is kept with probability min(1, p(d)/q(d)) (q: the
// draft's selector probabilities; 1 for the MTP's greedy guess), and a rejected one is
// resampled from max(p - q, 0), so the output follows the target's distribution exactly.
int Runner::run_dflash(const std::vector<int>& feed, float temp,
                       const std::function<bool(int)>& emit, RunStats& stats) {
  auto& m = model_;
  auto& d = *draft_;
  const int B = d.block();
  const bool mtp = use_mtp_;
  auto keep_state = [&](std::vector<mx::array>& keep) {
    for (auto& s : st_)
      for (auto* o : {&s.conv, &s.rec, &s.k, &s.v, &s.idx_raw, &s.idx_keys, &s.ple_conv, &s.ple_prev})
        if (*o) keep.push_back(**o);
    for (auto* o : {&mst_.k, &mst_.v, &mst_.idx_raw, &mst_.idx_keys}) if (*o) keep.push_back(**o);
    if (pend_h_) keep.push_back(*pend_h_);
    if (pend_taps_) keep.push_back(*pend_taps_);
    d.state(keep);
  };
  auto scaled = [&](const mx::array& l) {
    return mx::multiply(mx::astype(l, mx::float32), mx::array(1.0f / temp));
  };
  // The MTP head reads main-model rows [1,n,...] paired with the token after each (`next`, n
  // ids; one fewer when the last row's next token isn't known yet: it waits in pend_h_).
  // Returns its guess after the last pair.
  auto mtp_read = [&](mx::array rows, std::vector<int> next) -> std::optional<mx::array> {
    if (pend_h_) {
      rows = mx::concatenate({*pend_h_, rows}, 1);
      pend_h_.reset();
    }
    int n = rows.shape(1);
    if (int(next.size()) < n) {
      pend_h_ = mx::slice(rows, {0, n - 1, 0}, {1, n, rows.shape(2)});
      rows = mx::slice(rows, {0, 0, 0}, {1, n - 1, rows.shape(2)});
      --n;
    }
    if (n == 0) return std::nullopt;
    auto out = m.mtp(rows, mx::array(next.data(), {n}, mx::int32), mst_);
    auto last = mx::reshape(mx::slice(out.logits, {0, n - 1, 0}, {1, n, out.logits.shape(2)}), {-1});
    return mx::reshape(mx::astype(mx::argmax(last, -1), mx::int32), {1});
  };

  // While the MTP proposes, the kept rows' taps wait in pend_taps_ until the draft is next used.
  auto add_taps = [&](const mx::array& t) {
    pend_taps_ = pend_taps_ ? mx::concatenate({*pend_taps_, t}, 1) : t;
  };
  auto flush_taps = [&]() {
    if (pend_taps_) d.add_context(*pend_taps_);
    pend_taps_.reset();
  };

  auto t0 = clk::now();
  size_t piece_n = prefill_piece();
  std::optional<mx::array> y;
  flush_taps();
  for (size_t a = 0; a < feed.size(); a += piece_n) {
    std::vector<int> piece(feed.begin() + a, feed.begin() + std::min(feed.size(), a + piece_n));
    auto out = m.run(mx::array(piece.data(), {int(piece.size())}, mx::int32), st_, false, true);
    // The draft attends only to the last window of positions: skip the rest of a long prompt.
    int S = piece.size(), from = std::clamp(int(feed.size()) - d.window() - int(a), 0, S);
    d.skip(from);
    if (from < S) d.add_context(mx::slice(*out.taps, {0, from, 0}, {1, S, out.taps->shape(2)}));
    if (mtp) {
      // (a pending row from before pairs with this piece's first token)
      std::vector<int> next(piece.begin() + (pend_h_ ? 0 : 1), piece.end());
      mtp_read(out.hidden, next);
    }
    if (a + piece_n >= feed.size()) {
      auto l = mx::reshape(out.logits, {-1});
      y = mx::reshape(mx::astype(temp <= 0 ? mx::argmax(l, -1) : mx::random::categorical(scaled(l), -1),
                                 mx::int32), {1});
    }
    std::vector<mx::array> keep{out.logits};
    keep_state(keep);
    mx::eval(keep);
  }
  int yid = y->item<int>();
  auto t1 = clk::now();
  stats.prefill_s = std::chrono::duration<double>(t1 - t0).count();
  if (emit(yid)) {
    stats.decode_s = 0;
    return 1;
  }
  std::optional<mx::array> guess;  // the MTP head's guess after y
  if (mtp && pend_h_) guess = mtp_read(mx::zeros({1, 0, pend_h_->shape(2)}, pend_h_->dtype()), {yid});

  // Choosing a round's proposals: the draft's first n (the n that maximizes the expected tokens
  // a round, 1 + sum over i <= n of the chance the first i are all kept, per millisecond), or
  // the MTP's guess. The chances are running averages per position (of being kept when the
  // ones before were); a round's cost is a running average of measured rounds, per kind and
  // rows. While the MTP proposes, every 8th round is the draft's, to keep its chances current.
  // INKSPEED_DFLASH_ROWS=N always verifies N rows of the draft's.
  if (keep_rate_.empty()) keep_rate_.assign(B - 1, 0.7);
  if (cost_.empty()) {
    cost_.assign(B + 1, 0.0);
    for (int r = 2; r <= B; ++r) cost_[r] = 20.6 + 1.9 * r;  // ms, on an M3 Ultra
    cost_[0] = 19.0;                                          // an MTP round
  }
  static int fixed_rows = std::getenv("INKSPEED_DFLASH_ROWS") ? std::atoi(std::getenv("INKSPEED_DFLASH_ROWS")) : 0;
  int mtp_streak = 0;
  auto choose = [&]() {  // proposals to verify; 0: the MTP's guess
    if (fixed_rows) return std::clamp(fixed_rows - 1, 1, B - 1);
    double best = 0, run = 1, sum = 1;
    int n_best = 1;
    for (int n = 1; n < B; ++n) {
      run *= keep_rate_[n - 1];
      sum += run;
      if (sum / cost_[n + 1] > best) best = sum / cost_[n + 1], n_best = n;
    }
    // (Measured: exploring every 16th round, or asking the draft to look 10-20% better before
    // it takes over, was slower on code and no faster on prose.)
    if (guess && mtp_streak < 7 && (1 + mtp_rate_) / cost_[0] > best) return 0;
    return n_best;
  };

  static bool timing = std::getenv("INKSPEED_TIMING") != nullptr;
  static bool dbg = std::getenv("INKSPEED_DFLASH_DEBUG") != nullptr;
  int tokens = 0, pending = 1, mtp_rounds = 0;
  std::vector<int> hist(B + 1, 0), rows_hist(B + 1, 0);
  double t_build = 0, t_wait = 0;
  while (true) {
    auto a = clk::now();
    int n = choose();
    bool by_mtp = n == 0;
    mtp_streak = by_mtp ? mtp_streak + 1 : 0;
    Draft::Proposal p{mx::array(0), std::nullopt, std::nullopt};
    if (by_mtp) {
      n = 1;
      ++mtp_rounds;
      p.tokens = *guess;
      if (temp > 0) p.cands = mx::reshape(*guess, {1, 1}), p.q = mx::ones({1, 1}, mx::float32);
    } else {
      ++rows_hist[n + 1];
      flush_taps();
      p = d.propose(m, *y, temp);
      if (n < B - 1) {
        p.tokens = mx::slice(p.tokens, {0}, {n});
        if (p.cands) p.cands = mx::slice(*p.cands, {0, 0}, {n, p.cands->shape(1)});
        if (p.q) p.q = mx::slice(*p.q, {0, 0}, {n, p.q->shape(1)});
      }
    }
    const int R = n + 1;  // rows verified
    auto v = m.run(mx::concatenate({*y, p.tokens}), st_, /*tape=*/true, false);
    auto L = mx::squeeze(v.logits, 0);  // [R, V]
    mx::array ok = mx::array(0), fix = mx::array(0);  // [n] bool, [R] int32
    if (temp <= 0) {
      fix = mx::astype(mx::argmax(L, -1), mx::int32);
      ok = mx::equal(p.tokens, mx::slice(fix, {0}, {n}));
    } else {
      auto P = mx::softmax(scaled(L), -1);  // [R, V]
      auto Pd = mx::slice(P, {0, 0}, {n, P.shape(1)});
      auto pd = mx::squeeze(mx::take_along_axis(Pd, mx::reshape(p.tokens, {n, 1}), -1), -1);
      auto hit = mx::equal(*p.cands, mx::reshape(p.tokens, {n, 1}));
      auto qd = mx::sum(mx::multiply(*p.q, mx::astype(hit, mx::float32)), -1);
      ok = mx::less(mx::multiply(mx::random::uniform({n}), qd), pd);
      // Each row's token if its proposal is rejected: from max(p - q, 0) (p where that's empty),
      // and the last row's from p.
      auto Q = mx::put_along_axis(mx::zeros_like(Pd), *p.cands, *p.q, -1);
      auto res = mx::maximum(mx::subtract(Pd, Q), mx::array(0.0f));
      auto tot = mx::sum(res, -1, true);
      res = mx::where(mx::greater(tot, mx::array(0.0f)), res, Pd);
      auto redo = mx::random::categorical(mx::log(res), -1);
      auto last = mx::random::categorical(mx::log(mx::slice(P, {n, 0}, {R, P.shape(1)})), -1);
      fix = mx::astype(mx::concatenate({redo, last}), mx::int32);
    }
    // An MTP round reads both rows with the MTP head now, before the CPU waits: (y, the token
    // after it) and (the guess, the token after that). The next guess comes from the row that
    // turns out right; the other row is dropped afterwards (as run_mtp does).
    std::optional<mx::array> next_guess;
    if (by_mtp) {
      auto tok0 = mx::where(mx::slice(ok, {0}, {1}), p.tokens, mx::slice(fix, {0}, {1}));
      auto toks = mx::concatenate({tok0, mx::slice(fix, {1}, {2})});
      auto mo = m.mtp(v.hidden, toks, mst_);
      auto g = mx::astype(mx::argmax(mx::squeeze(mo.logits, 0), -1), mx::int32);  // [2]
      next_guess = mx::where(mx::slice(ok, {0}, {1}), mx::slice(g, {1}, {2}), mx::slice(g, {0}, {1}));
      mx::async_eval(*next_guess);
    }
    auto b = clk::now();
    std::vector<mx::array> outs{p.tokens, ok, fix};
    if (guess) outs.push_back(*guess);
    mx::eval(outs);
    auto c = clk::now();
    const int* dt = p.tokens.data<int>();
    const bool* okp = ok.data<bool>();
    const int* fx = fix.data<int>();
    int acc = 0;
    while (acc < n && okp[acc]) ++acc;
    // The first token after y: the MTP's guess was right if it's that one.
    int first = acc > 0 ? dt[0] : fx[0];
    if (guess) mtp_rate_ = 0.9 * mtp_rate_ + 0.1 * (guess->item<int>() == first ? 1.0 : 0.0);
    if (!by_mtp)
      for (int j = 0; j < n && j <= acc; ++j)  // positions reached: kept or not
        keep_rate_[j] = 0.9 * keep_rate_[j] + 0.1 * (j < acc ? 1.0 : 0.0);
    if (stats.rounds >= 3) t_build += std::chrono::duration<double>(b - a).count(),
                           t_wait += std::chrono::duration<double>(c - b).count();
    ++stats.rounds;
    ++hist[acc];
    if (dbg) {
      fprintf(stderr, "[dflash round %d] %s, first token %d, ctx %d, kept %d:", stats.rounds - 1,
              by_mtp ? "mtp" : "draft", tokens + 1, d.context(), acc);
      for (int j = 0; j < n; ++j) fprintf(stderr, " %d%s", dt[j], j < acc ? "" : (j == acc ? "x" : "-"));
      fprintf(stderr, " | target:");
      for (int j = 0; j < R; ++j) fprintf(stderr, " %d", fx[j]);
      fprintf(stderr, "\n");
    }
    // Emit the kept proposals and the target's token after them.
    std::vector<int> fed{yid};  // the rows' tokens
    for (int j = 0; j < n; ++j) fed.push_back(dt[j]);
    int kept = acc + 1, next = fx[acc];
    bool stop = false;
    for (int j = 0; j < acc && !stop; ++j) {
      stop = emit(dt[j]);
      ++tokens;
      if (stop) kept = j + 2, pending = 0;  // stopped at a fed proposal
    }
    if (!stop) {
      stop = emit(next);
      ++tokens;
    }
    m.commit(st_, kept, R);
    auto taps = mx::slice(*v.taps, {0, 0, 0}, {1, kept, v.taps->shape(2)});
    if (by_mtp) {
      add_taps(taps);
      if (acc && pending == 0) {  // stopped at the guess: its row waits for the next token
        m.mtp_commit(mst_, 1, 2);
        pend_h_ = mx::slice(v.hidden, {0, 1, 0}, {1, 2, v.hidden.shape(2)});
      } else {
        m.mtp_commit(mst_, kept, 2);
      }
      guess = next_guess;
    } else if (mtp) {  // the kept rows, each with the token after it (the last's is `next` unless stopped)
      d.add_context(taps);
      std::vector<int> after(fed.begin() + 1, fed.begin() + kept);
      if (pending) after.push_back(next);
      guess = mtp_read(mx::slice(v.hidden, {0, 0, 0}, {1, kept, v.hidden.shape(2)}), after);
    } else {
      d.add_context(taps);
    }
    if (stop) {
      std::vector<mx::array> keep;
      keep_state(keep);
      mx::eval(keep);
      break;
    }
    y = mx::array(&next, {1}, mx::int32);
    yid = next;
    double ms = 1e3 * std::chrono::duration<double>(clk::now() - a).count();
    if (stats.rounds > 3) {
      double& c = cost_[by_mtp ? 0 : R];
      c = 0.8 * c + 0.2 * ms;
    }
  }
  if (timing && stats.rounds > 4) {
    int n = stats.rounds - 3;
    fprintf(stderr, "[qwen4 dflash] %d rounds (%d by the MTP head), %.2f tokens a round | proposals kept:",
            stats.rounds, mtp_rounds, double(tokens) / stats.rounds);
    for (int i = 0; i < B; ++i) fprintf(stderr, " %d", hist[i]);
    fprintf(stderr, " | draft rows verified:");
    for (int i = 2; i <= B; ++i) fprintf(stderr, " %d", rows_hist[i]);
    fprintf(stderr, " | per round: build %.2f ms, wait %.2f ms | MTP right %.0f%% | round ms: MTP %.1f,",
            1e3 * t_build / n, 1e3 * t_wait / n, 100 * mtp_rate_, cost_[0]);
    for (int r = 2; r <= B; ++r) fprintf(stderr, " %d rows %.1f", r, cost_[r]);
    fprintf(stderr, "\n");
  }
  stats.decode_s = std::chrono::duration<double>(clk::now() - t1).count();
  return pending;
}

int Runner::run_plain(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
                      RunStats& stats) {
  auto sample = [&](const mx::array& logits) {
    auto last = mx::reshape(mx::slice(logits, {0, logits.shape(1) - 1, 0},
                                      {1, logits.shape(1), logits.shape(2)}), {-1});
    auto t = temp <= 0 ? mx::argmax(last, -1)
                       : mx::random::categorical(mx::multiply(mx::astype(last, mx::float32),
                                                              mx::array(1.0f / temp)), -1);
    return mx::astype(t, mx::int32);
  };
  auto t0 = clk::now();
  // Prompts in pieces (mlx-lm's prefill step is 2048 tokens; INKSPEED_PREFILL=N).
  size_t piece_n = prefill_piece();
  std::optional<mx::array> y;
  for (size_t a = 0; a < feed.size(); a += piece_n) {
    std::vector<int> piece(feed.begin() + a, feed.begin() + std::min(feed.size(), a + piece_n));
    auto logits = model_.run(mx::array(piece.data(), {int(piece.size())}, mx::int32), st_, false, true).logits;
    if (a + piece_n >= feed.size()) y = sample(logits);
    std::vector<mx::array> keep{logits};
    for (auto& s : st_) {
      for (auto* o : {&s.conv, &s.rec, &s.k, &s.v, &s.idx_raw, &s.idx_keys, &s.ple_conv, &s.ple_prev})
        if (*o) keep.push_back(**o);
    }
    mx::eval(keep);
  }
  mx::eval(*y);
  auto t1 = clk::now();
  stats.prefill_s = std::chrono::duration<double>(t1 - t0).count();
  // Decode, one token per forward. (Not pipelined yet: the n-gram hash needs each token on the
  // CPU before the next forward can be built.) Each token is fed before it is emitted, so the
  // context always holds every emitted token.
  static bool timing = std::getenv("INKSPEED_TIMING") != nullptr;
  double t_wait = 0, t_build = 0, t_submit = 0;
  // Decode, pipelined: step t+1 is queued (fed with token t, still on the GPU) before the CPU
  // reads token t, so the GPU never waits for the CPU to build a step. Every emitted token has
  // been fed by then, so the context always holds them all.
  while (true) {
    auto a = clk::now();
    auto next = sample(model_.forward(mx::reshape(*y, {1}), st_));
    if (gputime::on()) next = gputime::mark(next, "step");
    static bool nodes = std::getenv("INKSPEED_NODES") != nullptr;
    if (nodes && stats.rounds == 10) {  // the step graph's nodes by primitive (until evaluated ones)
      std::map<std::string, int> count;
      std::set<std::uintptr_t> seen;
      std::vector<mx::array> todo{next};
      int total = 0;
      while (!todo.empty()) {
        auto x = todo.back();
        todo.pop_back();
        if (!x.has_primitive() || !seen.insert(x.id()).second) continue;
        ++total;
        count[x.primitive().name()]++;
        for (auto& i : x.inputs()) todo.push_back(i);
      }
      std::vector<std::pair<int, std::string>> top;
      for (auto& [k, v] : count) top.push_back({v, k});
      std::sort(top.rbegin(), top.rend());
      fprintf(stderr, "[qwen4 nodes] %d in a decode step:", total);
      for (size_t i = 0; i < std::min<size_t>(top.size(), 18); ++i)
        fprintf(stderr, " %s %d,", top[i].second.c_str(), top[i].first);
      fprintf(stderr, "\n");
    }
    auto b = clk::now();
    mx::async_eval(next);
    auto c = clk::now();
    int id = y->item<int>();
    auto d = clk::now();
    if (gputime::on()) {
      if (stats.rounds == 5) gputime::reset();
      gputime::step_done();
    }
    if (stats.rounds >= 5) {
      t_build += std::chrono::duration<double>(b - a).count();
      t_submit += std::chrono::duration<double>(c - b).count();
      t_wait += std::chrono::duration<double>(d - c).count();
    }
    ++stats.rounds;
    if (emit(id)) break;
    y = next;
  }
  if (gputime::on()) gputime::report();
  if (timing && stats.rounds > 6) {
    int n = stats.rounds - 5;
    fprintf(stderr, "[qwen4 timing] per token: wait for GPU %.2f ms | build graph %.2f ms | submit %.2f ms\n",
            1e3 * t_wait / n, 1e3 * t_build / n, 1e3 * t_submit / n);
  }
  stats.decode_s = std::chrono::duration<double>(clk::now() - t1).count();
  return 0;
}

// ---------------------------------------------------------------------------------------------

// `inkspeed qrows`: the time of one taped verify pass of S rows (new text each time), after a
// short context.
int rows_bench(const std::string& path) {
  Model m(path);
  auto st = m.make_state();
  std::vector<int> ctx(200);
  for (int i = 0; i < 200; ++i) ctx[i] = 1000 + 7 * i;
  mx::eval(m.forward(ctx, st));
  for (int S : {1, 2, 4, 8, 16}) {
    std::vector<int> ids(S);
    for (int i = 0; i < S; ++i) ids[i] = 3000 + 11 * i;
    double total = 0;
    for (int it = 0; it < 25; ++it) {
      for (int i = 0; i < S; ++i) ids[i] = 3000 + 11 * i + 977 * it + 131 * S;  // new n-grams
      auto a = clk::now();
      auto v = m.run(mx::array(ids.data(), {S}, mx::int32), st, true, false);
      m.commit(st, 1, S);
      std::vector<mx::array> keep{v.logits};
      for (auto& s : st) for (auto* o : {&s.conv, &s.rec, &s.k, &s.v}) if (*o) keep.push_back(**o);
      mx::eval(keep);
      if (it >= 5) total += std::chrono::duration<double>(clk::now() - a).count();
    }
    fprintf(stderr, "[qrows] %2d rows: %.2f ms\n", S, 1e3 * total / 20);
  }
  return 0;
}

// `inkspeed qcommit`: rollback exactness. Verify S rows and keep the first k (commit), then one
// more token; and the same with different rows after the first k. The dropped rows mustn't
// matter: the logits must be identical (max |d| 0).
int commit_check(const std::string& path) {
  Model m(path);
  auto base = m.make_state();
  std::vector<int> ctx(300);
  for (int i = 0; i < 300; ++i) ctx[i] = 1000 + 7 * i;
  mx::eval(m.forward(ctx, base));
  std::vector<int> rows{3000, 3011, 3022, 3033, 3044, 3055, 3066, 3077, 3088, 3099, 3110, 3121, 3132, 3143, 3154, 3165};
  for (int S : {2, 8}) {
    for (int k = 1; k <= S; ++k) {
      auto a = base, b = base;
      m.run(mx::array(rows.data(), {S}, mx::int32), a, true, false);
      m.commit(a, k, S);
      std::vector<int> next{rows[k]};
      auto la = m.forward(next, a);
      // the same kept rows, then different rows to drop
      std::vector<int> kr(rows.begin(), rows.begin() + S);
      for (int i = k; i < S; ++i) kr[i] = 5000 + 37 * i;
      auto lb0 = m.run(mx::array(kr.data(), {S}, mx::int32), b, true, false).logits;
      m.commit(b, k, S);
      auto lb = m.forward(next, b);
      auto d = mx::max(mx::abs(mx::subtract(mx::astype(la, mx::float32), mx::astype(lb, mx::float32))));
      bool same = mx::argmax(mx::reshape(la, {-1})).item<uint32_t>() == mx::argmax(mx::reshape(lb, {-1})).item<uint32_t>();
      mx::eval(lb0);
      fprintf(stderr, "[qcommit] verify %d keep %d: next-token logits max |d| %.4f, argmax %s\n", S, k,
              d.item<float>(), same ? "same" : "DIFFERENT");
    }
  }
  return 0;
}

int golden(const std::string& path, const std::string& file) {
  auto [g, meta] = mx::load_safetensors(file);
  auto ids_a = mx::astype(g.at("prompt_ids"), mx::int32);
  auto ref_prefill = mx::astype(g.at("prefill_logits_all"), mx::float32);
  auto ref_tokens = mx::astype(g.at("greedy_tokens"), mx::int32);
  auto ref_steps = mx::astype(g.at("step_logits"), mx::float32);
  mx::eval({ids_a, ref_prefill, ref_tokens, ref_steps});
  std::vector<int> ids(ids_a.data<int>(), ids_a.data<int>() + ids_a.size());
  auto t0 = clk::now();
  Model m(path);
  auto st = m.make_state();
  printf("loaded in %.1fs\n", std::chrono::duration<double>(clk::now() - t0).count());
  auto report = [](const char* what, const mx::array& got, const mx::array& ref) {
    auto lp = [](const mx::array& l) { return mx::subtract(l, mx::logsumexp(l, -1, true)); };
    auto pr = lp(ref), pg = lp(got);
    auto kl = mx::sum(mx::multiply(mx::exp(pr), mx::subtract(pr, pg)), -1);
    auto agree = mx::mean(mx::astype(mx::equal(mx::argmax(got, -1), mx::argmax(ref, -1)), mx::float32));
    printf("%-16s max|d|=%.4f argmax agree=%.1f%% KL mean=%.2e max=%.2e\n", what,
           mx::max(mx::abs(mx::subtract(got, ref))).item<float>(), 100 * agree.item<float>(),
           mx::mean(kl).item<float>(), mx::max(kl).item<float>());
    if (std::getenv("INKSPEED_GOLDEN_ROWS") && kl.size() > 1) {  // KL by 512-row stretches
      mx::eval(kl);
      for (int a = 0; a < int(kl.size()); a += 512) {
        int b = std::min<int>(kl.size(), a + 512);
        auto part = mx::slice(kl, {a}, {b});
        printf("  rows %5d-%5d: KL mean %.2e max %.2e\n", a, b - 1, mx::mean(part).item<float>(),
               mx::max(part).item<float>());
      }
    }
    return agree.item<float>();
  };
  t0 = clk::now();
  auto logits = mx::astype(mx::squeeze(m.forward(ids, st), 0), mx::float32);
  mx::eval(logits);
  printf("prefill %zu tokens in %.2fs\n", ids.size(), std::chrono::duration<double>(clk::now() - t0).count());
  report("prefill logits", logits, ref_prefill);
  // Teacher-forced decode over the reference's greedy tokens.
  int n = ref_tokens.size();
  std::vector<mx::array> steps;
  std::vector<int> toks(ref_tokens.data<int>(), ref_tokens.data<int>() + n);
  t0 = clk::now();
  for (int i = 0; i < n; ++i) {
    auto l = mx::astype(mx::reshape(m.forward({toks[i]}, st), {-1}), mx::float32);
    mx::eval(l);
    steps.push_back(l);
  }
  double dt = std::chrono::duration<double>(clk::now() - t0).count();
  printf("decode %d steps in %.2fs (%.1f tok/s, synchronous)\n", n, dt, n / dt);
  float agree = report("decode logits", mx::stack(steps), ref_steps);
  return agree > 0.95f ? 0 : 1;
}

}  // namespace inkling::qwen4
