#include "qwen4/model.h"

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>

#include "dispatch.h"
#include "files.h"
#include "weights.h"
#include "mlx/fast.h"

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
        }
        for (int i = 0; i < values_per_lane; ++i) o_state[i] = static_cast<StT>(state[i]);
)";

std::pair<mx::array, mx::array> gated_delta(const mx::array& q, const mx::array& k,
                                            const mx::array& v, const mx::array& g,
                                            const mx::array& beta, const mx::array& state) {
  int T = q.shape(1), Hk = q.shape(2), Hv = v.shape(2), Dv = v.shape(3);
  static Kernel kernel = mx::fast::metal_kernel("qwen4_gated_delta",
                                                {"q", "k", "v", "g", "beta", "state_in", "T"},
                                                {"y", "state_out"}, kGatedDeltaSource);
  auto out = kernel({q, k, v, g, beta, state, mx::array(T)},
                    {{1, T, Hv, Dv}, state.shape()}, {q.dtype(), state.dtype()},
                    {32, Dv / 8, Hv}, {32, 2, 1},
                    {{"InT", q.dtype()}, {"StT", state.dtype()}, {"Dk", 128}, {"Dv", Dv},
                     {"Hk", Hk}, {"Hv", Hv}});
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

  // The rows each new token reads, in head order; `prev` holds the ngram-1 ids before `ids`
  // (EOS at the start) and is updated.
  std::vector<int64_t> rows(const std::vector<int>& ids, std::vector<int>& prev) const {
    int n = c_.ngram, S = ids.size(), eos = c_.eos;
    if (prev.empty()) prev.assign(n - 1, eos);
    std::vector<int64_t> hist(prev.begin(), prev.end());
    hist.insert(hist.end(), ids.begin(), ids.end());
    prev.assign(hist.end() - (n - 1), hist.end());
    int heads = (n - 1) * c_.heads_per_ngram;
    std::vector<int64_t> out(size_t(S) * heads);
    for (int t = 0; t < S; ++t) {
      // tokens[s] = x[t - s]; an older token past an EOS reads as EOS
      std::vector<int64_t> tok(n);
      tok[0] = hist[n - 1 + t];
      tok[1] = hist[n - 2 + t];
      for (int s = 2; s < n; ++s) tok[s] = tok[s - 1] == eos ? eos : hist[n - 1 - s + t];
      uint64_t mixed = uint64_t(tok[0]) * mults_[0];
      for (int s = 1; s < n; ++s) {
        mixed ^= uint64_t(tok[s]) * mults_[s];
        int lo = (s - 1) * c_.heads_per_ngram;
        for (int h = lo; h < lo + c_.heads_per_ngram; ++h)
          out[size_t(t) * heads + h] = int64_t(mixed % uint64_t(sizes_[h]));
      }
    }
    return out;
  }

  // [S, heads * 128] in the scales' dtype.
  mx::array lookup(const std::vector<int64_t>& rows, int S) const {
    int heads = heads_.size();
    size_t wb = heads_[0].row[0], sb = heads_[0].row[1];
    std::vector<uint8_t> w(rows.size() * wb), s(rows.size() * sb), b(rows.size() * sb);
    for (size_t i = 0; i < rows.size(); ++i) {
      auto& hd = heads_[i % heads];
      uint8_t* dst[3] = {w.data() + i * wb, s.data() + i * sb, b.data() + i * sb};
      for (int k = 0; k < 3; ++k)
        if (pread(hd.fd[k], dst[k], hd.row[k], hd.off[k] + rows[i] * hd.row[k]) !=
            static_cast<ssize_t>(hd.row[k]))
          throw std::runtime_error("qwen4: n-gram table read failed");
    }
    int R = rows.size(), words = wb / 4, groups = sb / 2;
    auto W = mx::array(reinterpret_cast<const uint32_t*>(w.data()), {R, words}, mx::uint32);
    auto Sc = mx::view(mx::array(reinterpret_cast<const uint16_t*>(s.data()), {R, groups}, mx::uint16), scale_dtype_);
    auto Bi = mx::view(mx::array(reinterpret_cast<const uint16_t*>(b.data()), {R, groups}, mx::uint16), scale_dtype_);
    auto rowsv = mx::dequantize(W, Sc, Bi, c_.group_size, c_.bits);  // [R, 128]
    return mx::reshape(rowsv, {S, -1});
  }

 private:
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

Model::Model(const std::string& path) {
  auto& files = ModelFiles::at(path);
  auto config = json::parse(files.text("config.json"));
  cfg_ = Config::from(config);
  auto index = json::parse(files.text("model.safetensors.index.json"))["weight_map"];
  std::set<std::string> shards;
  for (auto& [k, v] : index.items()) shards.insert(v.get<std::string>());
  for (auto& shard : shards) {
    auto [arrays, meta] = mx::load_safetensors(files.reader(shard));
    for (auto& [k, a] : arrays)
      if (k.find(".ngram_embedding.") == std::string::npos) w_.insert_or_assign(k, a);
  }
  if (cfg_.ple_layers.size() != 1) throw std::runtime_error("qwen4: one PLE layer expected");
  ngram_ = std::make_unique<NGramTable>(path, cfg_, cfg_.ple_layers[0], 0);
}

Model::~Model() = default;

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

// mlx-lm's GatedResidual: mixes the 4 streams into one block input; `inject` (if given) gets the
// per-stream scales for adding the block's output back.
mx::array Model::gated_residual(const std::string& p, const mx::array& h, mx::array* inject) const {
  int d = cfg_.hidden, hc = cfg_.hc, lr = cfg_.hc_lowrank;
  auto normed = group_norm(h, get(p + ".hc_norm.weight"), d, cfg_.eps);
  auto down = qlinear(p + ".input_mix_weight_down")(normed);
  auto lead = down.shape();
  lead.pop_back();
  auto first = [&](int a, int b) {
    auto start = mx::Shape(down.ndim(), 0), stop = down.shape();
    start.back() = a;
    stop.back() = b;
    return mx::slice(down, start, stop);
  };
  auto w = silu(mx::divide(first(0, lr), sc(down, hc)));
  w = mx::sigmoid(qlinear(p + ".input_mix_weight_up")(w));
  auto shp = lead;
  shp.push_back(hc);
  shp.push_back(d);
  auto mixed = mx::mean(mx::multiply(mx::reshape(w, shp), mx::reshape(normed, shp)), -2);
  if (inject) *inject = mx::multiply(sc(down, 2), mx::sigmoid(mx::divide(first(lr, lr + hc), sc(down, hc))));
  return mixed;
}

static mx::array inject_into(const mx::array& hyper, const mx::array& x, const mx::array& inject) {
  auto added = mx::multiply(mx::expand_dims(x, -2), mx::expand_dims(inject, -1));  // [..,hc,d]
  return mx::add(hyper, mx::reshape(added, hyper.shape()));
}

mx::array Model::deltanet(int l, const mx::array& x, LayerState& st) const {
  std::string p = "model.layers." + std::to_string(l) + ".linear_attn.";
  int S = x.shape(1), nk = cfg_.lin_k_heads, nv = cfg_.lin_v_heads, dk = cfg_.lin_k_dim,
      dv = cfg_.lin_v_dim, K = cfg_.conv_k;
  int key_dim = nk * dk, conv_dim = key_dim * 2 + nv * dv;
  auto mixed = qlinear(p + "in_proj_qkv")(x);
  auto z = mx::reshape(qlinear(p + "in_proj_z")(x), {1, S, nv, dv});
  auto b = qlinear(p + "in_proj_b")(x);
  auto a = qlinear(p + "in_proj_a")(x);
  auto state = st.conv ? *st.conv : mx::zeros({1, K - 1, conv_dim}, x.dtype());
  auto conv_in = mx::concatenate({state, mixed}, 1);
  int L = conv_in.shape(1);
  st.conv = mx::contiguous(mx::slice(conv_in, {0, L - (K - 1), 0}, {1, L, conv_dim}));
  auto conv = silu(mx::conv1d(conv_in, get(p + "conv1d.weight"), 1, 0, 1, conv_dim));
  auto q = mx::reshape(mx::slice(conv, {0, 0, 0}, {1, S, key_dim}), {1, S, nk, dk});
  auto k = mx::reshape(mx::slice(conv, {0, 0, key_dim}, {1, S, 2 * key_dim}), {1, S, nk, dk});
  auto v = mx::reshape(mx::slice(conv, {0, 0, 2 * key_dim}, {1, S, conv_dim}), {1, S, nv, dv});
  // normalize_qk: L2 norm with the 1/sqrt(dk) readout scale folded into q
  double inv = 1.0 / std::sqrt(double(dk));
  float rms_eps = static_cast<float>(1e-6 * inv * inv);
  q = mx::multiply(sc(q, inv * inv), mx::fast::rms_norm(q, std::nullopt, rms_eps));
  k = mx::multiply(sc(k, inv), mx::fast::rms_norm(k, std::nullopt, rms_eps));
  auto beta = mx::sigmoid(b);
  auto A = mx::exp(mx::astype(get(p + "A_log"), mx::float32));
  auto sp = mx::add(a, get(p + "dt_bias"));
  auto softplus = mx::logaddexp(sp, mx::zeros_like(sp));
  auto g = mx::exp(mx::multiply(mx::negative(A), softplus));
  auto rec = st.rec ? *st.rec : mx::zeros({1, nv, dv, dk}, mx::float32);
  auto [y, new_rec] = gated_delta(q, k, v, g, beta, rec);
  st.rec = new_rec;
  // gated RMSNorm (sigmoid gate), then out_proj
  auto normed = mx::fast::rms_norm(y, get(p + "norm.weight"), cfg_.eps);
  auto gated = mx::astype(mx::multiply(normed, mx::sigmoid(mx::astype(z, mx::float32))), y.dtype());
  return qlinear(p + "out_proj")(mx::reshape(gated, {1, S, nv * dv}));
}

mx::array Model::attention(int l, const mx::array& x, LayerState& st) const {
  std::string p = "model.layers." + std::to_string(l) + ".self_attn.";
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

mx::array Model::moe(int l, const mx::array& x) const {
  std::string p = "model.layers." + std::to_string(l) + ".mlp.";
  int S = x.shape(1), K = cfg_.top_k;
  auto logits = mx::matmul(mx::astype(x, mx::float32), mx::transpose(get(p + "gate.weight")));
  auto idx = mx::slice(mx::argpartition(mx::negative(logits), K - 1, -1), {0, 0, 0}, {1, S, K});
  auto w = mx::softmax(mx::take_along_axis(logits, idx, -1), -1, /*precise=*/false);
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
  auto sw = [&](const std::string& n, const mx::array& in) {
    std::string q = p + "switch_mlp." + n + ".";
    return gather_qmm_compat(in, get(q + "weight"), get(q + "scales"), get(q + "biases"),
                             std::nullopt, ri, cfg_.group_size, cfg_.bits, "affine", sort);
  };
  auto up = sw("up_proj", xe), gt = sw("gate_proj", xe);
  auto y = sw("down_proj", mx::multiply(silu(gt), up));
  if (sort) y = mx::unflatten(mx::take(y, inv, 0), 0, {1, S, K});
  y = mx::squeeze(y, -2);  // [1,S,K,D]
  auto routed = mx::astype(mx::sum(mx::multiply(y, mx::expand_dims(w, -1)), -2), x.dtype());
  auto shared = qlinear(p + "shared_expert.down_proj")(
      mx::multiply(silu(qlinear(p + "shared_expert.gate_proj")(x)), qlinear(p + "shared_expert.up_proj")(x)));
  auto sg = mx::sigmoid(qlinear(p + "shared_expert_gate")(x));
  return mx::add(routed, mx::multiply(sg, shared));
}

mx::array Model::ple(int l, const mx::array& h, const std::vector<int>& ids, LayerState& st) const {
  std::string p = "model.layers." + std::to_string(l) + ".ple.";
  int S = ids.size(), d = cfg_.hidden, hc = cfg_.hc, hcd = d * hc;
  auto emb = mx::reshape(ngram_->lookup(ngram_->rows(ids, st.ple_prev), S), {1, S, -1});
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
  int L = full.shape(1);
  st.ple_conv = mx::contiguous(mx::slice(full, {0, L - n, 0}, {1, L, hcd}));
  auto conv = silu(mx::conv1d(full, get(p + "conv1d.weight"), 1, 0, dil, hcd));
  return mx::add(gated, conv);
}

mx::array Model::forward(const std::vector<int>& ids, std::vector<LayerState>& st) const {
  int S = ids.size();
  auto tok = mx::array(ids.data(), {1, S}, mx::int32);
  auto h = mx::dequantize(mx::take(get("model.embed_tokens.weight"), tok, 0),
                          mx::take(get("model.embed_tokens.scales"), tok, 0),
                          mx::take(get("model.embed_tokens.biases"), tok, 0), cfg_.group_size,
                          cfg_.bits);
  h = mx::tile(h, {1, 1, cfg_.hc});
  for (int l = 0; l < cfg_.layers; ++l) {
    std::string p = "model.layers." + std::to_string(l) + ".";
    if (l == cfg_.ple_layers[0]) h = mx::add(h, ple(l, h, ids, st[l]));
    mx::array inject = mx::array(0);
    auto x = gated_residual(p + "attn_hyper_connection", h, &inject);
    x = cfg_.attention[l] ? attention(l, x, st[l]) : deltanet(l, x, st[l]);
    h = inject_into(h, x, inject);
    x = gated_residual(p + "mlp_hyper_connection", h, &inject);
    h = inject_into(h, moe(l, x), inject);
  }
  auto out = gated_residual("model.hyper_connection_mixer", h, nullptr);
  return qlinear("lm_head")(out);
}

// ---------------------------------------------------------------------------------------------

Runner::Runner(const std::string& path) : model_(path) { reset(); }

void Runner::reset() { st_ = model_.make_state(); }

int Runner::run(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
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
  // Prompts in pieces of 2048 tokens (mlx-lm's prefill step).
  std::optional<mx::array> y;
  for (size_t a = 0; a < feed.size(); a += 2048) {
    std::vector<int> piece(feed.begin() + a, feed.begin() + std::min(feed.size(), a + 2048));
    auto logits = model_.forward(piece, st_);
    if (a + 2048 >= feed.size()) y = sample(logits);
    std::vector<mx::array> keep{logits};
    for (auto& s : st_) {
      for (auto* o : {&s.conv, &s.rec, &s.k, &s.v, &s.idx_raw, &s.idx_keys, &s.ple_conv})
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
  while (true) {
    int id = y->item<int>();
    auto next = sample(model_.forward({id}, st_));
    mx::async_eval(next);
    ++stats.rounds;
    if (emit(id)) break;
    y = next;
  }
  stats.decode_s = std::chrono::duration<double>(clk::now() - t1).count();
  return 0;
}

// ---------------------------------------------------------------------------------------------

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
