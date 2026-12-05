#include "model.h"

#include <chrono>
#include <cmath>
#include <map>
#include <cstdlib>
#include <stdexcept>

#include "kernels.h"
#include <mlx/compile_impl.h>

namespace inkling {

// ---------------------------------------------------------------------------------------------
// small helpers

static mx::array f32(const mx::array& a) { return mx::astype(a, mx::float32); }

// a[..., start:stop, ...] along `axis` (negative axes allowed); optional stride.
static mx::array sl(const mx::array& a, int axis, int start, int stop, int stride = 1) {
  int nd = a.ndim();
  if (axis < 0) axis += nd;
  mx::Shape b(nd, 0), e(a.shape()), s(nd, 1);
  int n = a.shape(axis);
  if (start < 0) start += n;
  if (stop < 0) stop += n;
  b[axis] = start;
  e[axis] = stop;
  s[axis] = stride;
  return mx::slice(a, b, e, s);
}

// a[..., i, ...] (removes the axis)
static mx::array at(const mx::array& a, int axis, int i) { return mx::take(a, i, axis); }

static mx::array norm(const mx::array& x, const std::optional<mx::array>& w, float eps) {
  return mx::fast::rms_norm(f32(x), w, eps);
}

static mx::array clip_heads(const mx::array& x, float limit,
                            const std::optional<mx::array>& scale = std::nullopt) {
  auto value = f32(x);
  if (scale) value = mx::multiply(value, f32(*scale));
  auto len = mx::sqrt(mx::sum(mx::square(value), -1, true));
  auto factor = mx::minimum(mx::array(1.0f),
                            mx::divide(mx::array(limit), mx::add(len, mx::array(1e-6f))));
  return mx::astype(mx::multiply(value, factor), x.dtype());
}

// Attention over the depth axis: each block output (closed) plus the running partial.
// queries [nq * D] or [nq, D]; returns [B, T, nq, D] f32.
static mx::array read_blocks(const std::vector<mx::array>& closed, const mx::array& partial,
                             const mx::array& queries, float eps, bool normalize_values) {
  std::vector<mx::array> parts(closed.begin(), closed.end());
  parts.push_back(partial);
  auto values = f32(mx::stack(parts, -2));
  auto keys = mx::fast::rms_norm(values, std::nullopt, eps);
  int d = partial.shape(-1);
  auto q = f32(mx::reshape(queries, {-1, d}));
  auto scores = mx::multiply(mx::matmul(q, mx::swapaxes(keys, -1, -2)),
                             mx::array(std::pow(static_cast<float>(d), -0.5f)));
  auto p = mx::softmax(scores, -1);
  return mx::matmul(p, normalize_values ? keys : values);
}

static mx::array stock_messages(const mx::array& queries, const mx::array& states, float scale) {
  auto w = mx::softmax(mx::multiply(mx::matmul(queries, mx::swapaxes(states, -1, -2)),
                                    mx::array(scale)),
                       -1);
  return mx::matmul(w, states);
}

// ---------------------------------------------------------------------------------------------
// Config

Config Config::from(const json& t, const json& full) {
  Config c;
  c.hidden = t["hidden_size"];
  c.layers = t["num_hidden_layers"];
  c.heads = t["num_attention_heads"];
  c.kv_heads = t["num_key_value_heads"];
  c.head_dim = t["head_dim"];
  c.vocab = t["unpadded_vocab_size"];
  c.window = t["sliding_window_size"];
  c.conv_size = t["sconv_kernel_size"];
  c.block_every = t["n_layers_per_attn_res_block"];
  c.experts_per_tok = t["num_experts_per_tok"];
  auto& loop = t["loop_config"];
  c.core_start = loop["core_start"];
  c.core_end = loop["core_end"];
  c.passes = loop["num_passes"];
  if (loop.value("is_varloop", false)) throw std::runtime_error("varloop unsupported");
  c.eps = t["rms_norm_eps"];
  c.qk_clip = t["qk_l2_clip_threshold"];
  c.rel_clip = t["rel_l2_clip_threshold"];
  c.log_alpha = t["log_scaling_alpha"];
  c.log_floor = t["log_scaling_n_floor"];
  c.route_scale = t["route_scale"];
  c.gate_cap = t["mlp_gate_softcap"];
  c.up_cap = t["mlp_up_softcap"];
  c.logit_cap = t.value("final_logit_softcapping", 0.0f);
  c.value_norm = t["use_value_norm_no_gamma"];
  c.normalize_values = t["attn_res_normalize_values"];
  c.local_layers = t["local_layer_ids"].get<std::vector<int>>();
  if (full.contains("mtp_config"))
    c.capture_visits = full["mtp_config"]["target_layer_ids"].get<std::vector<int>>();
  return c;
}

bool Config::sliding(int layer) const {
  for (int l : local_layers)
    if (l == layer) return true;
  return false;
}

// ---------------------------------------------------------------------------------------------
// KV state

void KVState::reserve(int S, const mx::Shape& rows_shape, mx::Dtype dtype) {
  int cap = k ? k->shape(2) : 0;
  if (len + S <= cap) return;
  int keep = sliding ? std::min(len, window - 1) : len;
  int step = sliding ? 256 : 1024;
  int ncap = ((keep + S + step - 1) / step + (sliding ? 1 : 0)) * step;
  auto shape = rows_shape;
  shape[2] = ncap;
  auto nk = mx::zeros(shape, dtype), nv = mx::zeros(shape, dtype);
  if (keep) {
    nk = mx::slice_update(nk, sl(*k, 2, len - keep, len), {0, 0, 0, 0},
                          {shape[0], shape[1], keep, shape[3]});
    nv = mx::slice_update(nv, sl(*v, 2, len - keep, len), {0, 0, 0, 0},
                          {shape[0], shape[1], keep, shape[3]});
  }
  // The fast path writes into these buffers from a kernel: materialize them now so that MLX
  // never sees them as lazy (or donatable) graph values afterwards.
  mx::eval(nk, nv);
  k = nk;
  v = nv;
  len = keep;
}

void KVState::append(const mx::array& kn, const mx::array& vn) {
  int S = kn.shape(2);
  int cap = k ? k->shape(2) : 0;
  if (len + S > cap) {
    // sliding: keep the last window-1 rows; global: keep everything. Either way into a new buffer
    // (no aliasing between the copy's source and destination).
    int keep = sliding ? std::min(len, window - 1) : len;
    int step = sliding ? 256 : 1024;
    int ncap = ((keep + S + step - 1) / step + (sliding ? 1 : 0)) * step;
    auto shape = kn.shape();
    shape[2] = ncap;
    auto nk = mx::zeros(shape, kn.dtype()), nv = mx::zeros(shape, vn.dtype());
    if (keep) {
      nk = mx::slice_update(nk, sl(*k, 2, len - keep, len), {0, 0, 0, 0},
                            {shape[0], shape[1], keep, shape[3]});
      nv = mx::slice_update(nv, sl(*v, 2, len - keep, len), {0, 0, 0, 0},
                            {shape[0], shape[1], keep, shape[3]});
    }
    k = nk;
    v = nv;
    len = keep;
  }
  auto stop = k->shape();
  stop[2] = len + S;
  k = mx::slice_update(*k, kn, {0, 0, len, 0}, stop);
  v = mx::slice_update(*v, vn, {0, 0, len, 0}, stop);
  len += S;
  offset += S;
}

std::pair<mx::array, mx::array> KVState::update(const mx::array& kn, const mx::array& vn) {
  int S = kn.shape(2);
  append(kn, vn);
  int start = read_start(S);
  return {sl(*k, 2, start, len), sl(*v, 2, start, len)};
}

void KVState::trim(int n) {
  if (n <= 0) return;
  offset -= n;
  len -= n;
}

// ---------------------------------------------------------------------------------------------
// Short convolution

Convolution::Convolution(Checkpoint& ck, const std::string& stem, bool dynamic) {
  if (dynamic) {
    dynamic_ = ck.take_weight(stem + ".weight_proj");
    weight_ = f32(ck.take(stem + ".static_w"));  // [size, C]
  } else {
    weight_ = f32(mx::transpose(at(ck.take(stem + ".weight"), 1, 0)));  // [C,1,K] -> [K, C]
  }
  size_ = weight_.shape(0);
}

mx::array Convolution::operator()(const mx::array& x, std::optional<mx::array>& state,
                                  const std::optional<mx::array>& drive,
                                  const std::optional<mx::array>& add,
                                  std::optional<mx::Dtype> out_dtype,
                                  mx::array* history_out) const {
  int B = x.shape(0), T = x.shape(1), C = x.shape(2), K = size_;
  auto xf = f32(x);
  auto prev = state ? *state : mx::zeros({B, K - 1, C}, mx::float32);
  auto history = mx::concatenate({prev, xf}, 1);
  if (history_out) *history_out = history;
  if (T > K)  // a slice would keep the whole prefill buffer alive
    state = mx::take(xf, mx::arange(T - K + 1, T, mx::int32), 1);
  else
    state = sl(history, 1, history.shape(1) - (K - 1), history.shape(1));

  mx::array weighted = mx::array(0.0f);
  float divisor;
  if (!dynamic_) {
    auto w = mx::expand_dims(mx::transpose(weight_), -1);  // [C, K, 1]
    weighted = mx::conv1d(history, w, 1, 0, 1, C);
    divisor = std::sqrt(static_cast<float>(K + 1));
  } else {
    int heads = dynamic_->out_features() / K;
    auto change = mx::reshape(f32(linear(*drive, *dynamic_)), {B, T, heads, K});
    weighted = mx::zeros({B, T, heads, C / heads}, mx::float32);
    for (int lag = 0; lag < K; ++lag) {
      auto current = mx::reshape(sl(history, 1, K - 1 - lag, K - 1 - lag + T),
                                 {B, T, heads, C / heads});
      auto coeff = mx::add(mx::reshape(at(weight_, 0, lag), {heads, -1}),
                           mx::expand_dims(at(change, -1, lag), -1));
      weighted = mx::add(weighted, mx::multiply(current, coeff));
    }
    weighted = mx::reshape(weighted, x.shape());
    divisor = std::sqrt(static_cast<float>(2 * K + 1));
  }
  auto out = mx::astype(mx::divide(mx::add(xf, weighted), mx::array(divisor)), x.dtype());
  if (!out_dtype) return out;
  auto joined = f32(out);
  if (add) joined = mx::add(joined, f32(*add));
  return mx::astype(joined, *out_dtype);
}

// ---------------------------------------------------------------------------------------------
// Controller (passes 2 and 3 of the core loop)

mx::array Controller::operator()(const mx::array& x_, const mx::array& message_, float eps) const {
  auto x = f32(x_), message = f32(message_);
  auto mixed = mx::concatenate({norm(x, std::nullopt, eps), norm(message, std::nullopt, eps)}, -1);
  auto state = f32(linear(mx::astype(mixed, down.dtype()), down));
  auto fg = linear(state, forget), gn = linear(state, gain);
  return mx::add(mx::multiply(mx::subtract(mx::array(1.0f), mx::tanh(fg)), x),
                 mx::multiply(mx::tanh(gn), message));
}

// ---------------------------------------------------------------------------------------------
// Routed experts (NVFP4 codes, E4M3 per-16 scales, per-expert outer scale)

mx::array PackedExperts::operator()(const mx::array& rows, const mx::array& experts,
                                    const std::optional<mx::array>& row_ids, bool sorted) const {
  auto [inputs, row_scales] = kernels::expert_inputs(rows);
  auto result = gather_qmm_nvfp4(inputs, codes, scales, row_ids, experts, sorted);
  auto scale = row_ids ? mx::take(row_scales, *row_ids, 0) : row_scales;
  auto per_expert = mx::expand_dims(mx::take(outer, experts, 0), {-2, -1});
  result = mx::multiply(result, mx::multiply(scale, per_expert));
  return mx::astype(result, rows.dtype());
}

static PackedExperts load_experts(Checkpoint& ck, const std::string& stem, const std::string& mode) {
  if (mode != "nvfp4") throw std::runtime_error("only NVFP4 experts are supported: " + mode);
  PackedExperts e;
  e.codes = mx::view(ck.take(stem), mx::uint32);
  e.scales = ck.take(stem + "_scale");
  e.outer = mx::divide(ck.take(stem + "_amax"), ck.take(stem + "_outer_scale_denominator"));
  return e;
}

// ---------------------------------------------------------------------------------------------
// Layer

Layer::Layer(Checkpoint& ck, const Config& cfg, int index) : cfg_(cfg), index_(index) {
  auto P = "layers." + std::to_string(index) + ".";
  sliding_ = cfg.sliding(index);
  boundary_ = index % cfg.block_every == 0;
  if (index) attn_query_ = ck.take("attn_res.attn_queries." + std::to_string(index - 1));
  mlp_query_ = ck.take("attn_res.mlp_queries." + std::to_string(index));
  if (sliding_)
    qkv_norm_ = {ck.take(P + "attn_norm.weight")};
  else
    for (auto k : {"q", "k", "v"}) qkv_norm_.push_back(ck.take(P + k + "_input_norm.weight"));
  ffn_norm_ = ck.take(P + "mlp_norm.weight");
  auto A = P + "attn.";
  q_ = ck.take_weight(A + "wq_du.weight");
  k_ = ck.take_weight(A + "wk_dv.weight");
  v_ = ck.take_weight(A + "wv_dv.weight");
  r_ = ck.take_weight(A + "wr_du.weight");
  sink_ = ck.take_weight(A + "attn_sink_proj.weight");
  gate_ = ck.take_weight(A + "gate_attn.weight");
  out_ = ck.take_weight(A + "wo_ud.weight");
  q_scale_ = ck.take(A + "q_l2_clip.scale");
  r_scale_ = ck.take(A + "rel_l2_clip.scale");
  rel_basis_ = ck.take(A + "rel_logits_proj.proj");
  convs_[0] = Convolution(ck, A + "k_sconv", !sliding_);
  convs_[1] = Convolution(ck, A + "v_sconv", !sliding_);
  convs_[2] = Convolution(ck, P + "attn_sconv", false);
  convs_[3] = Convolution(ck, P + "mlp_sconv", false);
  router_ = f32(ck.take(P + "mlp.gate.weight"));
  router_bias_ = ck.take(P + "mlp.gate.bias");
  auto mode = ck.expert_modes.at(index);
  gate_up_ = load_experts(ck, P + "mlp.experts.w13_weight", mode);
  down_ = load_experts(ck, P + "mlp.experts.w2_weight", mode);
  if (ck.has(P + "controllers.attn.down_weight")) {
    for (auto k : {"attn", "k", "v", "mlp"}) {
      auto C = P + "controllers." + k + ".";
      Controller c;
      c.down = ck.take_weight(C + "down_weight");
      c.forget = ck.take_weight(C + "forget_weight");
      c.forget.w = f32(c.forget.w);
      c.gain = ck.take_weight(C + "gain_weight");
      c.gain.w = f32(c.gain.w);
      controllers_.push_back(c);
    }
  }
  for (auto& [k, v] : ck.tensors)
    if (k.rfind(P, 0) == 0) throw std::runtime_error("unrecognized layer tensor: " + k);
  // `this` is stable: Model reserves its layer vector before constructing layers.
  // Each layer needs its own compile-cache id: mx::compile keys std::function targets by type,
  // so 48 identical lambda types would share (and thrash) one cache entry.
  auto id = reinterpret_cast<std::uintptr_t>(this);
  // Default is bit-exact with MTPLX: compile (graph simplification) but no kernel fusion, since
  // fused elementwise kernels skip the bf16 rounding between ops (~1 ulp per op, which the
  // 48-visit loop and expert routing amplify). INKSPEED_FUSE=1 trades that for ~24% speed.
  static bool fuse = [] {
    bool on = std::getenv("INKSPEED_FUSE") && std::string(std::getenv("INKSPEED_FUSE")) == "1";
    mx::set_compile_mode(on ? mx::CompileMode::enabled : mx::CompileMode::no_fuse);
    return on;
  }();
  (void)fuse;
  const char* which = std::getenv("INKSPEED_COMPILE");  // e.g. "pre", "post", "none"
  std::string w = which ? which : "pre,post";
  pre_c_ = [this](const std::vector<mx::array>& in) { return pre(in); };
  post_c_ = [this](const std::vector<mx::array>& in) { return post(in); };
  if (w.find("pre") != std::string::npos) pre_c_ = mx::detail::compile(pre_c_, id);
  if (w.find("post") != std::string::npos) post_c_ = mx::detail::compile(post_c_, id + 1);
}

// Attention with a query-dependent sink: an extra all-zero key/value whose bias is the sink.
static mx::array stock_attention(const mx::array& query, const mx::array& key_,
                                 const mx::array& value_, const mx::array& profiles,
                                 const mx::array& sink, int window) {
  int B = query.shape(0), H = query.shape(1), rows = query.shape(2), W = query.shape(3);
  int keys = key_.shape(2);
  auto zero = mx::zeros({B, key_.shape(1), 1, W}, key_.dtype());
  auto key = mx::concatenate({key_, zero}, 2);
  auto value = mx::concatenate({value_, zero}, 2);
  int step = std::max(1, (4 * 1024 * 1024) / (B * H * (keys + 1)));
  float scale = std::pow(static_cast<float>(W), -0.5f);
  std::vector<mx::array> parts;
  for (int s = 0; s < rows; s += step) {
    int e = std::min(rows, s + step);
    auto bias = kernels::relative_bias(sl(profiles, 1, s, e), sl(sink, 1, s, e), keys,
                                       keys - rows + s, window);
    parts.push_back(mx::fast::scaled_dot_product_attention(sl(query, 2, s, e), key, value, scale,
                                                           "", bias));
  }
  return parts.size() == 1 ? parts[0] : mx::concatenate(parts, 2);
}

std::vector<mx::array> Layer::pre(const std::vector<mx::array>& in) const {
  const auto& x = in[0];
  const auto& tau = in[1];
  std::optional<mx::array> conv0 = in[2], conv1 = in[3];
  std::optional<mx::array> messages;
  if (in[4].ndim()) messages = in[4];
  std::vector<mx::array> closed(in.begin() + 5, in.end());
  float eps = cfg_.eps;
  int B = x.shape(0), T = x.shape(1);
  int H = q_scale_.shape(0), W = q_scale_.shape(1);

  // Depth read -> the three attention inputs.
  auto read = attn_query_ ? read_blocks(closed, x, *attn_query_, eps, cfg_.normalize_values)
                          : mx::expand_dims(x, -2);
  mx::array q_in = mx::array(0.0f), k_in = q_in, v_in = q_in;
  if (sliding_ && !messages) {
    q_in = k_in = v_in = mx::astype(norm(at(read, -2, 0), qkv_norm_[0], eps), x.dtype());
  } else {
    mx::array src[3] = {at(read, -2, 0), at(read, -2, sliding_ ? 0 : 1),
                        at(read, -2, sliding_ ? 0 : 2)};
    if (messages)
      for (int i = 0; i < 3; ++i) src[i] = controllers_[i](src[i], at(*messages, -2, i), eps);
    q_in = mx::astype(norm(src[0], qkv_norm_[0], eps), x.dtype());
    k_in = mx::astype(norm(src[1], qkv_norm_[sliding_ ? 0 : 1], eps), x.dtype());
    v_in = mx::astype(norm(src[2], qkv_norm_[sliding_ ? 0 : 2], eps), x.dtype());
  }

  // Projections, key/value short convolutions, clips, value norm, position scale.
  auto q_lin = linear(q_in, q_), r_lin = linear(q_in, r_), sink = linear(q_in, sink_),
       gate_lin = linear(q_in, gate_);
  auto k_lin = linear(k_in, k_), v_lin = linear(v_in, v_);
  mx::array hist0 = x, hist1 = x;
  auto k_conv = convs_[0](k_lin, conv0, k_in, std::nullopt, std::nullopt, &hist0);
  auto v_conv = convs_[1](v_lin, conv1, v_in, std::nullopt, std::nullopt, &hist1);
  auto q = clip_heads(mx::reshape(q_lin, {B, T, H, W}), cfg_.qk_clip, q_scale_);
  auto rel = clip_heads(mx::reshape(r_lin, {B, T, H, -1}), cfg_.rel_clip, r_scale_);
  auto k = clip_heads(mx::reshape(k_conv, {B, T, -1, W}), cfg_.qk_clip);
  auto v = mx::reshape(v_conv, {B, T, -1, W});
  if (cfg_.value_norm) v = mx::astype(norm(v, std::nullopt, cfg_.eps), v_in.dtype());
  if (!sliding_) {
    q = mx::astype(mx::multiply(f32(q), tau), q.dtype());
    rel = mx::astype(mx::multiply(f32(rel), tau), rel.dtype());
  }
  auto query = mx::transpose(q, {0, 2, 1, 3});
  auto k_rows = mx::transpose(k, {0, 2, 1, 3}), v_rows = mx::transpose(v, {0, 2, 1, 3});
  auto profiles = mx::matmul(rel, mx::astype(rel_basis_, rel.dtype()));
  return {query, k_rows, v_rows, profiles, sink, gate_lin, *conv0, *conv1, hist0, hist1};
}

mx::array Layer::experts(const mx::array& hidden) const {
  int D = hidden.shape(-1), K = cfg_.experts_per_tok;
  auto flat = mx::reshape(hidden, {-1, D});
  int N = flat.shape(0);
  auto scores = mx::sigmoid(mx::matmul(f32(flat), mx::transpose(router_)));
  auto selected = sl(mx::argpartition(mx::negative(mx::add(scores, router_bias_)), K - 1, -1), -1,
                     0, K);
  auto prob = mx::take_along_axis(scores, selected, -1);
  prob = mx::multiply(mx::divide(prob, mx::add(mx::sum(prob, -1, true), mx::array(1e-20f))),
                      mx::array(cfg_.route_scale));
  auto experts = mx::flatten(selected);
  bool group = N > 32;
  auto order = group ? mx::argsort(experts) : mx::arange(N * K, mx::uint32);
  if (group) experts = mx::take(experts, order, 0);
  auto row_ids = mx::floor_divide(order, mx::array(K, order.dtype()));
  auto pairs = gate_up_(mx::expand_dims(flat, 1), experts, row_ids, group);
  auto gate = f32(sl(pairs, -1, 0, pairs.shape(-1), 2));
  auto up = f32(sl(pairs, -1, 1, pairs.shape(-1), 2));
  auto gc = mx::array(cfg_.gate_cap), uc = mx::array(cfg_.up_cap);
  auto mid = mx::astype(
      mx::multiply(mx::multiply(mx::multiply(gc, mx::tanh(mx::divide(gate, gc))), mx::sigmoid(gate)),
                   mx::multiply(uc, mx::tanh(mx::divide(up, uc)))),
      pairs.dtype());
  auto out = at(down_(mid, experts, std::nullopt, group), 1, 0);  // [N*K, D]
  if (group) out = mx::take(out, mx::argsort(order), 0);
  out = mx::reshape(out, {N, K, D});
  auto mixed = mx::sum(mx::multiply(f32(out), mx::expand_dims(prob, -1)), -2);
  return mx::reshape(mx::astype(mixed, hidden.dtype()), hidden.shape());
}

std::vector<mx::array> Layer::post(const std::vector<mx::array>& in) const {
  const auto& heads_first = in[0];
  const auto& gate_lin = in[1];
  const auto& x = in[2];
  std::optional<mx::array> conv2 = in[3], conv3 = in[4];
  std::optional<mx::array> messages;
  if (in[5].ndim()) messages = in[5];
  std::vector<mx::array> closed(in.begin() + 6, in.end());
  float eps = cfg_.eps;
  int B = x.shape(0), T = x.shape(1);

  auto h = mx::reshape(mx::transpose(heads_first, {0, 2, 1, 3}), {B, T, -1});
  auto gated = mx::astype(mx::multiply(f32(h), mx::sigmoid(f32(gate_lin))), h.dtype());
  auto attn = linear(gated, out_);
  mx::array hist2 = x, hist3 = x;
  auto residual = convs_[2](attn, conv2, std::nullopt,
                            boundary_ ? std::nullopt : std::optional<mx::array>(x), mx::float32,
                            &hist2);
  if (boundary_) closed.push_back(x);
  auto ffn = at(read_blocks(closed, residual, mlp_query_, eps, cfg_.normalize_values), -2, 0);
  if (messages) ffn = controllers_[3](ffn, at(*messages, -2, 3), eps);
  auto ffn_in = mx::astype(norm(ffn, ffn_norm_, eps), x.dtype());
  auto routed = experts(ffn_in);
  auto out = convs_[3](routed, conv3, std::nullopt, residual, x.dtype(), &hist3);
  return {out, *conv2, *conv3, hist2, hist3};
}

mx::array Layer::operator()(const mx::array& x, std::vector<mx::array>& closed, VisitState& st,
                            const std::optional<mx::array>& messages, bool tape) const {
  int B = x.shape(0), T = x.shape(1), K = cfg_.conv_size;
  auto state = [&](int slot, int channels) {
    return st.conv[slot] ? *st.conv[slot] : mx::zeros({B, K - 1, channels}, mx::float32);
  };
  auto none = mx::array(0.0f);
  int kv_width = k_.out_features();

  // Position scale of the global visits (depends on the running offset, so it is an input).
  auto tau = none;
  if (!sliding_) {
    auto pos = mx::add(mx::arange(static_cast<double>(T), mx::float32),
                       mx::array(static_cast<float>(st.kv.offset) + 1.0f));
    tau = mx::add(mx::array(1.0f),
                  mx::multiply(mx::array(cfg_.log_alpha),
                               mx::log(mx::maximum(mx::divide(pos, mx::array(cfg_.log_floor)),
                                                   mx::array(1.0f)))));
    tau = mx::reshape(tau, {T, 1, 1});
  }
  std::vector<mx::array> in{x, tau, state(0, kv_width), state(1, kv_width),
                            messages ? *messages : none};
  in.insert(in.end(), closed.begin(), closed.end());
  static bool check = std::getenv("INKSPEED_CHECK") != nullptr;
  auto compare = [&](const char* what, const std::vector<mx::array>& ref,
                     const std::vector<mx::array>& got) {
    for (size_t i = 0; i < ref.size(); ++i) {
      auto d = mx::max(mx::abs(mx::subtract(f32(ref[i]), f32(got[i])))).item<float>();
      if (d > 0)
        fprintf(stderr, "[check] layer %2d T=%d %s out[%zu] max|d|=%g\n", index_, T, what, i, d);
    }
  };
  if (check) compare("pre", pre(in), pre_c_(in));
  auto a = pre_c_(in);
  st.conv[0] = a[6];
  st.conv[1] = a[7];

  auto [kk, vv] = st.kv.update(a[1], a[2]);
  auto heads_first = stock_attention(a[0], kk, vv, a[3], a[4], sliding_ ? cfg_.window : 0);

  std::vector<mx::array> pin{heads_first, a[5], x, state(2, x.shape(2)), state(3, x.shape(2)),
                             messages ? *messages : none};
  pin.insert(pin.end(), closed.begin(), closed.end());
  if (check) compare("post", post(pin), post_c_(pin));
  auto b = post_c_(pin);
  st.conv[2] = b[1];
  st.conv[3] = b[2];
  for (int i = 0; i < 4; ++i) st.tape[i].reset();
  if (tape) {
    st.tape[0] = a[8];
    st.tape[1] = a[9];
    st.tape[2] = b[3];
    st.tape[3] = b[4];
  }
  if (boundary_) closed.push_back(x);
  return b[0];
}

void collect(const Weight& w, std::vector<mx::array>& out) {
  out.push_back(w.w);
  if (w.scales) out.push_back(*w.scales);
  if (w.biases) out.push_back(*w.biases);
}

void Layer::collect(std::vector<mx::array>& out) const {
  if (attn_query_) out.push_back(*attn_query_);
  out.insert(out.end(), {mlp_query_, ffn_norm_, q_scale_, r_scale_, rel_basis_, router_,
                         router_bias_, gate_up_.outer, down_.outer});
  if (!expert_slots_requested())
    out.insert(out.end(), {gate_up_.codes, gate_up_.scales, down_.codes, down_.scales});
  out.insert(out.end(), qkv_norm_.begin(), qkv_norm_.end());
  for (auto* w : {&q_, &k_, &v_, &r_, &sink_, &gate_, &out_}) inkling::collect(*w, out);
  for (auto& c : convs_) c.collect(out);
  for (auto& c : controllers_)
    for (auto* w : {&c.down, &c.forget, &c.gain}) inkling::collect(*w, out);
}

// ---------------------------------------------------------------------------------------------
// Model

Model::Model(Checkpoint& ck) {
  cfg_ = Config::from(ck.text, ck.config);
  for (int i = 0; i < cfg_.core_start; ++i) visits_.push_back(i);
  for (int p = 0; p < cfg_.passes; ++p)
    for (int i = cfg_.core_start; i < cfg_.core_end; ++i) visits_.push_back(i);
  for (int i = cfg_.core_end; i < cfg_.layers; ++i) visits_.push_back(i);

  embed_ = ck.take_weight("embed.weight");
  embed_norm_ = ck.take("embed_norm.weight");
  final_norm_ = ck.take("norm.weight");
  unembed_ = ck.take_weight("unembed.weight");
  final_query_ = ck.take("attn_res.output_query");
  int size = cfg_.core_end - cfg_.core_start;
  auto main = mx::reshape(ck.take("middle_cycle_cross_pass_queries"), {size, 2, -1});
  auto kvq = mx::reshape(ck.take("middle_cycle_cross_pass_kv_queries"), {size, 2, -1});
  message_queries_ = mx::concatenate({sl(main, 1, 0, 1), kvq, sl(main, 1, 1, 2)}, 1);
  layers_.reserve(cfg_.layers);
  for (int i = 0; i < cfg_.layers; ++i) layers_.emplace_back(ck, cfg_, i);
  if (!ck.tensors.empty())
    throw std::runtime_error("unrecognized target tensor: " + ck.tensors.begin()->first);
  // Materialize every weight (and derived cast/view) now. Compiled functions capture weights as
  // constants; a still-lazy Load would be traced into the compiled graph and re-run every call.
  // Low-memory mode: the expert tensors stay lazy (never read); an ExpertCache serves them.
  if (int slots = expert_slots_requested()) {
    experts_ = std::make_shared<ExpertCache>(ck.dir, cfg_.layers, slots,
                                             layers_[0].expert_scale_dtype());
    set_expert_cache(experts_.get());
  }
  std::vector<mx::array> all{embed_norm_, final_norm_, final_query_, message_queries_};
  collect(embed_, all);
  collect(unembed_, all);
  for (auto& l : layers_) l.collect(all);
  mx::eval(all);
}

Cache Model::make_cache() const {
  Cache c(visits_.size());
  for (size_t i = 0; i < visits_.size(); ++i) {
    c[i].kv.sliding = cfg_.sliding(visits_[i]);
    c[i].kv.window = cfg_.window;
  }
  return c;
}

mx::array Model::embed(const mx::array& ids) const {
  auto rows = mx::dequantize(mx::take(embed_.w, ids, 0), mx::take(*embed_.scales, ids, 0),
                             mx::take(*embed_.biases, ids, 0), embed_.group_size, embed_.bits);
  return mx::fast::rms_norm(rows, embed_norm_, cfg_.eps);
}

mx::array fast_final(const std::vector<mx::array>& closed, const mx::array& x,
                     const mx::array& query, const mx::array& norm_w);  // fast.cpp

static bool fast_enabled() {
  static bool on = [] {
    const char* e = std::getenv("INKSPEED_FAST");
    return !(e && std::string(e) == "0");
  }();
  return on;
}

ForwardOut Model::forward(const mx::array& ids, Cache& cache, bool capture, bool tape) const {
  if (cache.size() != visits_.size()) throw std::runtime_error("cache/visit mismatch");
  // (diagnostic) INKSPEED_CHUNK_PREFILL=N: prompts in N-row pieces (1-8) of the fused path
  static const char* chunk_env = std::getenv("INKSPEED_CHUNK_PREFILL");
  static bool chunk = chunk_env != nullptr;
  if (experts_ || (chunk && fast_enabled())) {
    // Low-memory mode: only the fused path serves experts from the cache, so prompts run as
    // 8-row pieces of it (the reference path would read every expert).
    if (!fast_enabled()) throw std::runtime_error("low-memory mode needs the fused path (INKSPEED_FAST)");
    // a piece of R rows routes to at most 8R distinct experts a layer, which must fit the slots
    int T = ids.shape(1), R = experts_ ? std::clamp(experts_->slots() / 8, 1, 8) : 8;
    if (!experts_) R = std::clamp(std::atoi(chunk_env), 1, 8);
    if (T > R) {
      if (tape) throw std::runtime_error("low-memory mode: taped forward over the slot limit");
      std::vector<mx::array> hs;
      std::vector<std::vector<mx::array>> caps;
      for (int t0 = 0; t0 < T; t0 += R) {
        auto o = forward(mx::slice(ids, {0, t0}, {1, std::min(T, t0 + R)}), cache, capture, false);
        mx::eval(o.hidden);
        hs.push_back(o.hidden);
        caps.push_back(o.captures);
      }
      ForwardOut out{mx::concatenate(hs, 1), {}};
      for (size_t c = 0; c < caps[0].size(); ++c) {
        std::vector<mx::array> parts;
        for (auto& v : caps) parts.push_back(v[c]);
        out.captures.push_back(mx::concatenate(parts, 1));
      }
      return out;
    }
  }
  std::vector<mx::array> closed, entry_blocks;
  std::optional<mx::array> messages, entry;
  std::vector<std::pair<int, mx::array>> captured;
  auto want = [&](int visit) {
    if (!capture) return false;
    for (int c : cfg_.capture_visits)
      if (c == visit) return true;
    return false;
  };
  auto x = embed(ids);
  // Decode and verify panels (<= 8 rows) take the fused path; prompts take the reference path.
  bool use_fast = fast_enabled() && ids.shape(0) == 1 && ids.shape(1) <= 8;
  auto no_queries = mx::zeros({1}, mx::float32);
  float scale = std::pow(static_cast<float>(cfg_.hidden), -0.5f);
  for (int visit = 0; visit < static_cast<int>(visits_.size()); ++visit) {
    int index = visits_[visit];
    if (index == cfg_.core_start) {
      if (visit == cfg_.core_start) {
        entry = x;
        entry_blocks = closed;
        messages.reset();
      } else {
        std::vector<mx::array> prior(closed.begin() + entry_blocks.size() + 1, closed.end());
        prior.push_back(x);
        messages = mx::fast::rms_norm(f32(mx::stack(prior, -2)), std::nullopt, cfg_.eps);
        x = *entry;
        closed = entry_blocks;
      }
    }
    if (want(visit)) captured.emplace_back(visit, x);
    bool in_core = index >= cfg_.core_start && index < cfg_.core_end;
    if (use_fast) {
      auto mq = in_core ? at(message_queries_, 0, index - cfg_.core_start) : no_queries;
      x = layers_[index].fast(x, closed, cache[visit], in_core ? messages : std::nullopt, mq, tape);
      continue;
    }
    std::optional<mx::array> message;
    if (in_core && messages)
      message = stock_messages(at(message_queries_, 0, index - cfg_.core_start), *messages, scale);
    static bool vt = std::getenv("INKSPEED_VISIT_TIMING") != nullptr;
    auto vt0 = std::chrono::steady_clock::now();
    if (vt) mx::eval(x);
    x = layers_[index](x, closed, cache[visit], message, tape);
    if (vt) {
      mx::eval(x);
      double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - vt0).count();
      static std::map<std::string, std::pair<double, int>> acc;
      static int calls = 0;
      auto key = std::string(cfg_.sliding(index) ? "sliding" : "global ") + (message ? "+msg" : "    ");
      acc[key].first += us;
      acc[key].second += 1;
      if (++calls % (48 * 16) == 0) {
        for (auto& [k, v] : acc) fprintf(stderr, "[visit] T=%d %s avg %.0f us x%d/step\n", x.shape(1), k.c_str(), v.first / v.second, v.second / 16);
        acc.clear();
      }
    }
  }
  mx::array hidden = x;
  if (use_fast) {
    hidden = fast_final(closed, x, final_query_, final_norm_);
  } else {
    auto last = at(read_blocks(closed, x, final_query_, cfg_.eps, cfg_.normalize_values), -2, 0);
    hidden = mx::astype(norm(last, final_norm_, cfg_.eps), x.dtype());
  }
  if (want(static_cast<int>(visits_.size()))) captured.emplace_back(visits_.size(), hidden);
  ForwardOut out{hidden, {}};
  for (int c : cfg_.capture_visits)
    for (auto& [v, a] : captured)
      if (v == c) out.captures.push_back(a);
  return out;
}

void Model::commit(Cache& cache, int kept, int total) const {
  if (kept < 1 || kept > total) throw std::runtime_error("commit keeps a prefix of the block");
  int K = cfg_.conv_size;
  for (auto& st : cache) {
    if (kept < total) {
      st.kv.trim(total - kept);
      for (int s = 0; s < 4; ++s) {
        if (!st.tape[s]) throw std::runtime_error("commit without a taped forward");
        // conv state after `kept` rows = history[:, kept : kept + K - 1] (a view: no kernel)
        auto& h = *st.tape[s];
        st.conv[s] = mx::slice(h, {0, kept, 0}, {h.shape(0), kept + K - 1, h.shape(2)});
      }
    }
    for (auto& t : st.tape) t.reset();
  }
}

mx::array fast_head(const mx::array& h, const Weight& w, int vocab, float cap);

mx::array Model::head(const mx::array& h) const {
  static int min_rows = [] {
    auto* v = std::getenv("INKSPEED_HEAD_MIN");  // fused head from this many rows (9: off)
    return v ? std::atoi(v) : 1;
  }();
  if (fast_enabled() && h.ndim() == 3 && h.shape(0) == 1 && h.shape(1) >= min_rows && h.shape(1) <= 8 &&
      cfg_.logit_cap > 0 && unembed_.affine() && unembed_.bits == 4)
    return fast_head(h, unembed_, cfg_.vocab, cfg_.logit_cap);
  auto x = f32(mx::astype(h, unembed_.dtype()));
  auto logits = linear(x, unembed_);
  logits = sl(logits, -1, 0, cfg_.vocab);
  if (cfg_.logit_cap > 0) {
    auto cap = mx::array(cfg_.logit_cap);
    logits = mx::multiply(mx::tanh(mx::divide(logits, cap)), cap);
  }
  return logits;
}

}  // namespace inkling
