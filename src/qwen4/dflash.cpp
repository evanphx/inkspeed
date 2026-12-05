// Ported from z-lab/dflash (dflash/model_mlx.py), under its license:
//
//   MIT License
//
//   Copyright (c) 2026 Z Lab
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
#include "qwen4/dflash.h"

#include <cmath>
#include <fstream>
#include <stdexcept>

#include "mlx/fast.h"
#include "nlohmann/json.hpp"
#include "qwen4/model.h"

namespace inkling::qwen4 {

using json = nlohmann::json;

namespace {

// The weights a function was given, by name.
struct Weights {
  const std::vector<std::string>& names;
  const std::vector<mx::array>& in;
  size_t at;
  mx::array operator()(const std::string& name) const {
    for (size_t i = 0; i < names.size(); ++i)
      if (names[i] == name) return in[at + i];
    throw std::runtime_error("dflash: missing tensor " + name);
  }
};

}  // namespace

Draft::Draft(const std::string& dir) {
  std::ifstream f(dir + "/config.json");
  if (!f) throw std::runtime_error("dflash: no config.json in " + dir);
  auto c = json::parse(f);
  auto& d = c.at("dflash_config");
  hidden_ = c.at("hidden_size");
  layers_ = c.at("num_hidden_layers");
  heads_ = c.at("num_attention_heads");
  kv_heads_ = c.at("num_key_value_heads");
  head_dim_ = c.at("head_dim");
  eps_ = c.at("rms_norm_eps");
  rope_theta_ = c.value("rope_theta", 1e7f);
  window_ = c.value("sliding_window", 2048);
  block_ = d.value("block_size", 8);
  mask_id_ = d.at("mask_token_id");
  conv_k_ = d.at("conv_kernel_size");
  conv_group_ = d.at("conv_group_size");
  rank_ = d.at("selector_rank");
  top_k_ = d.at("selector_top_k");
  target_layers_ = d.at("target_layer_ids").get<std::vector<int>>();
  for (auto& t : c.at("layer_types"))
    if (t != "sliding_attention") throw std::runtime_error("dflash: only sliding-window layers");
  if (!c.value("is_causal", true)) throw std::runtime_error("dflash: only causal drafts");
  if (d.contains("final_logit_softcapping") && !d["final_logit_softcapping"].is_null())
    throw std::runtime_error("dflash: logit softcapping isn't supported");
  if (d.value("output_multiplier", 1.0) != 1.0 || d.value("input_embedding_scale", 1.0) != 1.0)
    throw std::runtime_error("dflash: embedding or output scales aren't supported");
  auto [arrays, meta] = mx::load_safetensors(dir + "/model.safetensors");
  std::vector<mx::array> all;
  for (auto& [k, a] : arrays) {
    w_.insert_or_assign(k, a);
    names_.push_back(k);
    all.push_back(a);
  }
  mx::eval(all);
  reset();
}

void Draft::reset() {
  int W = window_ - 1;
  k_.assign(layers_, mx::zeros({1, kv_heads_, W, head_dim_}, mx::bfloat16));
  v_.assign(layers_, mx::zeros({1, kv_heads_, W, head_dim_}, mx::bfloat16));
  kpos_ = mx::full({W}, -(1 << 24), mx::int32);
  std::vector<mx::array> e(k_);
  e.insert(e.end(), v_.begin(), v_.end());
  e.push_back(kpos_);
  mx::eval(e);
  ctx_pos_ = 0;
}

mx::array Draft::w(const std::string& name) const {
  auto it = w_.find(name);
  if (it == w_.end()) throw std::runtime_error("dflash: missing tensor " + name);
  return it->second;
}

void Draft::state(std::vector<mx::array>& out) const {
  out.insert(out.end(), k_.begin(), k_.end());
  out.insert(out.end(), v_.begin(), v_.end());
  out.push_back(kpos_);
}

// [taps [1,S,taps*hidden], first position (int32 scalar), weights...] -> [keys x layers,
// values x layers], each [1, kv_heads, S, head_dim].
std::vector<mx::array> Draft::context_fn(const std::vector<mx::array>& in) const {
  Weights W{names_, in, 2};
  auto lin = [&](const mx::array& x, const std::string& n) {
    return mx::matmul(x, mx::transpose(W(n + ".weight")));
  };
  auto norm = [&](const mx::array& x, const std::string& n) {
    return mx::fast::rms_norm(x, W(n + ".weight"), eps_);
  };
  int S = in[0].shape(1);
  auto ctx = norm(lin(mx::astype(in[0], mx::bfloat16), "fc"), "hidden_norm");
  std::vector<mx::array> ks, vs;
  for (int l = 0; l < layers_; ++l) {
    std::string p = "layers." + std::to_string(l) + ".self_attn.";
    auto k = mx::reshape(lin(ctx, p + "k_proj"), {1, S, kv_heads_, head_dim_});
    k = mx::transpose(norm(k, p + "k_norm"), {0, 2, 1, 3});
    ks.push_back(mx::fast::rope(k, head_dim_, false, rope_theta_, 1.0f, in[1]));
    vs.push_back(mx::transpose(mx::reshape(lin(ctx, p + "v_proj"), {1, S, kv_heads_, head_dim_}),
                               {0, 2, 1, 3}));
  }
  ks.insert(ks.end(), vs.begin(), vs.end());
  return ks;
}

void Draft::add_context(const mx::array& taps) {
  int S = taps.shape(1), W = window_ - 1;
  auto t = taps;
  if (S > W) {  // only the last window - 1 positions are ever attended to
    t = mx::slice(taps, {0, S - W, 0}, {1, S, taps.shape(2)});
    ctx_pos_ += S - W;
    S = W;
  }
  std::vector<mx::array> in{t, mx::array(ctx_pos_, mx::int32)};
  for (auto& n : names_) in.push_back(w_.at(n));
  std::vector<mx::array> kv;
  if (S <= block_) {
    auto it = compiled_context_.find(S);
    if (it == compiled_context_.end())
      it = compiled_context_.emplace(S, mx::compile([this](const std::vector<mx::array>& in) {
             return context_fn(in);
           })).first;
    kv = it->second(in);
  } else {
    kv = context_fn(in);
  }
  // Into the ring, in at most two runs of slots.
  for (int done = 0; done < S;) {
    int slot = (ctx_pos_ + done) % W, n = std::min(S - done, W - slot);
    for (int l = 0; l < layers_; ++l) {
      auto part = [&](const mx::array& a) {
        return mx::slice(a, {0, 0, done, 0}, {1, kv_heads_, done + n, head_dim_});
      };
      k_[l] = mx::slice_update(k_[l], part(kv[l]), {0, 0, slot, 0}, {1, kv_heads_, slot + n, head_dim_});
      v_[l] = mx::slice_update(v_[l], part(kv[layers_ + l]), {0, 0, slot, 0},
                               {1, kv_heads_, slot + n, head_dim_});
    }
    kpos_ = mx::slice_update(kpos_, mx::arange(ctx_pos_ + done, ctx_pos_ + done + n, mx::int32),
                             {slot}, {slot + n});
    done += n;
  }
  ctx_pos_ += S;
}

// [embedded block [1,L,hidden], its first position (int32 scalar), slot positions [W],
// keys x layers, values x layers, anchor [1], lm_head (w, s, b), weights...] ->
// greedy: [tokens [L-1]]; sampled: [tokens, candidates [L-1,k], probabilities [L-1,k]].
std::vector<mx::array> Draft::propose_fn(const std::vector<mx::array>& in, float temp) const {
  size_t at_k = 3, at_v = 3 + layers_, at_anchor = 3 + 2 * layers_;
  Weights W{names_, in, at_anchor + 4};
  auto lin = [&](const mx::array& x, const std::string& n) {
    return mx::matmul(x, mx::transpose(W(n + ".weight")));
  };
  auto norm = [&](const mx::array& x, const std::string& n) {
    return mx::fast::rms_norm(x, W(n + ".weight"), eps_);
  };
  int L = block_, G = hidden_ / conv_group_, Wn = in[2].shape(0);
  // z-lab's _grouped_dynamic_convolve: a causal convolution along the block, per group of
  // conv_group_ channels, with a fixed kernel (base [K, hidden]) plus a per-row one (dyn
  // [1, L, K, groups]).
  auto convolve = [&](const mx::array& h, const mx::array& dyn, const mx::array& base) {
    auto blocks = mx::reshape(h, {1, L, G, conv_group_});
    auto dy = mx::reshape(dyn, {1, L, conv_k_, G, 1});
    std::optional<mx::array> out;
    for (int o = 0; o < conv_k_; ++o) {
      auto vals = blocks;
      if (o > 0)
        vals = mx::concatenate({mx::zeros({1, o, G, conv_group_}, blocks.dtype()),
                                mx::slice(blocks, {0, 0, 0, 0}, {1, L - o, G, conv_group_})}, 1);
      auto kern = mx::astype(mx::reshape(mx::take(base, o, 0), {1, 1, G, conv_group_}), h.dtype());
      auto term = mx::add(mx::multiply(kern, vals), mx::multiply(mx::take(dy, o, 2), vals));
      out = out ? mx::add(*out, term) : term;
    }
    return mx::reshape(*out, h.shape());
  };
  auto prepare = [&](const std::string& p, const mx::array& h) {
    auto dyn = mx::reshape(lin(h, p + ".kernel_projection"), {1, L, 2, conv_k_, G});
    auto base = W(p + ".base_kernel");  // [2, K, hidden]
    return std::make_pair(convolve(h, mx::take(dyn, 0, 2), mx::take(base, 0, 0)), mx::take(dyn, 1, 2));
  };
  auto finish = [&](const std::string& p, const mx::array& h, const mx::array& dyn) {
    return convolve(h, dyn, mx::take(W(p + ".base_kernel"), 1, 0));
  };

  auto h = in[0];
  auto q0 = in[1];
  // Context keys within the window of each query (empty slots are far away), then the block's
  // own keys causally.
  auto qpos = mx::reshape(mx::add(q0, mx::arange(L, mx::int32)), {L, 1});
  auto ctx_ok = mx::less(mx::subtract(qpos, mx::reshape(in[2], {1, Wn})), mx::array(window_));
  auto r = mx::arange(L, mx::int32);
  auto blk_ok = mx::less_equal(mx::reshape(r, {1, L}), mx::reshape(r, {L, 1}));
  auto mask = mx::concatenate({ctx_ok, blk_ok}, 1);
  float scale = 1.0f / std::sqrt(float(head_dim_));
  for (int l = 0; l < layers_; ++l) {
    std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.";
    auto [x, dyn] = prepare(p + "attention_conv", norm(h, p + "input_layernorm"));
    auto q = mx::reshape(lin(x, a + "q_proj"), {1, L, heads_, head_dim_});
    q = mx::fast::rope(mx::transpose(norm(q, a + "q_norm"), {0, 2, 1, 3}), head_dim_, false,
                       rope_theta_, 1.0f, q0);
    auto k = mx::reshape(lin(x, a + "k_proj"), {1, L, kv_heads_, head_dim_});
    k = mx::fast::rope(mx::transpose(norm(k, a + "k_norm"), {0, 2, 1, 3}), head_dim_, false,
                       rope_theta_, 1.0f, q0);
    auto v = mx::transpose(mx::reshape(lin(x, a + "v_proj"), {1, L, kv_heads_, head_dim_}),
                           {0, 2, 1, 3});
    auto keys = mx::concatenate({in[at_k + l], k}, 2);
    auto vals = mx::concatenate({in[at_v + l], v}, 2);
    auto o = mx::fast::scaled_dot_product_attention(q, keys, vals, scale, "array", mask);
    o = lin(mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, L, heads_ * head_dim_}), a + "o_proj");
    h = mx::add(h, finish(p + "attention_conv", o, dyn));
    auto [x2, dyn2] = prepare(p + "mlp_conv", norm(h, p + "post_attention_layernorm"));
    auto m = p + "mlp.";
    auto g = lin(x2, m + "gate_proj");
    auto mid = mx::multiply(mx::multiply(g, mx::sigmoid(g)), lin(x2, m + "up_proj"));
    h = mx::add(h, finish(p + "mlp_conv", lin(mid, m + "down_proj"), dyn2));
  }
  // The mask positions' outputs, the target's lm_head, and the selector.
  auto rows = norm(mx::slice(h, {0, 1, 0}, {1, L, hidden_}), "norm");  // [1, L-1, hidden]
  auto logits = mx::quantized_matmul(rows, in[at_anchor + 1], in[at_anchor + 2], in[at_anchor + 3],
                                     true, 64, 4, "affine");
  logits = mx::astype(mx::squeeze(logits, 0), mx::float32);  // [L-1, V]
  int V = logits.shape(1);
  auto cands = mx::slice(mx::argpartition(logits, V - top_k_, -1), {0, V - top_k_}, {L - 1, V});
  auto unary = mx::take_along_axis(logits, cands, -1);
  auto hp = mx::astype(mx::squeeze(lin(rows, "candidate_selector.hidden_projection"), 0),
                       mx::float32);  // [L-1, rank]
  auto pred_cb = W("candidate_selector.predecessor_codebook");
  auto succ_cb = W("candidate_selector.successor_codebook");
  auto pred = in[at_anchor];
  std::vector<mx::array> path, qs;
  for (int i = 0; i < L - 1; ++i) {
    auto c = mx::take(cands, i, 0);                                      // [k]
    auto pc = mx::astype(mx::take(pred_cb, pred, 0), mx::float32);      // [1, rank]
    auto query = mx::multiply(pc, mx::reshape(mx::take(hp, i, 0), {1, rank_}));
    auto succ = mx::astype(mx::take(succ_cb, c, 0), mx::float32);      // [k, rank]
    auto scores = mx::add(mx::take(unary, i, 0),
                          mx::reshape(mx::matmul(succ, mx::transpose(query)), {top_k_}));
    mx::array sel = mx::array(0);
    if (temp > 0) {
      auto q = mx::softmax(mx::multiply(scores, mx::array(1.0f / temp)), -1);
      sel = mx::random::categorical(mx::log(q), -1);
      qs.push_back(q);
    } else {
      sel = mx::argmax(scores, -1);
    }
    pred = mx::reshape(mx::take(c, mx::reshape(sel, {1}), 0), {1});
    path.push_back(pred);
  }
  std::vector<mx::array> out{mx::astype(mx::concatenate(path), mx::int32)};
  if (temp > 0) {
    out.push_back(cands);
    out.push_back(mx::stack(qs));
  }
  return out;
}

Draft::Proposal Draft::propose(const Model& target, const mx::array& anchor, float temp) const {
  int L = block_;
  auto a = mx::reshape(mx::astype(anchor, mx::int32), {1});
  auto ids = mx::concatenate({a, mx::full({L - 1}, mask_id_, mx::int32)});
  std::vector<mx::array> in{mx::astype(target.embed(ids), mx::bfloat16),
                            mx::array(ctx_pos_, mx::int32), kpos_};
  in.insert(in.end(), k_.begin(), k_.end());
  in.insert(in.end(), v_.begin(), v_.end());
  in.push_back(a);
  auto head = target.lm_head_weights();
  in.insert(in.end(), head.begin(), head.end());
  for (auto& n : names_) in.push_back(w_.at(n));
  if (temp > 0) {  // (sampling inside a compiled function would fix its random key)
    auto o = propose_fn(in, temp);
    return {o[0], o[1], o[2]};
  }
  if (!compiled_propose_)
    compiled_propose_ = mx::compile([this](const std::vector<mx::array>& in) { return propose_fn(in, 0); });
  return {(*compiled_propose_)(in)[0], std::nullopt, std::nullopt};
}

}  // namespace inkling::qwen4
