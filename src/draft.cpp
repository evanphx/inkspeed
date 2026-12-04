#include "draft.h"

#include "gputime.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace inkling {


static mx::array f32(const mx::array& a) { return mx::astype(a, mx::float32); }
static mx::array lin(const mx::array& x, const mx::array& w) { return mx::matmul(x, mx::transpose(w)); }

// The blocks' linears: 8-bit weights through the matrix-unit product (MLX's quantized_matmul is
// slower than its bf16 matmul at 8 rows), 8 rows at a time for longer inputs (prompts).
static mx::array dlin(const mx::array& x, const Drafter::BlockRef& b, const std::string& k) {
  const auto* p = b.P(k);
  if (!p) return linear(x, b.L(k));
  int K = x.shape(-1), rows = static_cast<int>(x.size() / K);
  if (rows <= 8) return mma_matmul(x, *p, x.dtype());
  auto x2 = mx::reshape(x, {rows, K});
  std::vector<mx::array> parts;
  for (int r = 0; r < rows; r += 8)
    parts.push_back(mma_matmul(mx::slice(x2, {r, 0}, {std::min(rows, r + 8), K}), *p, x.dtype()));
  auto shape = x.shape();
  shape.back() = p->N;
  return mx::reshape(mx::concatenate(parts, 0), shape);
}

Drafter::Drafter(std::unordered_map<std::string, mx::array> w, const json& mc, const Model& target)
    : target_(target) {
  auto take = [&](const std::string& k) {
    auto it = w.find(k);
    if (it == w.end()) throw std::runtime_error("missing draft tensor: " + k);
    auto a = it->second;
    w.erase(it);
    return a;
  };
  auto fuse = take("fuse_weight");
  blend_ = mx::astype(mx::softmax(f32(fuse), -1), fuse.dtype());
  mask_ = take("mask_embed");
  output_norm_ = take("norm.weight");
  width_ = mc["block_size"];
  rank_ = mc["markov_rank"];
  head_dim_ = mc["head_dim"];
  window_ = mc["sliding_window_size"];
  eps_ = mc["rms_norm_eps"];
  rope_theta_ = mc["rope_theta"];
  auto local = mc["local_layer_ids"].get<std::vector<int>>();
  int n = mc["num_hidden_layers"];
  for (int i = 0; i < n; ++i) {
    Block b;
    auto stem = "layers." + std::to_string(i) + ".";
    for (auto it = w.begin(); it != w.end();) {
      if (it->first.rfind(stem, 0) == 0) {
        auto k = it->first.substr(stem.size());
        // context projections carry their suffix after 'proj' on disk
        if (k == "self_attn.k_proj_ctx.weight") k = "self_attn.k_ctx_proj.weight";
        if (k == "self_attn.v_proj_ctx.weight") k = "self_attn.v_ctx_proj.weight";
        b.w.emplace(k, it->second);
        it = w.erase(it);
      } else {
        ++it;
      }
    }
    b.sliding = std::find(local.begin(), local.end(), i) != local.end();
    blocks_.push_back(std::move(b));
  }
  for (auto it = w.begin(); it != w.end();) {
    if (it->first.rfind("markov_head.", 0) == 0) {
      markov_.emplace(it->first.substr(12), it->second);
      it = w.erase(it);
    } else {
      ++it;
    }
  }
  if (!w.empty()) throw std::runtime_error("unknown draft tensor: " + w.begin()->first);

  // The blocks' linear layers are bf16 on disk (~495 MB read a round). Drafts only steer
  // acceptance (the target verifies every guess), so they may be quantized:
  // INKSPEED_DRAFT_BITS=8 (default), 4, or 16 (bf16).
  static int dbits = std::getenv("INKSPEED_DRAFT_BITS") ? std::atoi(std::getenv("INKSPEED_DRAFT_BITS")) : 8;
  for (auto& b : blocks_)
    for (auto& [k, a] : b.w) {
      if (k.size() < 11 || k.compare(k.size() - 11, 11, "proj.weight") != 0) continue;
      Weight W;
      if (dbits == 4 || dbits == 8) {
        auto q = mx::quantize(a, 64, dbits);
        W.w = q[0], W.scales = q[1], W.biases = q[2], W.bits = dbits, W.group_size = 64;
      } else {
        W.w = a;
      }
      b.lw.emplace(k, W);
      static bool mma = !(std::getenv("INKSPEED_DRAFT_MMA") && std::string(std::getenv("INKSPEED_DRAFT_MMA")) == "0");
      if (mma && dbits == 8 && a.shape(0) % 8 == 0 && a.shape(1) % 64 == 0) {
        mx::eval(W.w, *W.scales, *W.biases);
        b.mw.emplace(k, mma_pack(W));
        b.lw.erase(k);  // the packed copy serves every row count
      }
    }
  // Materialize (see Model: lazy loads must not leak into compiled graphs) and fold the head.
  std::vector<mx::array> all{blend_, mask_, output_norm_};
  for (auto& b : blocks_) {
    for (auto& [k, W] : b.lw) {
      all.push_back(W.w);
      if (W.affine()) all.push_back(*W.scales), all.push_back(*W.biases);
    }
    for (auto& [k, m] : b.mw) all.insert(all.end(), {m.q, m.sb});
    for (auto it = b.w.begin(); it != b.w.end();) {  // quantized / packed originals are not kept
      bool q = (b.lw.count(it->first) && b.lw.at(it->first).affine()) || b.mw.count(it->first);
      if (q) it = b.w.erase(it);
      else all.push_back(it->second), ++it;
    }
  }
  for (auto& [k, a] : markov_) all.push_back(a);
  mx::eval(all);
  build_fold();
}

// folded = unembed_rows(f32) @ [hidden_out.weight | hidden_out.bias]  -> [vocab, rank + 1] bf16
void Drafter::build_fold() {
  auto& W = target_.unembed();
  auto hw = markov_.at("hidden_out.weight"), hb = markov_.at("hidden_out.bias");
  auto projection = f32(mx::concatenate({hw, mx::expand_dims(hb, 1)}, 1));
  int vocab = target_.config().vocab;
  std::vector<mx::array> tiles;
  for (int first = 0; first < vocab; first += 4096) {
    int end = std::min(first + 4096, vocab);
    auto rows = mx::dequantize(mx::slice(W.w, {first, 0}, {end, W.w.shape(1)}),
                               mx::slice(*W.scales, {first, 0}, {end, W.scales->shape(1)}),
                               mx::slice(*W.biases, {first, 0}, {end, W.biases->shape(1)}),
                               W.group_size, W.bits);
    auto tile = mx::astype(mx::matmul(f32(rows), projection), hw.dtype());
    mx::eval(tile);
    tiles.push_back(tile);
  }
  folded_ = mx::concatenate(tiles, 0);
  mx::eval(folded_);
  // The Markov pass reads this table once per guess (~103 MB bf16). Drafts only steer
  // acceptance (the target checks every guess), so it may be stored with fewer bits.
  int V = folded_.shape(0), r = rank_;
  static int bits = std::getenv("INKSPEED_FOLD_BITS") ? std::atoi(std::getenv("INKSPEED_FOLD_BITS")) : 8;
  auto mat = mx::slice(folded_, {0, 0}, {V, r});
  fold_b_ = mx::reshape(mx::slice(folded_, {0, r}, {V, r + 1}), {V});
  if (bits == 4 || bits == 8) {
    auto q = mx::quantize(mat, 64, bits);
    fold_q_.w = q[0], fold_q_.scales = q[1], fold_q_.biases = q[2];
    fold_q_.bits = bits, fold_q_.group_size = 64;
    mx::eval(fold_q_.w, *fold_q_.scales, *fold_q_.biases, fold_b_);
  } else {
    fold_q_.w = mx::contiguous(mat);
    mx::eval(fold_q_.w, fold_b_);
  }
  folded_ = mx::array(0.0f);  // (only its copies above are used)
}

DraftCache Drafter::make_cache() const {
  DraftCache c;
  for (auto& b : blocks_) {
    KVState kv;
    kv.sliding = b.sliding;
    kv.window = window_;
    c.blocks.push_back(kv);
  }
  return c;
}

mx::array Drafter::mix(const std::vector<mx::array>& features, int row, const mx::array& weight) const {
  if (row < 0) row += blend_.shape(0);
  auto dtype = features[0].dtype();
  mx::array mixed = mx::array(0.0f);
  for (size_t i = 0; i < features.size(); ++i) {
    auto term = mx::multiply(f32(features[i]),
                             f32(mx::slice(blend_, {row, (int)i}, {row + 1, (int)i + 1})));
    mixed = i == 0 ? term : mx::add(mixed, term);
  }
  return mx::astype(mx::fast::rms_norm(mx::reshape(mixed, features[0].shape()), weight, eps_), dtype);
}

mx::array Drafter::heads(const Block& b, const mx::array& x, const std::string& name) const {
  auto p = dlin(x, b, "self_attn." + name + "_proj.weight");
  return mx::transpose(mx::reshape(p, {x.shape(0), x.shape(1), -1, head_dim_}), {0, 2, 1, 3});
}

mx::array Drafter::rotate(const mx::array& x, int pos) const {
  return mx::fast::rope(x, head_dim_, false, rope_theta_, 1.0f, pos);
}

void Drafter::observe(const std::vector<mx::array>& captures, DraftCache& cache) const {
  for (size_t row = 0; row < blocks_.size(); ++row) {
    auto& b = blocks_[row];
    auto& entry = cache.blocks[row];
    auto features = mix(captures, (int)row, b["dflare_norm.weight"]);
    int pos = entry.offset;
    if (b.sliding && features.shape(1) > window_) {
      int skip = features.shape(1) - window_;
      pos += skip;
      entry.offset += skip;
      features = mx::slice(features, {0, skip, 0}, features.shape());
    }
    auto keys = mx::fast::rms_norm(heads(b, features, "k_ctx"), b["self_attn.k_norm_ctx.weight"], eps_);
    keys = rotate(keys, pos);
    auto values = heads(b, features, "v_ctx");
    entry.update(keys, values);
  }
  std::vector<mx::array> last;
  for (auto& h : captures) {
    int t = h.shape(1);
    last.push_back(mx::slice(h, {0, t - 1, 0}, {h.shape(0), t, h.shape(2)}));
  }
  cache.markov_ctx = mix(last, -1, markov_.at("dflare_norm.weight"));
}

void Drafter::observe_pending(const std::vector<mx::array>& captures, DraftCache& cache,
                              const mx::array& kept) const {
  int W = captures[0].shape(1);
  cache.len_before.clear();
  for (size_t row = 0; row < blocks_.size(); ++row) {
    auto& b = blocks_[row];
    auto& entry = cache.blocks[row];
    auto features = mix(captures, (int)row, b["dflare_norm.weight"]);
    auto keys = mx::fast::rms_norm(heads(b, features, "k_ctx"), b["self_attn.k_norm_ctx.weight"], eps_);
    keys = rotate(keys, entry.offset);
    cache.len_before.push_back(entry.len);
    entry.append(keys, heads(b, features, "v_ctx"));
  }
  cache.pending = W;
  cache.kept = kept;
  auto idx = mx::reshape(mx::subtract(kept, mx::array(1, mx::int32)), {1});
  std::vector<mx::array> last;
  for (auto& h : captures) last.push_back(mx::take(h, idx, 1));
  cache.markov_ctx = mix(last, -1, markov_.at("dflare_norm.weight"));
}

void Drafter::settle(DraftCache& cache, int kept) const {
  for (auto& entry : cache.blocks) entry.trim(cache.pending - kept);
  cache.pending = 0;
  cache.kept.reset();
}

std::pair<mx::array, mx::array> Drafter::block_forward(const Block& b, const mx::array& hidden,
                                                       const std::optional<mx::array>& residual,
                                                       KVState& entry, const DraftCache& cache,
                                                       size_t row) const {
  auto dtype = hidden.dtype();
  auto summed = residual ? mx::add(f32(hidden), f32(*residual)) : hidden;
  // attend: block rows see the committed context (last window rows) plus each other, unmasked
  auto x = mx::astype(mx::fast::rms_norm(summed, b["input_layernorm.weight"], eps_), dtype);
  // committed context: the last `window` rows (sliding) or every row (global) of the buffer
  bool pend = cache.pending > 0;
  int from = entry.sliding ? std::max(0, entry.len - window_) : 0;
  std::optional<mx::array> mask, pos;
  if (pend) {
    // rows [lb, len) are this round's verify rows; only [lb, lb + kept) count, and a sliding
    // block reads the last `window` of the counted ones
    int lb = cache.len_before[row];
    from = entry.sliding ? std::max(0, lb + 1 - window_) : 0;
    auto hi = mx::add(mx::array(lb, mx::int32), *cache.kept);
    auto id = mx::arange(from, entry.len + x.shape(1), mx::int32);
    auto own = mx::greater_equal(id, mx::array(entry.len, mx::int32));  // the block's own rows
    auto valid = mx::less(id, hi);
    if (entry.sliding)
      valid = mx::logical_and(valid, mx::greater_equal(id, mx::subtract(hi, mx::array(window_, mx::int32))));
    mask = mx::reshape(mx::logical_or(own, valid), {1, 1, 1, -1});
    pos = mx::add(mx::array(entry.offset - cache.pending, mx::int32), *cache.kept);
  }
  auto key = mx::slice(*entry.k, {0, 0, from, 0}, {1, entry.k->shape(1), entry.len, head_dim_});
  auto value = mx::slice(*entry.v, {0, 0, from, 0}, {1, entry.v->shape(1), entry.len, head_dim_});
  auto rot = [&](const mx::array& t) {
    return pend ? mx::fast::rope(t, head_dim_, false, rope_theta_, 1.0f, *pos) : rotate(t, entry.offset);
  };
  auto q = rot(mx::fast::rms_norm(heads(b, x, "q"), b["self_attn.q_norm.weight"], eps_));
  auto k = rot(mx::fast::rms_norm(heads(b, x, "k"), b["self_attn.k_norm.weight"], eps_));
  auto out = mx::fast::scaled_dot_product_attention(
      q, mx::concatenate({key, k}, 2), mx::concatenate({value, heads(b, x, "v")}, 2),
      std::pow(static_cast<float>(head_dim_), -0.5f), pend ? "array" : "", mask);
  auto attn = dlin(mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {x.shape(0), x.shape(1), -1}),
                   b, "self_attn.o_proj.weight");
  summed = mx::add(f32(mx::astype(summed, dtype)), f32(attn));
  auto h = mx::astype(mx::fast::rms_norm(summed, b["post_attention_layernorm.weight"], eps_), dtype);
  auto gate = f32(dlin(h, b, "mlp.gate_proj.weight"));
  auto up = f32(dlin(h, b, "mlp.up_proj.weight"));
  auto silu = mx::multiply(gate, mx::sigmoid(gate));
  auto mlp = dlin(mx::astype(mx::multiply(silu, up), dtype), b, "mlp.down_proj.weight");
  return {mlp, mx::astype(summed, dtype)};
}

mx::array Drafter::propose(const mx::array& anchor, DraftCache& cache, int count,
                           std::vector<mx::array>* scores_out) const {
  if (count < 1 || count >= width_) throw std::runtime_error("draft count exceeds trained block");
  auto embed = target_.embed(mx::reshape(anchor, {1, 1}));
  auto dtype = embed.dtype();
  int D = embed.shape(-1);
  auto masks = mx::broadcast_to(mask_, {1, width_ - 1, D});
  auto h = mx::concatenate({embed, masks}, 1);
  std::optional<mx::array> residual;
  for (size_t i = 0; i < blocks_.size(); ++i) {
    auto [nh, nr] = block_forward(blocks_[i], h, residual, cache.blocks[i], cache, i);
    h = nh;
    residual = nr;
  }
  h = mx::astype(mx::fast::rms_norm(mx::add(f32(h), f32(*residual)), output_norm_, eps_), dtype);
  h = gputime::mark(mx::slice(h, {0, 1, 0}, {1, count + 1, D}), "d1.blocks");
  auto base = gputime::mark(mx::slice(linear(h, target_.unembed()), {0, 0, 0},
                                      {1, count, target_.config().vocab}),
                            "d2.base_head");

  auto weights = f32(markov_.at("rnn_proj.weight"));  // [3r, 2r + 2D]
  int r = rank_;
  auto inputs = mx::concatenate({h, mx::broadcast_to(*cache.markov_ctx, h.shape())}, -1);
  auto conditioned = mx::add(lin(f32(inputs), mx::slice(weights, {0, 2 * r}, weights.shape())),
                             f32(markov_.at("rnn_proj.bias")));
  auto w_state = mx::slice(weights, {0, 0}, {weights.shape(0), 2 * r});
  auto state = mx::zeros({1, r}, dtype);
  auto prev = mx::reshape(anchor, {1});
  std::vector<mx::array> guesses;
  for (int i = 0; i < count; ++i) {
    auto in = mx::concatenate({state, mx::take(markov_.at("markov_w1.weight"), prev, 0)}, -1);
    auto cond_i = mx::reshape(mx::slice(conditioned, {0, i, 0}, {1, i + 1, 3 * r}), {1, 3 * r});
    auto update = mx::astype(mx::add(lin(f32(in), w_state), cond_i), dtype);
    auto parts = mx::split(update, 3, -1);
    auto gate = mx::astype(mx::sigmoid(f32(parts[0])), dtype);
    state = mx::add(mx::multiply(gate, state),
                    mx::multiply(mx::subtract(mx::array(1.0f, dtype), gate),
                                 mx::astype(mx::tanh(f32(parts[1])), dtype)));
    auto signal = mx::astype(mx::tanh(f32(parts[2])), dtype);
    auto bias = fold_q_.affine() ? mx::add(linear(signal, fold_q_), fold_b_)
                                 : mx::addmm(fold_b_, signal, mx::transpose(fold_q_.w));
    auto scores = mx::add(mx::reshape(mx::slice(base, {0, i, 0}, {1, i + 1, base.shape(2)}),
                                      {1, base.shape(2)}),
                          bias);
    if (scores_out) scores_out->push_back(scores);
    prev = mx::astype(mx::argmax(scores, -1), mx::int32);
    guesses.push_back(prev);
  }
  return gputime::mark(mx::concatenate(guesses, 0), "d3.markov");
}

}  // namespace inkling
