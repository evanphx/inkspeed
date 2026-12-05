// DFlash 2 drafting for Qwen4-35B-A3B: a 5-layer block-diffusion draft model
// (RadixArk/Qwen4-35B-A3B-Dflash2) that proposes a whole block of tokens in one forward pass,
// for the target to verify in one more. Ported from z-lab/dflash's MLX model (MIT):
// DFlash2DraftModel, GroupedDynamicCausalConv and CandidateSelector.
//
// The draft reads the target's hidden state at five layers (the mixed input of the attention
// block after each, see Model::set_taps), projects it to its own width, and attends to it as
// context over a sliding window. Its input is the block [anchor, mask x 7]; its outputs at the
// mask positions go through the target's lm_head, and the selector picks a path through each
// position's top 16 candidates, scoring each step by its predecessor.
//
// See docs/qwen4.md.
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "mlx/mlx.h"

namespace inkling::qwen4 {

namespace mx = mlx::core;
class Model;

class Draft {
 public:
  // dir holds the draft's config.json and model.safetensors.
  explicit Draft(const std::string& dir);
  const std::vector<int>& target_layers() const { return target_layers_; }
  int block() const { return block_; }
  int context() const { return ctx_pos_; }
  void reset();
  // Add the target's tapped rows [1, S, taps * hidden] for the next S positions.
  void add_context(const mx::array& taps);
  // Skip n positions (the draft won't attend to them: they're older than its window).
  void skip(int n) { ctx_pos_ += n; }
  int window() const { return window_ - 1; }
  // The context arrays, to evaluate with the target's.
  void state(std::vector<mx::array>& out) const;

  struct Proposal {
    mx::array tokens;  // [block-1] int32
    // Sampled: each position's candidates [block-1, top_k] and the draft's probabilities over
    // them [block-1, top_k] (for rejection sampling).
    std::optional<mx::array> cands, q;
  };
  // Propose block-1 tokens after `anchor` ([1] int32), the token at position context().
  Proposal propose(const Model& target, const mx::array& anchor, float temp) const;

 private:
  using Fn = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
  mx::array w(const std::string& name) const;
  std::vector<mx::array> context_fn(const std::vector<mx::array>& in) const;
  std::vector<mx::array> propose_fn(const std::vector<mx::array>& in, float temp) const;

  std::unordered_map<std::string, mx::array> w_;
  std::vector<std::string> names_;  // the weights, in the order the functions take them
  int hidden_ = 2048, layers_ = 5, heads_ = 16, kv_heads_ = 2, head_dim_ = 128;
  int block_ = 8, window_ = 2048, mask_id_ = 0;
  int conv_k_ = 2, conv_group_ = 16, rank_ = 256, top_k_ = 16;
  float eps_ = 1e-6f, rope_theta_ = 1e7f;
  std::vector<int> target_layers_;
  // The context: per layer, keys and values [1, kv_heads, window - 1, head_dim] in a ring
  // (slot = position % (window - 1); keys are rotated to their positions, so the order doesn't
  // matter), and each slot's position (far negative when empty).
  std::vector<mx::array> k_, v_;
  mx::array kpos_ = mx::array(0);
  int ctx_pos_ = 0;
  mutable std::optional<Fn> compiled_propose_;
  mutable std::unordered_map<int, Fn> compiled_context_;
};

}  // namespace inkling::qwen4
