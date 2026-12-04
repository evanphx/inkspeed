// DSpark block drafter (MTPLX `mtplx/models/inkling/draft.py`): three small transformer blocks
// attend to committed target features, and a Markov RNN head refines a chain of guesses.
#pragma once
#include <vector>

#include "model.h"
#include "weights.h"

namespace inkling {

struct DraftCache {
  std::vector<KVState> blocks;          // one per draft block
  std::optional<mx::array> markov_ctx;  // mixed feature of the last committed row [1, 1, D]
  // Pipelined rounds (observe_pending): every verify row appended before the accepted count is
  // known on the CPU; `kept` (int32 scalar, on the GPU) says how many of them count.
  int pending = 0;
  std::vector<int> len_before;
  std::optional<mx::array> kept;
};

class Drafter {
 public:
  Drafter(std::unordered_map<std::string, mx::array> weights, const json& mtp_config,
          const Model& target);
  DraftCache make_cache() const;
  // Feed committed target captures (one [1, T, D] per capture visit).
  void observe(const std::vector<mx::array>& captures, DraftCache& cache) const;
  // Up to block_size-1 greedy guesses following `anchor` ([count] int32, lazy).
  // scores_out: each guess's full-vocabulary scores [1, V] (diagnostics)
  mx::array propose(const mx::array& anchor, DraftCache& cache, int count,
                    std::vector<mx::array>* scores_out = nullptr) const;
  // Pipelined: observe all verify rows now, with the accepted row count `kept` still on the GPU
  // (propose then masks the rest), and drop the extra rows once the CPU knows it (settle).
  void observe_pending(const std::vector<mx::array>& captures, DraftCache& cache,
                       const mx::array& kept) const;
  void settle(DraftCache& cache, int kept) const;
  int block_size() const { return width_; }

 public:
  struct Block {
    std::unordered_map<std::string, mx::array> w;
    bool sliding;
    std::unordered_map<std::string, Weight> lw;  // linear layers (INKSPEED_DRAFT_BITS)
    std::unordered_map<std::string, MmaWeight> mw;  // the same, packed for mma_matmul (8-bit)
    const mx::array& operator[](const std::string& k) const { return w.at(k); }
    const Weight& L(const std::string& k) const { return lw.at(k); }
    const MmaWeight* P(const std::string& k) const { auto it = mw.find(k); return it == mw.end() ? nullptr : &it->second; }
  };  using BlockRef = Block;

 private:

  mx::array mix(const std::vector<mx::array>& features, int row, const mx::array& weight) const;
  mx::array heads(const Block& b, const mx::array& x, const std::string& name) const;
  mx::array rotate(const mx::array& x, int pos) const;
  std::pair<mx::array, mx::array> block_forward(const Block& b, const mx::array& hidden,
                                                const std::optional<mx::array>& residual,
                                                KVState& entry, const DraftCache& cache,
                                                size_t row) const;
  void build_fold();

  const Model& target_;
  std::vector<Block> blocks_;
  std::unordered_map<std::string, mx::array> markov_;
  mx::array blend_ = mx::array(0.0f), mask_ = mx::array(0.0f), output_norm_ = mx::array(0.0f);
  mx::array folded_ = mx::array(0.0f);  // [vocab, rank + 1]: unembed @ [hidden_out | bias]
  // its [vocab, rank] part quantized (INKSPEED_FOLD_BITS=8 default, 4, or 16 = bf16) and bias
  Weight fold_q_;
  mx::array fold_b_ = mx::array(0.0f);
  int width_ = 8, rank_ = 256, head_dim_ = 128, window_ = 1024;
  float eps_ = 1e-6f, rope_theta_ = 1e6f;
};

}  // namespace inkling
