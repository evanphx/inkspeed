// Inkling 2 Mini's Runner: target + DSpark drafter, speculative decoding (engine.h).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>

#include "draft.h"
#include "inkling_runner.h"
#include "weights.h"

namespace inkling {

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

InklingRunner::InklingRunner(const std::string& model_path, int depth) : depth_(depth) {
  auto ck = Checkpoint::load(model_path, /*include_draft=*/true);
  model_ = std::make_unique<Model>(ck);
  drafter_ = std::make_unique<Drafter>(std::move(ck.draft), ck.config["mtp_config"], *model_);
  reset();
}

InklingRunner::~InklingRunner() = default;

void InklingRunner::reset() {
  cache_ = model_->make_cache();
  dcache_ = drafter_->make_cache();
}

// Each round verifies [anchor, guesses...]; the kept rows are committed to the cache and the
// last emitted token becomes the next anchor (emitted, not yet in the cache: the return value).
// When generation stops inside the guesses, only the rows up to the stop are kept.
int InklingRunner::run(const std::vector<int>& feed, float temp,
                       const std::function<bool(int)>& emit, RunStats& stats) {
  auto& m = *model_;
  auto& d = *drafter_;
  const int depth = depth_;
  int pending = 0;
  auto t0 = clk::now();
  // Prefill in pieces, so a long prompt never builds one huge graph.
  constexpr size_t kPiece = 1024;
  std::optional<mx::array> last;
  for (size_t a = 0; a < feed.size(); a += kPiece) {
    size_t b = std::min(feed.size(), a + kPiece);
    auto pre = m.forward(mx::array(feed.data() + a, {1, static_cast<int>(b - a)}, mx::int32),
                         cache_, /*capture=*/true);
    d.observe(pre.captures, dcache_);
    int T = pre.hidden.shape(1);
    last = mx::slice(pre.hidden, {0, T - 1, 0}, {1, T, pre.hidden.shape(2)});
    std::vector<mx::array> ev{*last};
    for (auto& blk : dcache_.blocks)
      if (blk.k) ev.push_back(*blk.k), ev.push_back(*blk.v);
    mx::eval(ev);
  }
  auto sample = [&](const mx::array& logits) {
    if (temp <= 0) return mx::argmax(logits, -1);
    return mx::random::categorical(mx::multiply(logits, mx::array(1.0f / temp)), -1);
  };
  auto anchor = mx::astype(mx::reshape(sample(m.head(*last)), {1}), mx::int32);
  mx::eval(anchor);
  auto t1 = clk::now();
  stats.prefill_s = secs(t0, t1);

  if (emit(anchor.item<int>())) {
    pending = 1;
  } else if (temp <= 0) {
    // Greedy, pipelined as in `inkspeed speculate`: the next draft is queued behind the verify.
    auto guesses = d.propose(anchor, dcache_, depth);
    mx::async_eval(guesses);
    while (true) {
      auto block = mx::reshape(mx::concatenate({anchor, guesses}, 0), {1, depth + 1});
      auto v = m.forward(block, cache_, /*capture=*/true, /*tape=*/true);
      auto logits = mx::squeeze(m.head(v.hidden), 0);
      auto target = mx::astype(mx::argmax(logits, -1), mx::int32);
      auto match = mx::astype(mx::equal(guesses, mx::slice(target, {0}, {depth})), mx::int32);
      auto keep_g = mx::sum(mx::cumprod(match, 0));
      auto kept_g = mx::add(keep_g, mx::array(1, mx::int32));
      auto next_anchor = mx::reshape(mx::take(target, keep_g), {1});
      mx::async_eval(target, keep_g);
      d.observe_pending(v.captures, dcache_, kept_g);
      auto next_guesses = d.propose(next_anchor, dcache_, depth);
      mx::async_eval(next_guesses);
      mx::eval(guesses, target);
      auto gp = guesses.data<int>();
      auto tp = target.data<int>();
      int keep = 0;
      while (keep < depth && gp[keep] == tp[keep]) ++keep;
      std::vector<int> g(gp, gp + depth);
      int correction = tp[keep];
      ++stats.rounds;
      int kept = 1 + keep;
      bool stop = false;
      for (int i = 0; i < keep && !stop; ++i)
        if (emit(g[i])) stop = true, kept = i + 2;
      if (!stop) stop = emit(correction), pending = 1;
      else pending = 0;
      m.commit(cache_, kept, depth + 1);
      d.settle(dcache_, kept);
      if (stop) break;
      anchor = next_anchor;
      guesses = next_guesses;
    }
  } else {
    // Sampled: guess g at row i is kept with probability p_i(g); on rejection the row resamples
    // from p_i without g. The output follows the target's distribution exactly.
    while (true) {
      auto guesses = d.propose(anchor, dcache_, depth);
      mx::async_eval(guesses);
      auto block = mx::reshape(mx::concatenate({anchor, guesses}, 0), {1, depth + 1});
      auto v = m.forward(block, cache_, /*capture=*/true, /*tape=*/true);
      auto logits = mx::squeeze(m.head(v.hidden), 0);
      auto p = mx::softmax(mx::multiply(logits, mx::array(1.0f / temp)), -1);
      auto pg = mx::take_along_axis(mx::slice(p, {0, 0}, {depth, p.shape(1)}),
                                    mx::reshape(guesses, {depth, 1}), -1);
      auto u = mx::random::uniform({depth});
      mx::eval(guesses, pg, u);
      auto gp = guesses.data<int>();
      auto pgp = pg.data<float>();
      auto up = u.data<float>();
      std::vector<int> g(gp, gp + depth);
      int keep = 0;
      while (keep < depth && up[keep] < pgp[keep]) ++keep;
      auto row = mx::slice(p, {keep, 0}, {keep + 1, p.shape(1)});
      if (keep < depth)
        row = mx::multiply(row, mx::not_equal(mx::arange(p.shape(1), mx::int32), mx::array(g[keep])));
      int next = mx::astype(mx::random::categorical(mx::log(row), -1), mx::int32).item<int>();
      ++stats.rounds;
      int kept = 1 + keep;
      bool stop = false;
      for (int i = 0; i < keep && !stop; ++i)
        if (emit(g[i])) stop = true, kept = i + 2;
      if (!stop) stop = emit(next), pending = 1;
      else pending = 0;
      m.commit(cache_, kept, depth + 1);
      std::vector<mx::array> feats;
      for (auto& c : v.captures)
        feats.push_back(mx::slice(c, {0, 0, 0}, {c.shape(0), kept, c.shape(2)}));
      d.observe(feats, dcache_);
      if (stop) break;
      anchor = mx::array(&next, {1}, mx::int32);
    }
  }
  stats.decode_s = secs(t1, clk::now());
  return pending;
}

}  // namespace inkling
