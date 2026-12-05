// inkspeed: a C++ runner for Inkling 2 Mini and Qwen4-35B-A3B on MLX.
//
//   inkspeed golden   <pack> golden/golden.safetensors   compare against MTPLX's Python model
//   inkspeed tokenize <pack> "text"                     print token ids
//   inkspeed generate <pack> "prompt" [-n N] [--temp T] [--raw]
#include <unistd.h>

#include <chrono>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_set>

#include "draft.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"
#include "model.h"
#include "gputime.h"
#include "tokenizer.h"
#include "files.h"
#include "engine.h"
#include "qwen4/model.h"
#include "frontends.h"
#include "chat.h"

#include <mach-o/dyld.h>

using namespace inkling;
using clk = std::chrono::steady_clock;

static double secs(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

// Where the model is, first found of:
//   -m PATH | $INKSPEED_MODEL ($INKSPEED_PACK) | the launcher itself, if built with the weights |
//   ./inkling2-mini or ./qwen4-35b-a3b (what download_model.sh links) | the same next to the
//   program |
//   ~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed (where MTPLX keeps it)
// PATH is a model directory or a pack (a file made by tools/mkdist.py).
static std::string find_model(const std::string& flag) {
  if (!flag.empty()) return flag;
  for (const char* v : {"INKSPEED_MODEL", "INKSPEED_PACK"})
    if (const char* p = std::getenv(v)) return p;
  auto has_config = [](const std::string& p) {
    try {
      return inkling::ModelFiles::at(p).exists("config.json");
    } catch (const std::exception&) {
      return false;
    }
  };
  std::vector<std::string> tries;
  const char* launcher = std::getenv("INKSPEED_LAUNCHER");
  if (launcher) tries.push_back(launcher);
  tries.push_back("inkling2-mini");
  tries.push_back("qwen4-35b-a3b");
  std::string prog = launcher ? launcher : "";
  if (prog.empty()) {
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    prog.resize(n);
    if (_NSGetExecutablePath(prog.data(), &n) != 0) prog.clear();
    prog = prog.c_str();
  }
  if (auto slash = prog.rfind('/'); slash != std::string::npos) {
    tries.push_back(prog.substr(0, slash) + "/inkling2-mini");
    tries.push_back(prog.substr(0, slash) + "/qwen4-35b-a3b");
  }
  const char* home = std::getenv("HOME");
  tries.push_back(std::string(home ? home : "") +
                  "/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed");
  for (auto& t : tries)
    if (has_config(t)) return t;
  throw std::runtime_error(
      "no model found. Download it with ./download_model.sh (it links ./inkling2-mini), or pass "
      "-m /path/to/model");
}

// Keep the model's buffers resident (wired) so the OS cannot page them out between steps; under
// memory pressure every decode step otherwise re-faults the experts it touches.
// pack: the model (its config.json picks the low-memory policy).
static void wire_memory(const std::string& pack) {
  static bool done = false;
  if (done) return;
  done = true;
  try {
    auto config = nlohmann::json::parse(inkling::ModelFiles::at(pack).text("config.json"));
    if (config.value("model_type", "") == "qwen4_moe") {
      auto policy = inkling::qwen4_slot_policy();
      // The DFlash draft (normal mode only) adds 0.8 GB.
      const char* off = std::getenv("INKSPEED_DFLASH");
      if (!(off && std::string(off) == "0") &&
          (std::getenv("INKSPEED_DRAFT") || access((pack + "/dflash2/model.safetensors").c_str(), R_OK) == 0))
        policy.normal_peak += 0.8e9;
      inkling::set_slot_policy(policy);
    }
  } catch (const std::exception&) {
    // (no readable config: the loader reports it)
  }
  if (inkling::expert_slots_requested()) {  // low-memory mode: no wiring, a small buffer cache
    mx::set_cache_limit(256ull << 20);
    return;
  }
  size_t want = 40ull << 30;
  if (const char* e = std::getenv("INKSPEED_WIRED_GB")) want = std::stoull(e) << 30;
  try {
    mx::set_wired_limit(want);
  } catch (const std::exception& e) {
    fprintf(stderr, "[inkspeed] could not wire %zu GB: %s\n", want >> 30, e.what());
  }
}

static Model load_model(const std::string& pack) {
  wire_memory(pack);
  auto t0 = clk::now();
  auto ck = Checkpoint::load(pack);
  Model m(ck);
  fprintf(stderr, "[inkspeed] model built in %.2fs (weights map lazily)\n", secs(t0, clk::now()));
  return m;
}

// ---------------------------------------------------------------------------------------------
static int cmd_golden(const std::string& pack, const std::string& path) {
  auto [g, meta] = mx::load_safetensors(path);
  auto ids = g.at("prompt_ids");
  auto ref_prefill = g.at("prefill_logits_all");
  auto ref_tokens = g.at("greedy_tokens");
  auto ref_steps = g.at("step_logits");
  mx::eval({ids, ref_prefill, ref_tokens, ref_steps});
  Model m = load_model(pack);

  auto report = [](const char* what, const mx::array& got, const mx::array& ref) {
    auto d = mx::abs(mx::subtract(got, ref));
    auto max_abs = mx::max(d).item<float>();
    auto mean_abs = mx::mean(d).item<float>();
    auto agree = mx::mean(mx::astype(mx::equal(mx::argmax(got, -1), mx::argmax(ref, -1)),
                                     mx::float32))
                     .item<float>();
    // KL(ref || got) per position, in nats
    auto lp = [](const mx::array& l) { return mx::subtract(l, mx::logsumexp(l, -1, true)); };
    auto pr = lp(ref), pg = lp(got);
    auto kl = mx::sum(mx::multiply(mx::exp(pr), mx::subtract(pr, pg)), -1);
    printf("%-22s max|d|=%.4f mean|d|=%.5f argmax agree=%.1f%% KL mean=%.2e max=%.2e\n", what,
           max_abs, mean_abs, 100 * agree, mx::mean(kl).item<float>(), mx::max(kl).item<float>());
    if (std::getenv("INKSPEED_GOLDEN_ROWS")) {  // per-row KL and argmax match
      auto ok = mx::equal(mx::argmax(got, -1), mx::argmax(ref, -1));
      mx::eval(kl, ok);
      printf("  rows:");
      for (int i = 0; i < kl.shape(0); ++i)
        printf(" %d:%.0e%s", i, kl.data<float>()[i], ok.data<bool>()[i] ? "" : "*");
      printf("\n");
    }
    return agree;
  };

  auto cache = m.make_cache();
  auto t0 = clk::now();
  auto out = m.forward(mx::expand_dims(ids, 0), cache, /*capture=*/true);
  auto logits = mx::squeeze(m.head(out.hidden), 0);
  mx::eval(logits);
  printf("prefill %d tokens in %.3fs\n", ids.shape(0), secs(t0, clk::now()));
  report("prefill logits", logits, ref_prefill);
  if (g.count("prefill_hidden_capture")) {
    auto cap = mx::squeeze(mx::astype(mx::concatenate(out.captures, -1), mx::float32), 0);
    auto d = mx::max(mx::abs(mx::subtract(cap, g.at("prefill_hidden_capture")))).item<float>();
    printf("%-22s max|d|=%.4f\n", "capture features", d);
  }

  // Teacher-forced decode over MTPLX's greedy trajectory.
  int n = ref_tokens.shape(0);
  std::vector<mx::array> steps;
  t0 = clk::now();
  for (int i = 0; i < n; ++i) {
    auto tok = mx::reshape(mx::slice(ref_tokens, {i}, {i + 1}), {1, 1});
    auto lg = mx::reshape(m.head(m.forward(tok, cache).hidden), {-1});
    mx::eval(lg);
    steps.push_back(lg);
  }
  double dt = secs(t0, clk::now());
  printf("decode %d steps in %.3fs (%.1f tok/s, synchronous)\n", n, dt, n / dt);
  float agree = report("decode logits", mx::stack(steps), ref_steps);
  return agree > 0.95f ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
static int cmd_tokenize(const std::string& pack, const std::string& text) {
  Tokenizer tok(pack);
  auto ids = text == "--chat-haiku" ? tok.chat_prompt("Write a haiku about the sea.") : tok.encode(text);
  for (int id : ids) printf("%d ", id);
  printf("\n%s\n", tok.decode(ids).c_str());
  return 0;
}

// ---------------------------------------------------------------------------------------------
static mx::array sample(const mx::array& logits, float temp) {
  if (temp <= 0) return mx::argmax(logits, -1);
  return mx::random::categorical(mx::multiply(logits, mx::array(1.0f / temp)), -1);
}

namespace inkling { void route_log_dump(); }
static int cmd_generate(const std::string& pack, const std::string& prompt, int max_new,
                        float temp, bool raw) {
  Tokenizer tok(pack);
  Model m = load_model(pack);
  auto ids = tok.chat_prompt(prompt);
  int eos = tok.special("<|content_model_end_sampling|>");
  auto cache = m.make_cache();

  auto step = [&](const mx::array& in) {
    auto h = m.forward(in, cache).hidden;
    auto last = mx::slice(h, {0, h.shape(1) - 1, 0}, {1, h.shape(1), h.shape(2)});
    return mx::reshape(sample(m.head(last), temp), {1, 1});
  };

  auto t0 = clk::now();
  auto y = step(mx::array(ids.data(), {1, static_cast<int>(ids.size())}, mx::int32));
  mx::eval(y);
  auto t1 = clk::now();
  double prefill = secs(t0, t1);

  // Pipelined decode: queue step n+1 on the GPU before reading token n on the CPU.
  std::vector<int> out;
  auto next = step(y);
  mx::async_eval(next);
  static bool timing = std::getenv("INKSPEED_TIMING") != nullptr;
  double t_wait = 0, t_build = 0, t_enc = 0;
  for (int i = 0; i < max_new; ++i) {
    auto ta = clk::now();
    int id = y.item<int>();
    t_wait += secs(ta, clk::now());
    out.push_back(id);
    if (id == eos) break;
    if (!raw && tok.is_special(id)) fputs(("\n[" + tok.piece(id) + "]\n").c_str(), stdout);
    else fputs(tok.piece(id).c_str(), stdout);
    fflush(stdout);
    y = next;
    if (i + 1 < max_new) {
      auto tb = clk::now();
      next = step(y);
      auto tc = clk::now();
      if (timing && i == 50)
        fprintf(stderr, "\n[timing] before async_eval: active tasks %d, active mem %.2f GB, limit %.2f GB\n",
                mx::scheduler::n_active_tasks(), mx::get_active_memory() / 1e9,
                mx::get_memory_limit() / 1e9);
      mx::async_eval(next);
      if (timing && i == 50)
        fprintf(stderr, "[timing] after async_eval: active tasks %d\n", mx::scheduler::n_active_tasks());
      t_build += secs(tb, tc);
      t_enc += secs(tc, clk::now());
    }
  }
  if (timing)
    fprintf(stderr, "\n[timing] per token: wait %.2f ms | build %.2f ms | async_eval %.2f ms\n",
            1e3 * t_wait / out.size(), 1e3 * t_build / out.size(), 1e3 * t_enc / out.size());
  auto t2 = clk::now();
  double dec = secs(t1, t2);
  fprintf(stderr, "\n[inkspeed] prompt %zu tok, prefill %.3fs (%.0f tok/s) | decode %zu tok in "
                  "%.3fs = %.1f tok/s | peak mem %.2f GB\n",
          ids.size(), prefill, ids.size() / prefill, out.size(), dec, out.size() / dec,
          mx::get_peak_memory() / 1e9);
  inkling::route_log_dump();
  if (auto* c = inkling::expert_cache()) c->report();
  return 0;
}

// ---------------------------------------------------------------------------------------------
// Speculative decoding: the DSpark drafter proposes `depth` tokens after the anchor, the target
// verifies [anchor, guesses...] in one forward, and the cache is rolled back to what was kept.
//   greedy (temp 0): keep the longest prefix of guesses equal to the target's argmax rows.
//   temp > 0: guesses are deterministic (one-hot proposals), so guess g at row i is kept with
//   probability p_i(g); on rejection the row resamples from p_i with g removed. Either way the
//   output follows the target's own distribution.
static int cmd_speculate(const std::string& pack, const std::string& prompt, int max_new,
                         float temp, int depth, bool raw, bool quiet) {
  Tokenizer tok(pack);
  wire_memory(pack);
  auto t0 = clk::now();
  auto ck = Checkpoint::load(pack, /*include_draft=*/true);
  Model m(ck);
  Drafter drafter(std::move(ck.draft), ck.config["mtp_config"], m);
  fprintf(stderr, "[inkspeed] target + drafter ready in %.2fs (depth %d) | memory %.2f GB (load peak %.2f)\n",
          secs(t0, clk::now()), depth, mx::get_active_memory() / 1e9, mx::get_peak_memory() / 1e9);
  mx::reset_peak_memory();  // the decode peak is reported at the end
  auto ids = tok.chat_prompt(prompt);
  int eos = tok.special("<|content_model_end_sampling|>");
  auto cache = m.make_cache();
  auto dcache = drafter.make_cache();

  auto probs = [&](const mx::array& logits) {  // rows [n, V] -> f32 probabilities
    return mx::softmax(mx::multiply(logits, mx::array(1.0f / temp)), -1);
  };

  t0 = clk::now();
  auto pre = m.forward(mx::array(ids.data(), {1, (int)ids.size()}, mx::int32), cache, true);
  drafter.observe(pre.captures, dcache);
  int T = pre.hidden.shape(1);
  auto last = m.head(mx::slice(pre.hidden, {0, T - 1, 0}, {1, T, pre.hidden.shape(2)}));
  auto anchor = mx::astype(mx::reshape(sample(last, temp), {1}), mx::int32);
  mx::eval(anchor);
  auto t1 = clk::now();

  std::vector<int> out;
  int rounds = 0, drafted = 0, accepted = 0;
  bool done = false;
  auto emit = [&](int id) {
    out.push_back(id);
    if (id == eos || (int)out.size() >= max_new) done = true;
    if (quiet || id == eos) return;
    if (!raw && tok.is_special(id)) fputs(("\n[" + tok.piece(id) + "]\n").c_str(), stdout);
    else fputs(tok.piece(id).c_str(), stdout);
    fflush(stdout);
  };
  emit(anchor.item<int>());
  static bool timing = std::getenv("INKSPEED_TIMING") != nullptr;
  double t_draft = 0, t_verify = 0, t_commit = 0, round_wall = 0;
  auto r_prev = clk::now();
  static bool phases = std::getenv("INKSPEED_PHASES") != nullptr;
  double ph[6] = {0, 0, 0, 0, 0, 0};
  auto pclk = clk::now();
  auto lap = [&](int i) {
    auto n = clk::now();
    if (phases && rounds >= 5) ph[i] += secs(pclk, n);
    pclk = n;
  };
  // Pipelined greedy rounds: the accepted count is computed on the GPU, so the next round's
  // draft is queued right behind the verify, before the CPU has read anything. The CPU then
  // builds the next verify while the GPU runs that draft. INKSPEED_PIPELINE=0: one at a time.
  static bool pipelined = temp <= 0 && !(std::getenv("INKSPEED_PIPELINE") &&
                                         std::string(std::getenv("INKSPEED_PIPELINE")) == "0");
  // INKSPEED_TREESTATS=1: where the target's token ranked in the drafter's scores at the first
  // rejected position (would a second candidate there have been accepted?)
  static bool treestats = std::getenv("INKSPEED_TREESTATS") != nullptr;
  std::vector<mx::array> sc, next_sc;
  long rank_hist[5] = {0, 0, 0, 0, 0};  // rank 2, 3, 4-8, 9+, no rejection
  long rej_at[8] = {0};
  if (pipelined) {
    auto guesses = drafter.propose(anchor, dcache, depth, treestats ? &sc : nullptr);
    mx::async_eval(guesses);
    while (!done) {
      auto block = mx::reshape(mx::concatenate({anchor, guesses}, 0), {1, depth + 1});
      auto v = m.forward(block, cache, /*capture=*/true, /*tape=*/true);
      auto logits = mx::squeeze(m.head(v.hidden), 0);
      auto target = mx::astype(mx::argmax(logits, -1), mx::int32);  // [depth + 1]
      auto match = mx::astype(mx::equal(guesses, mx::slice(target, {0}, {depth})), mx::int32);
      auto keep_g = mx::sum(mx::cumprod(match, 0));                  // accepted guesses
      auto kept_g = mx::add(keep_g, mx::array(1, mx::int32));
      auto next_anchor = mx::reshape(mx::take(target, keep_g), {1});
      mx::async_eval(target, keep_g);  // the verify goes to the GPU now
      drafter.observe_pending(v.captures, dcache, kept_g);
      next_sc.clear();
      auto next_guesses = drafter.propose(next_anchor, dcache, depth, treestats ? &next_sc : nullptr);
      mx::async_eval(next_guesses);  // queued behind it
      mx::eval(guesses, target);
      auto gp = guesses.data<int>();
      auto tp = target.data<int>();
      int keep = 0;
      while (keep < depth && gp[keep] == tp[keep]) ++keep;
      std::vector<int> g(gp, gp + depth);
      int correction = tp[keep];
      if (treestats) {
        if (keep == depth) {
          rank_hist[4]++;
        } else {
          rej_at[keep]++;
          auto row = mx::reshape(sc[keep], {-1});
          int rank = 1 + mx::sum(mx::greater(row, mx::take(row, mx::array(correction)))).item<int>();
          rank_hist[rank == 2 ? 0 : rank == 3 ? 1 : rank <= 8 ? 2 : 3]++;
        }
        sc = next_sc;
      }
      if (inkling::gputime::on()) {
        if (rounds == 5) inkling::gputime::reset();
        inkling::gputime::step_done();
      }
      ++rounds;
      drafted += depth;
      accepted += keep;
      for (int i = 0; i < keep && !done; ++i) emit(g[i]);
      if (!done) emit(correction);
      m.commit(cache, 1 + keep, depth + 1);
      drafter.settle(dcache, 1 + keep);
      anchor = next_anchor;
      guesses = next_guesses;
    }
  }
  if (treestats) {
    long n = rounds;
    fprintf(stderr, "\n[treestats] %ld rounds: all accepted %.0f%% | first rejection at",
            n, 100.0 * rank_hist[4] / n);
    for (int i = 0; i < depth; ++i) fprintf(stderr, " %d: %.0f%%", i, 100.0 * rej_at[i] / n);
    fprintf(stderr, "\n  target's rank there: 2nd %.0f%% | 3rd %.0f%% | 4-8 %.0f%% | worse %.0f%% (of rounds)\n",
            100.0 * rank_hist[0] / n, 100.0 * rank_hist[1] / n, 100.0 * rank_hist[2] / n,
            100.0 * rank_hist[3] / n);
  }
  while (!done) {
    lap(5);  // [5] emit + commit + observe graph (CPU)
    auto r0 = clk::now();
    if (inkling::gputime::on()) anchor = inkling::gputime::mark(anchor, "0.commit+observe");
    auto guesses = drafter.propose(anchor, dcache, depth);
    // Start the GPU on commit/observe/draft now; the CPU builds the verify graph meanwhile.
    lap(0);  // [0] draft graph build
    if (timing) mx::eval(guesses);
    else mx::async_eval(guesses);
    lap(1);  // [1] draft encode
    auto r1 = clk::now();
    auto block = mx::reshape(mx::concatenate({anchor, guesses}, 0), {1, depth + 1});
    auto v = m.forward(block, cache, /*capture=*/true, /*tape=*/true);
    auto logits = mx::squeeze(
        inkling::gputime::mark(m.head(inkling::gputime::mark(v.hidden, "9.final")), "9.head"), 0);
    std::vector<int> g(depth), choice(depth + 1);
    int keep = 0;  // accepted guesses
    if (temp <= 0) {
      auto target = mx::astype(mx::argmax(logits, -1), mx::int32);
      lap(2);  // [2] verify graph build
      mx::eval(guesses, target);
      lap(3);  // [3] verify encode + wait for GPU
      auto gp = guesses.data<int>();
      auto tp = target.data<int>();
      for (int i = 0; i < depth; ++i) g[i] = gp[i];
      for (int i = 0; i <= depth; ++i) choice[i] = tp[i];
      while (keep < depth && g[keep] == choice[keep]) ++keep;
    } else {
      auto p = probs(logits);
      auto pg = mx::take_along_axis(mx::slice(p, {0, 0}, {depth, p.shape(1)}),
                                    mx::reshape(guesses, {depth, 1}), -1);
      auto u = mx::random::uniform({depth});
      mx::eval(guesses, pg, u);
      auto gp = guesses.data<int>();
      auto pgp = pg.data<float>();
      auto up = u.data<float>();
      for (int i = 0; i < depth; ++i) g[i] = gp[i];
      while (keep < depth && up[keep] < pgp[keep]) ++keep;
      // the row after the kept prefix: residual (guess removed) on rejection, else full p
      auto row = mx::slice(p, {keep, 0}, {keep + 1, p.shape(1)});
      if (keep < depth) {
        auto mask = mx::not_equal(mx::arange(p.shape(1), mx::int32), mx::array(g[keep]));
        row = mx::multiply(row, mask);
      }
      auto next = mx::random::categorical(mx::log(row), -1);
      choice[keep] = mx::astype(next, mx::int32).item<int>();
    }
    auto r2 = clk::now();
    if (inkling::gputime::on()) {
      if (rounds == 5) inkling::gputime::reset(), round_wall = 0;
      inkling::gputime::step_done();
      round_wall += secs(r_prev, r2);
    }
    r_prev = r2;
    ++rounds;
    drafted += depth;
    accepted += keep;
    for (int i = 0; i < keep && !done; ++i) emit(g[i]);
    if (!done) emit(choice[keep]);
    // commit anchor + kept guesses; the correction token becomes the next anchor
    int kept = 1 + keep;
    m.commit(cache, kept, depth + 1);
    std::vector<mx::array> feats;
    for (auto& c : v.captures)
      feats.push_back(mx::slice(c, {0, 0, 0}, {c.shape(0), kept, c.shape(2)}));
    drafter.observe(feats, dcache);
    anchor = mx::array(&choice[keep], {1}, mx::int32);
    if (timing) {
      mx::eval(dcache.blocks[0].k.value(), cache.back().conv[3].value());
      t_draft += secs(r0, r1);
      t_verify += secs(r1, r2);
      t_commit += secs(r2, clk::now());
    }
  }
  if (phases) {
    int n = rounds - 5;
    fprintf(stderr, "\n[phases] per round (ms): draft build %.2f | draft encode %.2f | verify build %.2f | "
            "verify encode+wait %.2f | accept+emit+commit+observe build %.2f | total %.2f\n",
            1e3 * ph[0] / n, 1e3 * ph[1] / n, 1e3 * ph[2] / n, 1e3 * ph[3] / n,
            1e3 * (ph[4] + ph[5]) / n, 1e3 * (ph[0] + ph[1] + ph[2] + ph[3] + ph[4] + ph[5]) / n);
  }
  if (inkling::gputime::on()) {
    inkling::gputime::report();
    fprintf(stderr, "  wall per round (excluding first 5): %.2f ms\n", 1e3 * round_wall / (rounds - 6));
  }
  if (timing)
    fprintf(stderr, "\n[timing] per round: draft %.2f ms | verify %.2f ms | commit+observe %.2f ms\n",
            1e3 * t_draft / rounds, 1e3 * t_verify / rounds, 1e3 * t_commit / rounds);
  auto t2 = clk::now();
  double dec = secs(t1, t2);
  fprintf(stderr,
          "\n[inkspeed] prompt %zu tok, prefill %.3fs | decode %zu tok in %.3fs = %.1f tok/s | "
          "%d rounds, %.2f tok/round, acceptance %.0f%% | peak mem %.2f GB\n",
          ids.size(), secs(t0, t1), out.size(), dec, out.size() / dec, rounds,
          rounds ? (double)(out.size() - 1) / rounds : 0.0, drafted ? 100.0 * accepted / drafted : 0.0,
          mx::get_peak_memory() / 1e9);
  if (quiet) printf("%s\n", tok.decode(out).c_str());
  inkling::route_log_dump();
  if (auto* c = inkling::expert_cache()) c->report();
  return 0;
}

// Continuation check (what a multi-turn chat does): the last-row logits of a prompt prefilled
// whole vs. prefilled in two pieces on the same cache (first piece 8+ rows: the reference path;
// then the fused path for pieces of <= 8 rows).
static int cmd_checkprefix(const std::string& pack) {
  Tokenizer tok(pack);
  Model m = load_model(pack);
  auto ids = tok.chat_prompt(
      "Here is a list of things to remember: the blue key opens the shed, the red key opens the "
      "garage, the green key is lost. Which key opens the garage? Answer in one word.");
  int T = ids.size();
  auto run = [&](std::vector<int> cuts) {
    auto cache = m.make_cache();
    std::optional<mx::array> last;
    int a = 0;
    cuts.push_back(T);
    for (int b : cuts) {
      auto h = m.forward(mx::array(ids.data() + a, {1, b - a}, mx::int32), cache).hidden;
      last = m.head(mx::slice(h, {0, b - a - 1, 0}, {1, b - a, h.shape(2)}));
      mx::eval(*last);
      a = b;
    }
    return mx::reshape(*last, {-1});
  };
  auto ref = run({});
  int bad = 0;
  for (auto cuts : std::vector<std::vector<int>>{{T / 2}, {T - 5}, {T - 1}, {20, 40, T - 3}}) {
    auto got = run(cuts);
    auto lp = mx::subtract(ref, mx::logsumexp(ref, -1)), lq = mx::subtract(got, mx::logsumexp(got, -1));
    float kl = mx::sum(mx::multiply(mx::exp(lp), mx::subtract(lp, lq))).item<float>();
    int am = mx::argmax(ref).item<int>(), bm = mx::argmax(got).item<int>();
    printf("cuts at");
    for (int c : cuts) printf(" %d", c);
    printf(" of %d: KL %.2e | argmax %s (%s)\n", T, kl, am == bm ? "same" : "DIFFERENT", tok.piece(bm).c_str());
    bad += kl > 2e-2 || am != bm;
  }
  return bad ? 1 : 0;
}

// The fused path at W rows per forward vs. 1 row (plain decode) over the same prompt, per row.
static int cmd_checkrows(const std::string& pack) {
  Tokenizer tok(pack);
  Model m = load_model(pack);
  auto ids = tok.chat_prompt("Write a haiku about the sea.");
  int T = ids.size();
  auto run = [&](int W) {
    auto cache = m.make_cache();
    std::vector<mx::array> rows;
    for (int a = 0; a < T; a += W) {
      int b = std::min(T, a + W);
      auto h = m.forward(mx::array(ids.data() + a, {1, b - a}, mx::int32), cache).hidden;
      auto l = mx::squeeze(m.head(h), 0);
      mx::eval(l);
      rows.push_back(l);
    }
    return mx::concatenate(rows, 0);
  };
  auto lsm = [](const mx::array& l) { return mx::subtract(l, mx::logsumexp(l, -1, true)); };
  auto ref = lsm(run(1));
  for (int W : {2, 3, 4, 8}) {
    auto got = lsm(run(W));
    auto kl = mx::sum(mx::multiply(mx::exp(ref), mx::subtract(ref, got)), -1);
    auto ok = mx::equal(mx::argmax(ref, -1), mx::argmax(got, -1));
    mx::eval(kl, ok);
    printf("W=%d KL mean %.2e max %.2e |", W, mx::mean(kl).item<float>(), mx::max(kl).item<float>());
    for (int i = 0; i < T; ++i) printf(" %.0e%s", kl.data<float>()[i], ok.data<bool>()[i] ? "" : "*");
    printf("\n");
  }
  return 0;
}

// Rollback check: [verify 4 rows taped -> commit 2 -> step 1] must equal [step, step, step].
static int cmd_checkspec(const std::string& pack) {
  Tokenizer tok(pack);
  Model m = load_model(pack);
  auto ids = tok.chat_prompt("Explain how TCP congestion control works.");
  auto arr = [](std::vector<int> v) { return mx::array(v.data(), {1, (int)v.size()}, mx::int32); };
  auto rows = [&](const ForwardOut& o) { return mx::squeeze(m.head(o.hidden), 0); };
  auto kl = [](const mx::array& ref, const mx::array& got) {
    auto lp = [](const mx::array& l) { return mx::subtract(l, mx::logsumexp(l, -1, true)); };
    auto pr = lp(ref), pg = lp(got);
    return mx::max(mx::sum(mx::multiply(mx::exp(pr), mx::subtract(pr, pg)), -1)).item<float>();
  };
  // the model's own greedy continuation (natural tokens), so the check sees realistic states
  std::vector<int> t, after;
  {
    auto c = m.make_cache();
    auto lg = rows(m.forward(arr(ids), c));
    int next = mx::argmax(mx::slice(lg, {lg.shape(0) - 1, 0}, {lg.shape(0), lg.shape(1)}), -1)
                   .item<int>();
    for (int i = 0; i < 6; ++i) {
      (i < 4 ? t : after).push_back(next);
      next = mx::argmax(rows(m.forward(arr({next}), c)), -1).item<int>();
    }
  }
  printf("tokens: %s | %s\n", tok.decode(t).c_str(), tok.decode(after).c_str());
  int worst_agree = 1;
  float worst_kl = 0;
  for (int kept : {1, 2, 3, 4}) {
    auto a = m.make_cache(), b = m.make_cache();
    m.forward(arr(ids), a);
    m.forward(arr(ids), b);
    auto va = rows(m.forward(arr(t), a, false, true));  // taped verify of 4 rows
    m.commit(a, kept, 4);
    std::vector<mx::array> seq;
    for (int i = 0; i < kept; ++i) seq.push_back(rows(m.forward(arr({t[i]}), b)));
    // continue both with the same two tokens
    auto ca = rows(m.forward(arr(after), a));
    auto cb = rows(m.forward(arr(after), b));
    auto vb = mx::concatenate(seq, 0);
    auto vak = mx::slice(va, {0, 0}, {kept, va.shape(1)});
    float k1 = kl(vb, vak), k2 = kl(cb, ca);
    bool agree = mx::all(mx::equal(mx::argmax(ca, -1), mx::argmax(cb, -1))).item<bool>() &&
                 mx::all(mx::equal(mx::argmax(vak, -1), mx::argmax(vb, -1))).item<bool>();
    printf("kept %d/4: verify-rows KL max %.2e | after-rollback KL max %.2e | argmax %s\n", kept, k1,
           k2, agree ? "same" : "DIFFERENT");
    worst_kl = std::max({worst_kl, k1, k2});
    worst_agree &= agree;
  }
  // Exactness of the rollback itself: [4-row taped verify -> commit k -> continue] versus
  // [k-row forward -> continue]. Same row grouping kernels, so any difference is a rollback bug.
  bool exact = true;
  for (int kept : {2, 3}) {
    auto a = m.make_cache(), b = m.make_cache();
    m.forward(arr(ids), a);
    m.forward(arr(ids), b);
    m.forward(arr(t), a, false, true);
    m.commit(a, kept, 4);
    m.forward(arr(std::vector<int>(t.begin(), t.begin() + kept)), b);
    auto ca = rows(m.forward(arr(after), a)), cb = rows(m.forward(arr(after), b));
    float d = mx::max(mx::abs(mx::subtract(ca, cb))).item<float>();
    printf("rollback exactness kept %d: max|d| = %g\n", kept, d);
    exact &= d == 0;
  }
  return worst_agree && exact ? 0 : 1;
}

// Where does a decode step's time go? CPU graph build vs GPU execution, plus graph size.
static int cmd_profile(const std::string& pack, int steps, int width) {
  Tokenizer tok(pack);
  Model m = load_model(pack);
  auto ids = tok.chat_prompt("Explain how TCP congestion control works.");
  auto cache = m.make_cache();
  auto y = mx::argmax(m.head(m.forward(mx::array(ids.data(), {1, (int)ids.size()}, mx::int32), cache)
                                 .hidden),
                      -1);
  y = mx::reshape(mx::slice(y, {0, (int)ids.size() - 1}, {1, (int)ids.size()}), {1, 1});
  mx::eval(y);
  double build = 0, run = 0, cpu_eval = 0;
  size_t nodes = 0;
  // warm-up: the first fused steps JIT-compile every kernel variant; keep that out of the average
  // verify-shaped rows: consecutive tokens of real text (distinct rows route like a real panel)
  auto text = tok.encode(
      "TCP congestion control keeps a sender from overwhelming the network. The sender keeps a "
      "congestion window that limits how many bytes may be in flight. In slow start the window "
      "doubles every round trip until a loss or the threshold; then congestion avoidance grows "
      "it by one segment per round trip. On loss the window is cut, and fast retransmit and fast "
      "recovery resend the missing segment without waiting for a timeout. Modern stacks use "
      "CUBIC or BBR, which model the path's bandwidth and delay instead of reacting to loss.");
  size_t pos = 0;
  auto rows = [&](const mx::array& first) {
    if (width == 1) return first;
    std::vector<int> r;
    for (int j = 1; j < width; ++j) r.push_back(text[(pos + j) % text.size()]);
    pos += 1;
    return mx::concatenate({first, mx::array(r.data(), {1, width - 1}, mx::int32)}, 1);
  };
  for (int i = 0; i < 3; ++i) {
    auto in = rows(y);
    auto lg = m.head(m.forward(in, cache, false, width > 1).hidden);
    y = mx::reshape(mx::slice(mx::argmax(lg, -1), {0, 0}, {1, 1}), {1, 1});
    mx::eval(y);
    if (width > 1) m.commit(cache, 1, width);
  }
  inkling::gputime::step_done();
  inkling::gputime::reset();
  for (int i = 0; i < steps; ++i) {
    auto t0 = clk::now();
    // width > 1: a verify-shaped step (taped forward of `width` rows, then keep 1)
    auto in = rows(y);
    static bool notape = std::getenv("INKSPEED_NOTAPE") != nullptr;
    bool taped = width > 1 && !notape;
    auto lg = inkling::gputime::mark(
        m.head(inkling::gputime::mark(m.forward(in, cache, false, taped).hidden, "9.final")),
        "9.head");
    lg = inkling::gputime::mark(lg, "9.empty");
    auto nxt = mx::reshape(mx::slice(mx::argmax(lg, -1), {0, 0}, {1, 1}), {1, 1});
    auto t1 = clk::now();
    if (i == 0) {  // count graph nodes once
      std::vector<mx::array> stack{nxt};
      std::unordered_set<std::uintptr_t> seen;
      std::map<std::string, int> kinds;
      while (!stack.empty()) {
        auto a = stack.back();
        stack.pop_back();
        if (!a.has_primitive() || !seen.insert(a.id()).second) continue;
        if (std::getenv("INKSPEED_NODES")) kinds[a.primitive().name()]++;
        for (auto& in : a.inputs()) stack.push_back(in);
      }
      nodes = seen.size();
      for (auto& [k, n] : kinds) fprintf(stderr, "  [nodes] %-28s %5d\n", k.c_str(), n);
    }
    std::clock_t c0 = std::clock();
    mx::eval(nxt);
    cpu_eval += double(std::clock() - c0) / CLOCKS_PER_SEC;
    inkling::gputime::step_done();
    if (taped) m.commit(cache, 1, width);
    auto t2 = clk::now();
    build += secs(t0, t1);
    run += secs(t1, t2);
    y = nxt;
  }
  inkling::gputime::report();
  printf("width %d | per step: graph build %.2f ms (CPU) | eval %.2f ms | %zu graph nodes "
         "| %.1f steps/s | CPU busy during eval %.2f ms\n", width,
         1e3 * build / steps, 1e3 * run / steps, nodes, steps / (build + run), 1e3 * cpu_eval / steps);
  return 0;
}

// Expert block alone, 48 visits with real weights and a true data dependency between visits.
static int cmd_ebench(const std::string& pack, int W) {
  Model m = load_model(pack);
  auto& vis = m.visits();
  for (std::string mode : {"none", "gu", "dnprep", "dn", "wide", "mlx"}) {
    for (int rep = 0; rep < 4; ++rep) {
      auto xin = mx::random::normal({W, 2304});
      mx::eval(xin);
      auto t0 = clk::now();
      for (size_t v = 0; v < vis.size(); ++v) {
        // fresh routing per visit (random scores), chained through the previous output
        // INKSPEED_EB_SAME=1: every row routes like row 0 (maximal expert sharing)
        static bool same = std::getenv("INKSPEED_EB_SAME") != nullptr;
        auto sc = same ? mx::broadcast_to(mx::random::uniform({1, 128}, mx::random::key(rep * 1000 + v)),
                                          {W, 128})
                       : mx::random::uniform({W, 128}, mx::random::key(rep * 1000 + v));
        sc = mx::add(sc, mx::zeros({W, 128}));
        auto y = m.layer(vis[v]).bench_experts(xin, sc, W, mode);
        xin = mx::add(xin, mx::multiply(mx::sum(y), mx::array(0.0f)));
      }
      mx::eval(xin);
      double dt = secs(t0, clk::now());
      if (rep == 3)
        printf("W=%d %-5s experts (gate_up + down, 48 visits): %.2f ms/step = %.0f us/visit\n", W,
               mode.c_str(), dt * 1e3, dt * 1e6 / vis.size());
    }
  }
  return 0;
}

static const char* kUsage =
    "usage:\n"
    "  inkspeed [options]                 chat (multi-turn; /help inside)\n"
    "  inkspeed -p \"PROMPT\" [options]     answer one prompt and exit (thinking on stderr)\n"
    "  inkspeed server [options]          OpenAI-compatible server (also: inkspeed-server)\n"
    "\n"
    "options:\n"
    "  -m PATH          model directory or pack (default: ./inkling2-mini, then ./qwen4-35b-a3b;\n"
    "                   see download_model.sh)\n"
    "  --temp T         sampling temperature (default 1; 0 = greedy, the fastest)\n"
    "  --effort E       thinking effort (Inkling: none..max or 0..0.99, default 0.9;\n"
    "                   Qwen4: off low high xhigh, default high)\n"
    "  --nothink        no thinking\n"
    "  --hide-thinking  don't print the model's thinking\n"
    "  -n N             most tokens per answer (default 32768)\n"
    "  -d N             speculation depth (default 3)\n"
    "  --host H --port P  server address (default 127.0.0.1:8000)\n"
    "\n"
    "development: inkspeed generate|speculate|golden|checkspec|profile|ebench|tokenize ...\n";

int main(int argc, char** argv) {
  // MLX command buffers: by default a buffer is also cut at 50 MB of bound arrays, and every
  // expert launch binds a whole expert table (hundreds of MB), so buffers held a launch or two
  // and MLX's cap of ~10 in-flight buffers left the GPU idle while the next step was built.
  // Cut by launch count only. (Environment values set by the user win.)
  setenv("MLX_MAX_MB_PER_BUFFER", "1000000", 0);
  setenv("MLX_MAX_OPS_PER_BUFFER", "100", 0);
  std::string prog = argv[0];
  prog = prog.substr(prog.rfind('/') + 1);
  // `inkspeed [chat options]` chats; `inkspeed server` (or a link named inkspeed-server) serves.
  std::string cmd = prog == "inkspeed-server" ? "server" : "chat";
  int first = 1;
  if (prog != "inkspeed-server" && argc > 1 && argv[1][0] != '-') cmd = argv[1], first = 2;
  for (int i = 1; i < argc; ++i)
    if (cmd == "help" || ((cmd == "chat" || cmd == "server") &&
                          (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")))) {
      fputs(kUsage, stdout);
      return 0;
    }
  // Options every command takes: -m MODEL, -d DEPTH. The rest stay in args.
  std::vector<std::string> args;
  std::string model_flag;
  int depth = 3;
  for (int i = first; i < argc; ++i) {
    std::string a = argv[i];
    if ((a == "-m" || a == "--model") && i + 1 < argc) model_flag = argv[++i];
    else if (a == "-d" && i + 1 < argc && (cmd == "chat" || cmd == "server")) depth = std::stoi(argv[++i]);
    else args.push_back(a);
  }
  std::string pack;
  try {
    pack = find_model(model_flag);
    if (cmd == "chat" || cmd == "server") {
      inkling::ChatOptions co;
      inkling::ServerOptions so;
      bool nothink = false;
      for (size_t i = 0; i < args.size(); ++i) {
        auto& a = args[i];
        bool more = i + 1 < args.size();
        if (cmd == "chat" && a == "-p" && more) co.prompt = args[++i];
        else if (a == "-n" && more) co.max_new = so.default_max_tokens = std::stoi(args[++i]);
        else if (a == "--temp" && more) co.temp = std::stof(args[++i]);
        else if (a == "--effort" && more) co.effort = args[++i];
        else if (a == "--nothink") nothink = true;
        else if (a == "--hide-thinking") co.show_thinking = false;
        else if (cmd == "server" && a == "--host" && more) so.host = args[++i];
        else if (cmd == "server" && a == "--port" && more) so.port = std::stoi(args[++i]);
        else {
          fprintf(stderr, "inkspeed %s: unknown option %s (inkspeed --help)\n", cmd.c_str(), a.c_str());
          return 2;
        }
      }
      wire_memory(pack);
      auto t0 = clk::now();
      auto engine = inkling::load_engine(pack, depth);
      auto& fmt = *engine->chat;
      if (nothink) co.effort = fmt.no_thinking_effort();
      if (co.effort.empty()) co.effort = fmt.default_effort();
      try {
        fmt.check_effort(co.effort);
      } catch (const std::exception& ex) {
        fprintf(stderr, "inkspeed: %s (effort: %s)\n", ex.what(), fmt.effort_help().c_str());
        return 2;
      }
      if (so.model_name.empty()) so.model_name = engine->name;
      fprintf(stderr, "[inkspeed] %s (%s) loaded in %.1fs | %.1f GB\n", engine->name.c_str(),
              pack.c_str(), secs(t0, clk::now()), mx::get_active_memory() / 1e9);
      if (cmd == "server") return inkling::run_server(*engine, so);
      return inkling::run_chat(*engine, co);
    }
    if (cmd == "mmatest") {  // fast_qmm_mma vs MLX quantized_matmul: error and GPU time
      for (int bits : {8})
        for (auto [N, K] : std::vector<std::pair<int, int>>{{9216, 2304}, {2304, 9216}, {3072, 2304}, {1024, 2304}})
          for (int M : {8, 4, 1}) {
            auto wf = mx::multiply(mx::random::normal({N, K}), mx::array(0.02f));
            auto q = mx::quantize(mx::astype(wf, mx::bfloat16), 64, bits);
            inkling::Weight W;
            W.w = q[0], W.scales = q[1], W.biases = q[2], W.bits = bits, W.group_size = 64;
            auto x = mx::astype(mx::random::normal({1, M, K}), mx::bfloat16);
            mx::eval(W.w, *W.scales, *W.biases, x);
            auto Wp = inkling::mma_pack(W);
            auto ref = mx::quantized_matmul(x, W.w, *W.scales, W.biases, true, 64, bits, "affine");
            auto got = inkling::mma_matmul(x, Wp, mx::bfloat16);
            auto err = mx::max(mx::abs(mx::subtract(mx::astype(ref, mx::float32), mx::astype(got, mx::float32))));
            auto mag = mx::max(mx::abs(mx::astype(ref, mx::float32)));
            mx::eval(err, mag);
            auto time = [&](auto f) {
              mx::array y = f();
              mx::eval(y);
              auto t0 = clk::now();
              for (int i = 0; i < 50; ++i) {  // dependent chain so copies don't overlap
                y = f();
                mx::eval(y);
              }
              return 1e6 * secs(t0, clk::now()) / 50;
            };
            double tm = time([&] { return mx::quantized_matmul(x, W.w, *W.scales, W.biases, true, 64, bits, "affine"); });
            double to = time([&] { return inkling::mma_matmul(x, Wp, mx::bfloat16); });
            double mb = (W.w.nbytes() + W.scales->nbytes() + W.biases->nbytes()) / 1e6;
            printf("bits %d N %5d K %5d M %d | max err %.4f of %.3f | mlx %7.1f us | mma %7.1f us (%.0f GB/s incl. sync)\n",
                   bits, N, K, M, err.item<float>(), mag.item<float>(), tm, to, mb / to * 1e3);
          }
      return 0;
    }
    if (cmd == "qrows") return inkling::qwen4::rows_bench(pack);
    if (cmd == "qcommit") return inkling::qwen4::commit_check(pack);
    if (cmd == "golden") {
      auto type = nlohmann::json::parse(inkling::ModelFiles::at(pack).text("config.json")).value("model_type", "");
      if (type == "qwen4_moe") {
        wire_memory(pack);
        return inkling::qwen4::golden(pack, args.empty() ? "golden/qwen4.safetensors" : args[0]);
      }
      return cmd_golden(pack, args.empty() ? "golden/golden.safetensors" : args[0]);
    }
    if (cmd == "ebench") return cmd_ebench(pack, args.empty() ? 1 : std::stoi(args[0]));
    if (cmd == "checkspec") return cmd_checkspec(pack);
    if (cmd == "checkprefix") return cmd_checkprefix(pack);
    if (cmd == "checkrows") return cmd_checkrows(pack);
    if (cmd == "render") {  // a conversation (JSON: messages, tools, effort) -> prompt token ids
      std::ifstream f(args.at(0));
      auto j = nlohmann::ordered_json::parse(f);
      auto engine = inkling::load_engine(pack, 0, /*with_runner=*/false);
      auto msgs = inkling::parse_messages(j.at("messages"));
      std::string effort = j.value("effort", engine->chat->default_effort());
      auto ids = engine->chat->render(msgs, effort, j.contains("tools") ? j["tools"] : nlohmann::ordered_json());
      for (int id : ids) printf("%d ", id);
      printf("\n");
      return 0;
    }
    if (cmd == "profile") return cmd_profile(pack, args.empty() ? 32 : std::stoi(args[0]),
                                                   args.size() > 1 ? std::stoi(args[1]) : 1);
    if (cmd == "tokenize") return cmd_tokenize(pack, args.empty() ? "--chat-haiku" : args[0]);
    if (cmd == "speculate") {
      std::string prompt = "Write a haiku about the sea.";
      int n = 256, depth = 3;
      float temp = 0;
      bool raw = false, quiet = false;
      for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "-n") n = std::stoi(args[++i]);
        else if (args[i] == "-d") depth = std::stoi(args[++i]);
        else if (args[i] == "--temp") temp = std::stof(args[++i]);
        else if (args[i] == "--raw") raw = true;
        else if (args[i] == "-q") quiet = true;
        else prompt = args[i];
      }
      return cmd_speculate(pack, prompt, n, temp, depth, raw, quiet);
    }
    if (cmd == "generate") {
      std::string prompt = "Write a haiku about the sea.";
      int n = 256;
      float temp = 0;
      bool raw = false;
      for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "-n") n = std::stoi(args[++i]);
        else if (args[i] == "--temp") temp = std::stof(args[++i]);
        else if (args[i] == "--raw") raw = true;
        else prompt = args[i];
      }
      return cmd_generate(pack, prompt, n, temp, raw);
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 2;
}
