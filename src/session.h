// A conversation with the model: the target + drafter loaded once, and a context (KV cache,
// convolution state, drafter cache) carried from one generation to the next. This is what the
// interactive CLI and the HTTP server run; `inkspeed speculate` keeps its own benchmark loop.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "draft.h"
#include "model.h"
#include "tokenizer.h"

namespace inkling {

struct Engine {
  Engine(const std::string& model_path, int depth = 3);
  Tokenizer tok;
  std::unique_ptr<Model> model;
  std::unique_ptr<Drafter> drafter;
  int depth;
  int eos;
};

struct GenStats {
  int prompt_tokens = 0, reused_tokens = 0, new_tokens = 0, rounds = 0;
  double prefill_s = 0, decode_s = 0;
  std::string finish;  // "stop" (end of turn), "length" (max_new) or "cancelled"
};

class Session {
 public:
  explicit Session(Engine& e);
  void reset();
  // Continue from `prompt` (the whole conversation as tokens) and generate up to max_new tokens.
  // When the current context is a prefix of `prompt`, only the rest is prefilled. on_token sees
  // every generated token (the end-of-turn token included) and returns false to stop.
  GenStats generate(const std::vector<int>& prompt, int max_new, float temp,
                    const std::function<bool(int)>& on_token);
  // Every token in context: the prompt and what was generated.
  const std::vector<int>& context() const { return ctx_; }

 private:
  Engine& e_;
  Cache cache_;
  DraftCache dcache_;
  std::vector<int> ctx_;
  int pending_ = 0;  // trailing tokens of ctx_ not yet run through the model
};

}  // namespace inkling
