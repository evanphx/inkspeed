// A conversation: the context carried from one generation to the next, on top of an Engine's
// Runner. When a new prompt extends the context, only the new part is run. This is what the
// interactive CLI and the HTTP server use.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "engine.h"

namespace inkling {

struct GenStats {
  int prompt_tokens = 0, reused_tokens = 0, new_tokens = 0, rounds = 0;
  double prefill_s = 0, decode_s = 0;
  std::string finish;  // "stop" (end of answer), "length" (max_new) or "cancelled"
};

class Session {
 public:
  explicit Session(Engine& e) : e_(e) { reset(); }
  void reset();
  // Continue from `prompt` (the whole conversation as tokens) and generate up to max_new tokens.
  // on_token sees every generated token (the end-of-answer token included) and returns false to
  // stop.
  GenStats generate(const std::vector<int>& prompt, int max_new, float temp,
                    const std::function<bool(int)>& on_token);
  // Every token in context: the prompt and what was generated.
  const std::vector<int>& context() const { return ctx_; }

 private:
  Engine& e_;
  std::vector<int> ctx_;
  int pending_ = 0;  // trailing tokens of ctx_ the model hasn't run yet
};

}  // namespace inkling
