#include "session.h"

#include <algorithm>
#include <cstdlib>

namespace inkling {

void Session::reset() {
  e_.runner->reset();
  ctx_.clear();
  pending_ = 0;
}

GenStats Session::generate(const std::vector<int>& prompt, int max_new, float temp,
                           const std::function<bool(int)>& on_token) {
  GenStats st;
  st.prompt_tokens = static_cast<int>(prompt.size());

  // What has to run: the part of the prompt the model hasn't seen.
  size_t cached = ctx_.size() - pending_;
  static bool no_reuse = std::getenv("INKSPEED_NO_REUSE") != nullptr;  // (diagnostic)
  bool reuse = !no_reuse && !ctx_.empty() && prompt.size() > ctx_.size() &&
               std::equal(ctx_.begin(), ctx_.end(), prompt.begin());
  if (!reuse) {
    reset();
    cached = 0;
  }
  st.reused_tokens = static_cast<int>(cached);
  std::vector<int> feed(prompt.begin() + cached, prompt.end());
  ctx_ = prompt;
  pending_ = 0;

  // emit: record a generated token; true when generation ends with it.
  auto emit = [&](int id) {
    ctx_.push_back(id);
    ++st.new_tokens;
    bool go_on = on_token(id);
    if (e_.stop.count(id)) st.finish = "stop";
    else if (!go_on) st.finish = "cancelled";
    else if (st.new_tokens >= max_new) st.finish = "length";
    return !st.finish.empty();
  };
  RunStats rs;
  pending_ = e_.runner->run(feed, temp, emit, rs);
  st.rounds = rs.rounds;
  st.prefill_s = rs.prefill_s;
  st.decode_s = rs.decode_s;
  return st;
}

}  // namespace inkling
