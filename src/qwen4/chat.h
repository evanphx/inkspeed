// Qwen4's chat format: ChatML with a <think> block and XML-ish <tool_call>s, ported from the
// model's reference encoder (encoding_qwen4.py). Rendering matches it token for token.
#pragma once
#include <string>
#include <vector>

#include "engine.h"
#include "tokenizer.h"

namespace inkling::qwen4 {

class Parser : public OutputParser {
 public:
  Parser(const Tokenizer& tok, bool thinking);
  std::vector<Event> push(int id) override;
  std::vector<Event> finish() override;
  ChatMessage message() const override { return msg_; }

 private:
  void flush(std::vector<Event>& out, bool all);
  const Tokenizer& tok_;
  int t_think_o, t_think_c, t_call_o, t_call_c;
  enum State { InThinking, InText, InTool } state_;
  std::string buf_, call_;
  int calls_ = 0;
  bool text_started_ = false;
  ChatMessage msg_{"assistant"};
};

class Chat : public ChatFormat {
 public:
  explicit Chat(const Tokenizer& tok) : tok_(tok) {}
  std::string default_effort() const override { return "high"; }
  std::string no_thinking_effort() const override { return "off"; }
  std::string effort_help() const override { return "off low high xhigh"; }
  void check_effort(const std::string& e) const override;
  std::vector<int> render(const std::vector<ChatMessage>& messages, const std::string& effort,
                          const nlohmann::ordered_json& tools) const override;
  std::vector<int> user_turn(const std::vector<int>& context, const std::string& text,
                             const std::string& effort) const override;
  std::unique_ptr<OutputParser> parser(const std::vector<int>& prompt) const override;

 private:
  const Tokenizer& tok_;
};

// json.dumps(v, ensure_ascii=False) as Python writes it: ", " and ": " separators, keys in order.
std::string py_json(const nlohmann::ordered_json& v);

}  // namespace inkling::qwen4
