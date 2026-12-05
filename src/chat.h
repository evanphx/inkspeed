// Inkling 2's chat format: rendering conversations to tokens (the pack's chat_template.jinja, text
// and tool calls; no images) and splitting the model's output stream back into parts.
// InklingChat is its ChatFormat (engine.h).
#pragma once
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine.h"
#include "tokenizer.h"

namespace inkling {

// "none".."max" or a number in [0, 0.99] -> the template's text ("0", "0.9", ...).
std::string effort_text(const std::string& effort);

// The template's rendering. tools: OpenAI-style tool list (may be null/empty).
std::vector<int> render_chat(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                             const std::string& effort, const nlohmann::json& tools = nullptr);
// One user turn appended to a conversation already in context (the effort line comes first in a
// conversation's first turn).
std::vector<int> render_user_turn(const Tokenizer& tok, const std::string& text, bool first,
                                  const std::string& effort);

class InklingParser : public OutputParser {
 public:
  explicit InklingParser(const Tokenizer& tok);
  std::vector<Event> push(int id) override;
  std::vector<Event> finish() override;
  ChatMessage message() const override { return msg_; }

 private:
  void flush(std::vector<Event>& out, bool all);
  const Tokenizer& tok_;
  int t_model, t_think, t_text, t_tool, t_end;
  enum State { Idle, Header, InThinking, InText, InTool, Other } state_ = Idle;
  std::string header_, buf_, tool_json_;
  int calls_ = 0;
  ChatMessage msg_{"assistant"};
};

class InklingChat : public ChatFormat {
 public:
  explicit InklingChat(const Tokenizer& tok) : tok_(tok) {}
  std::string default_effort() const override { return "0.9"; }
  std::string no_thinking_effort() const override { return "0"; }
  std::string effort_help() const override { return "none minimal low medium high max, or 0..0.99"; }
  void check_effort(const std::string& e) const override { effort_text(e); }
  std::vector<int> render(const std::vector<ChatMessage>& messages, const std::string& effort,
                          const nlohmann::ordered_json& tools) const override {
    // (the template sorts the tool schemas' keys)
    return render_chat(tok_, messages, effort,
                       tools.is_null() ? nlohmann::json() : nlohmann::json::parse(tools.dump()));
  }
  std::vector<int> user_turn(const std::vector<int>& context, const std::string& text,
                             const std::string& effort) const override;
  std::unique_ptr<OutputParser> parser(const std::vector<int>&) const override {
    return std::make_unique<InklingParser>(tok_);
  }

 private:
  const Tokenizer& tok_;
};

}  // namespace inkling
