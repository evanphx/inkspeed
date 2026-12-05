// Inkling 2's chat format: rendering conversations to tokens (the pack's chat_template.jinja, text
// and tool calls; no images) and splitting the model's output stream back into parts.
#pragma once
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tokenizer.h"

namespace inkling {

struct ToolCall {
  std::string id, name;
  nlohmann::ordered_json args = nlohmann::ordered_json::object();
};

struct ChatMessage {
  std::string role;  // system | user | assistant | tool
  std::string content, reasoning;
  std::string name;  // tool: the function whose result this is
  std::vector<ToolCall> tool_calls;
};

// "none".."max" or a number in [0, 0.99] -> the template's text ("0", "0.9", ...).
std::string effort_text(const std::string& effort);

// The template's rendering. tools: OpenAI-style tool list (may be null/empty).
std::vector<int> render_chat(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                             const std::string& effort, const nlohmann::json& tools = nullptr);
// One user turn appended to a conversation already in context (the effort line comes first in a
// conversation's first turn).
std::vector<int> render_user_turn(const Tokenizer& tok, const std::string& text, bool first,
                                  const std::string& effort);

// Splits generated tokens into thinking, answer text and tool calls. Text is handed out in whole
// UTF-8 characters.
class OutputParser {
 public:
  enum Part { Thinking, Text, Tool };
  struct Event {
    Part part;
    std::string text;  // Thinking / Text
    ToolCall call;     // Tool (complete)
  };
  explicit OutputParser(const Tokenizer& tok);
  std::vector<Event> push(int id);
  std::vector<Event> finish();  // anything still buffered

  // What the model produced so far, as a message.
  ChatMessage message() const { return msg_; }

 private:
  void flush(std::vector<Event>& out, bool all);
  const Tokenizer& tok_;
  int t_model, t_think, t_text, t_tool, t_end;
  enum State { Idle, Header, InThinking, InText, InTool, Other } state_ = Idle;
  std::string header_, buf_, tool_json_;
  int calls_ = 0;
  ChatMessage msg_{"assistant"};
};

}  // namespace inkling
