// What the chat, the server and Session need from a model, whichever model it is.
//
//   Engine      a loaded model: its tokenizer, chat format and a Runner (one context)
//   ChatFormat  conversations -> tokens, and generated tokens -> thinking / text / tool calls
//   Runner      the model and its context: prefill what's new, then generate
//
// load_engine picks the implementation from the model's config.json (model_type).
#pragma once
#include <functional>
#include <memory>
#include <set>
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
  std::vector<std::string> content_parts;  // array-form content, one entry per text part
  std::string name;          // tool: the function whose result this is
  std::string tool_call_id;  // tool: the call it answers
  std::vector<ToolCall> tool_calls;
};

// Splits generated tokens into thinking, answer text and tool calls; text is handed out in
// whole UTF-8 characters.
class OutputParser {
 public:
  enum Part { Thinking, Text, Tool };
  struct Event {
    Part part;
    std::string text;  // Thinking / Text
    ToolCall call;     // Tool (complete)
  };
  virtual ~OutputParser() = default;
  virtual std::vector<Event> push(int id) = 0;
  virtual std::vector<Event> finish() = 0;  // anything still buffered
  virtual ChatMessage message() const = 0;  // what the model produced so far
};

class ChatFormat {
 public:
  virtual ~ChatFormat() = default;
  virtual std::string default_effort() const = 0;
  virtual std::string no_thinking_effort() const = 0;  // --nothink
  virtual std::string effort_help() const = 0;         // the values effort takes
  virtual void check_effort(const std::string& effort) const = 0;  // throws if unknown
  // A whole conversation (the server), ready for the model's answer. tools: OpenAI-style list,
  // in the client's key order.
  virtual std::vector<int> render(const std::vector<ChatMessage>& messages,
                                  const std::string& effort,
                                  const nlohmann::ordered_json& tools = nullptr) const = 0;
  // One user turn after `context` (the chat): what to append so the model answers it. `context`
  // may end mid-answer (an answer that was stopped); the turn closes it first.
  virtual std::vector<int> user_turn(const std::vector<int>& context, const std::string& text,
                                     const std::string& effort) const = 0;
  // A parser for the answer that follows `prompt` (where the prompt ends decides whether the
  // answer starts inside thinking).
  virtual std::unique_ptr<OutputParser> parser(const std::vector<int>& prompt) const = 0;
};

struct RunStats {
  int rounds = 0;  // forwards after the prefill
  double prefill_s = 0, decode_s = 0;
};

class Runner {
 public:
  virtual ~Runner() = default;
  virtual void reset() = 0;  // forget the context
  // Run `feed` after what the model has seen, then generate: emit(id) sees each new token and
  // returns true to stop. Returns how many of the emitted tokens, at the end, the model has not
  // run yet (they lead the next feed).
  virtual int run(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
                  RunStats& stats) = 0;
};

struct Engine {
  std::string name;   // as the server reports it
  std::string title;  // for people: "Inkling 2 Mini"
  std::unique_ptr<Tokenizer> tok;
  std::unique_ptr<ChatFormat> chat;
  std::unique_ptr<Runner> runner;
  std::set<int> stop;  // end-of-answer tokens
};

// The model at `path` (a model directory or pack). depth: speculation depth where it applies.
// with_runner false: only the tokenizer and chat format (no weights loaded).
std::unique_ptr<Engine> load_engine(const std::string& path, int depth, bool with_runner = true);

}  // namespace inkling
