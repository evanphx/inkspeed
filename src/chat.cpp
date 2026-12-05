#include "chat.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>

namespace inkling {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

std::string effort_text(const std::string& effort) {
  static const std::map<std::string, double> names = {
      {"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
      {"high", 0.9}, {"xhigh", 0.99}, {"max", 0.99}};
  double v;
  auto it = names.find(effort);
  if (it != names.end()) {
    v = it->second;
  } else {
    char* end = nullptr;
    v = std::strtod(effort.c_str(), &end);
    if (effort.empty() || *end) throw std::runtime_error("unknown reasoning effort: " + effort);
  }
  if (v < 0.0 || v > 0.99) throw std::runtime_error("reasoning effort must be in [0, 0.99]");
  if (v == 0.0) return "0";
  char buf[32];
  std::snprintf(buf, sizeof buf, "%g", v);
  return buf;
}

namespace {

struct Out {
  const Tokenizer& tok;
  std::vector<int> ids;
  void special(const std::string& s) { ids.push_back(tok.special(s)); }
  void text(const std::string& s) {
    auto t = tok.encode(s, /*specials=*/false);
    ids.insert(ids.end(), t.begin(), t.end());
  }
  void effort(const std::string& e) {
    special("<|message_system|>");
    special("<|content_text|>");
    text("Thinking effort level: " + effort_text(e));
    special("<|end_message|>");
  }
};

const char* role_token(const std::string& role) {
  if (role == "user") return "<|message_user|>";
  if (role == "assistant") return "<|message_model|>";
  if (role == "system") return "<|message_system|>";
  if (role == "tool") return "<|message_tool|>";
  throw std::runtime_error("unknown message role: " + role);
}

}  // namespace

std::vector<int> render_chat(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                             const std::string& effort, const json& tools) {
  Out o{tok};
  if (tools.is_array() && !tools.empty()) {
    json specs = json::array();  // (json objects keep their keys sorted: the template's sort_keys)
    for (auto& t : tools) {
      const json& fn = t.contains("function") ? t["function"] : t;
      json spec;
      spec["description"] = fn.value("description", "");
      spec["name"] = fn.at("name");
      spec["parameters"] = fn.contains("parameters") && !fn["parameters"].is_null() ? fn["parameters"] : json::object();
      spec["type"] = t.value("type", "function");
      specs.push_back(spec);
    }
    o.special("<|message_system|>");
    o.text("tool_declare");
    o.special("<|content_xml|>");
    o.text(specs.dump());
    o.special("<|end_message|>");
  }
  bool effort_done = false;
  for (auto& m : messages) {
    const char* rt = role_token(m.role);
    if (!effort_done && m.role != "system") {
      o.effort(effort);
      effort_done = true;
    }
    auto header = [&] {
      o.special(rt);
      if ((m.role == "tool" || m.role == "assistant") && !m.name.empty()) o.text(m.name);
    };
    bool assistant = m.role == "assistant";
    if (assistant && !m.reasoning.empty()) {
      header();
      o.special("<|content_thinking|>");
      o.text(m.reasoning);
      o.special("<|end_message|>");
    }
    if (!m.content.empty() || !(assistant && (!m.tool_calls.empty() || !m.reasoning.empty()))) {
      header();
      o.special("<|content_text|>");
      o.text(m.content);
      o.special("<|end_message|>");
    }
    for (auto& tc : m.tool_calls) {
      o.special("<|message_model|>");
      o.text(tc.name);
      o.special("<|content_invoke_tool_json|>");
      // {"name":<name>,"args":{<keys sorted, values compact>}}
      std::string s = "{\"name\":" + json(tc.name).dump() + ",\"args\":{";
      std::map<std::string, ojson> sorted;
      for (auto& [k, v] : tc.args.items()) sorted[k] = v;
      bool first = true;
      for (auto& [k, v] : sorted) {
        if (!first) s += ",";
        first = false;
        s += json(k).dump() + ":" + v.dump();
      }
      s += "}}";
      o.text(s);
      o.special("<|end_message|>");
    }
    if (assistant) o.special("<|content_model_end_sampling|>");
  }
  if (!effort_done) o.effort(effort);
  return o.ids;
}

std::vector<int> render_user_turn(const Tokenizer& tok, const std::string& text, bool first,
                                  const std::string& effort) {
  Out o{tok};
  if (first) o.effort(effort);
  o.special("<|message_user|>");
  o.special("<|content_text|>");
  o.text(text);
  o.special("<|end_message|>");
  return o.ids;
}

std::vector<int> InklingChat::user_turn(const std::vector<int>& context, const std::string& text,
                                        const std::string& effort) const {
  std::vector<int> out;
  int end_sampling = tok_.special("<|content_model_end_sampling|>");
  if (!context.empty() && context.back() != end_sampling) {  // the last answer was cut off
    out.push_back(tok_.special("<|end_message|>"));
    out.push_back(end_sampling);
  }
  auto turn = render_user_turn(tok_, text, context.empty(), effort);
  out.insert(out.end(), turn.begin(), turn.end());
  return out;
}

InklingParser::InklingParser(const Tokenizer& tok) : tok_(tok) {
  t_model = tok.special("<|message_model|>");
  t_think = tok.special("<|content_thinking|>");
  t_text = tok.special("<|content_text|>");
  t_tool = tok.special("<|content_invoke_tool_json|>");
  t_end = tok.special("<|end_message|>");
}

// Hand out buf_ up to its last complete UTF-8 character (all: everything).
void InklingParser::flush(std::vector<Event>& out, bool all) {
  if (buf_.empty() || (state_ != InThinking && state_ != InText)) return;
  size_t n = buf_.size();
  if (!all) {
    size_t i = n;  // find the start of the last character; keep it back if incomplete
    while (i > 0 && (static_cast<unsigned char>(buf_[i - 1]) & 0xC0) == 0x80 && n - i < 3) --i;
    if (i > 0) {
      unsigned char lead = buf_[i - 1];
      size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
      if (n - (i - 1) < need) n = i - 1;
    }
  }
  if (!n) return;
  std::string piece = buf_.substr(0, n);
  buf_.erase(0, n);
  bool thinking = state_ == InThinking;
  (thinking ? msg_.reasoning : msg_.content) += piece;
  out.push_back({thinking ? Thinking : Text, piece, {}});
}

std::vector<OutputParser::Event> InklingParser::push(int id) {
  std::vector<Event> out;
  auto end_part = [&] {
    flush(out, true);
    buf_.clear();
    if (state_ == InTool) {
      ToolCall tc;
      tc.id = "call_" + std::to_string(++calls_);
      tc.name = header_;
      try {
        auto j = ojson::parse(tool_json_);
        if (j.contains("name")) tc.name = j["name"].get<std::string>();
        if (j.contains("args")) tc.args = j["args"];
      } catch (const std::exception&) {
        tc.args = ojson::object();
        tc.args["_raw"] = tool_json_;
      }
      msg_.tool_calls.push_back(tc);
      out.push_back({Tool, {}, tc});
      tool_json_.clear();
    }
  };
  if (tok_.is_special(id)) {
    if (id == t_model) {
      end_part();
      state_ = Header;
      header_.clear();
    } else if (id == t_think || id == t_text || id == t_tool) {
      end_part();
      state_ = id == t_think ? InThinking : id == t_text ? InText : InTool;
      // A new part of the same kind continues the text with a paragraph break.
      if (state_ == InText && !msg_.content.empty()) buf_ += "\n\n";
    } else if (id == t_end) {
      end_part();
      state_ = Idle;
    } else {
      end_part();
      state_ = Other;  // something we don't surface (an unknown content kind)
    }
    return out;
  }
  std::string bytes = tok_.piece(id);
  switch (state_) {
    case Header: header_ += bytes; break;
    case InTool: tool_json_ += bytes; break;
    case InThinking:
    case InText:
      buf_ += bytes;
      flush(out, false);
      break;
    case Idle:  // text outside any message: treat as answer text
      state_ = InText;
      buf_ += bytes;
      flush(out, false);
      break;
    case Other: break;
  }
  return out;
}

std::vector<OutputParser::Event> InklingParser::finish() {
  std::vector<Event> out;
  flush(out, true);
  if (state_ == InTool && !tool_json_.empty()) {  // cut off mid-call: report what there is
    auto ev = push(t_end);
    out.insert(out.end(), ev.begin(), ev.end());
  }
  return out;
}

}  // namespace inkling
