#include "qwen4/chat.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <stdexcept>

namespace inkling::qwen4 {

using ojson = nlohmann::ordered_json;

namespace {

const char* kImStart = "<|im_start|>";
const char* kImEnd = "<|im_end|>";

// Python's str.isspace for one code point.
bool py_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 ||
         c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
         c == 0x202F || c == 0x205F || c == 0x3000;
}

// Decode the UTF-8 code point starting at s[i]; sets n to its length.
uint32_t cp_at(const std::string& s, size_t i, size_t& n) {
  unsigned char c = s[i];
  if (c < 0x80) return n = 1, c;
  if ((c >> 5) == 6 && i + 1 < s.size()) return n = 2, ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
  if ((c >> 4) == 14 && i + 2 < s.size())
    return n = 3, ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
  if ((c >> 3) == 30 && i + 3 < s.size())
    return n = 4, ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) |
                      (s[i + 3] & 0x3F);
  return n = 1, c;
}

// Python's str.lstrip(), str.rstrip(), str.strip().
std::string py_lstrip(const std::string& s) {
  size_t a = 0, n = 0;
  while (a < s.size() && py_space(cp_at(s, a, n))) a += n;
  return s.substr(a);
}
std::string py_rstrip(const std::string& s) {
  size_t b = s.size(), n = 0;
  while (b > 0) {
    size_t p = b - 1;  // start of the last code point
    while (p > 0 && (static_cast<unsigned char>(s[p]) & 0xC0) == 0x80) --p;
    if (!py_space(cp_at(s, p, n))) break;
    b = p;
  }
  return s.substr(0, b);
}
std::string py_strip(const std::string& s) { return py_rstrip(py_lstrip(s)); }

void py_string(std::string& out, const std::string& s) {
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          out += b;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  out += '"';
}

void py_dump(std::string& out, const ojson& v) {
  if (v.is_object()) {
    out += '{';
    bool first = true;
    for (auto& [k, x] : v.items()) {
      if (!first) out += ", ";
      first = false;
      py_string(out, k);
      out += ": ";
      py_dump(out, x);
    }
    out += '}';
  } else if (v.is_array()) {
    out += '[';
    for (size_t i = 0; i < v.size(); ++i) {
      if (i) out += ", ";
      py_dump(out, v[i]);
    }
    out += ']';
  } else if (v.is_string()) {
    py_string(out, v.get<std::string>());
  } else if (v.is_boolean()) {
    out += v.get<bool>() ? "true" : "false";
  } else if (v.is_null()) {
    out += "null";
  } else {
    out += v.dump();  // numbers: shortest round-trip, as Python's repr
  }
}

std::string as_text(const ojson& v) { return v.is_string() ? v.get<std::string>() : py_json(v); }

// The encoder's segment list, tokenized as it goes: scaffolding recognizes control tokens, data
// does not (so user text cannot forge them).
struct Out {
  const Tokenizer& tok;
  std::vector<int> ids;
  void sp(const std::string& t) { add(tok.encode(t, true)); }
  void dt(const std::string& t) { add(tok.encode(t, false)); }
  void add(const std::vector<int>& v) { ids.insert(ids.end(), v.begin(), v.end()); }

  void tools(const ojson& list) {
    sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (auto& t : list) {
      ojson norm;
      if (t.is_object() && t.value("type", "") == "function" && t.contains("function")) norm = t;
      else if (t.is_object() && t.contains("function"))
        norm = {{"type", "function"}, {"function", t["function"]}};
      else if (t.is_object()) norm = {{"type", "function"}, {"function", t}};
      else throw std::runtime_error("unsupported tool spec");
      dt(py_json(norm));
      sp("\n");
    }
    sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp("<tool_call>\n");
    dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
       "</parameter>\n</function>\n");
    sp("</tool_call>");
  }

  void system(const std::string& content, const ojson* tools_list) {
    sp(std::string(kImStart) + "system\n");
    dt(content);
    if (tools_list) {
      if (!content.empty()) sp("\n\n");
      tools(*tools_list);
    }
    sp(std::string(kImEnd) + "\n");
  }

  // A message's content as data: one segment per text part (the encoder's segment boundaries).
  void content(const ChatMessage& m) {
    if (m.content_parts.empty()) return dt(m.content);
    for (auto& p : m.content_parts) dt(p);
  }

  void call(const ToolCall& tc) {
    std::string body = "<function=" + tc.name + ">\n";
    for (auto& [k, v] : tc.args.items())
      body += "<parameter=" + k + ">\n" + as_text(v) + "\n</parameter>\n";
    body += "</function>\n";
    sp("<tool_call>\n");
    dt(body);
    sp("</tool_call>");
  }

  void assistant(const ChatMessage& m) {
    sp(std::string(kImStart) + "assistant\n");
    sp("<think>");
    dt(py_strip(m.reasoning));
    sp("</think>");
    // Only the outer edges of the content are stripped: the first non-empty part's start and
    // the last non-empty part's end.
    auto parts = m.content_parts.empty() ? std::vector<std::string>{m.content} : m.content_parts;
    for (auto& p : parts)
      if (!p.empty()) {
        p = py_lstrip(p);
        if (!p.empty()) break;
      }
    for (auto it = parts.rbegin(); it != parts.rend(); ++it)
      if (!it->empty()) {
        *it = py_rstrip(*it);
        if (!it->empty()) break;
      }
    for (auto& p : parts) dt(p);
    for (auto& tc : m.tool_calls) call(tc);
    sp(kImEnd);
    sp("\n");
  }

  void generation_prompt(const std::string& effort) {
    sp(std::string(kImStart) + "assistant\n");
    sp("<think>");
    if (effort == "off") sp("</think>");
  }
};

// Each run of tool results in the order of the calls it answers (matched by id); a run with an
// unknown id stays as it is.
std::vector<ChatMessage> reorder_tool_results(const std::vector<ChatMessage>& in) {
  std::vector<ChatMessage> out;
  std::map<std::string, std::pair<int, std::string>> index;  // id -> (position, name)
  for (size_t i = 0; i < in.size();) {
    auto& m = in[i];
    if (m.role == "assistant") {
      index.clear();
      for (size_t p = 0; p < m.tool_calls.size(); ++p)
        if (!m.tool_calls[p].id.empty() && !index.count(m.tool_calls[p].id))
          index[m.tool_calls[p].id] = {static_cast<int>(p) + 1, m.tool_calls[p].name};
    }
    if (m.role != "tool") {
      out.push_back(m);
      ++i;
      continue;
    }
    std::vector<std::pair<int, size_t>> run;  // (position, offset)
    bool unresolved = false;
    size_t start = i;
    for (; i < in.size() && in[i].role == "tool"; ++i) {
      auto it = in[i].tool_call_id.empty() ? index.end() : index.find(in[i].tool_call_id);
      if (it == index.end()) unresolved = true;
      run.push_back({it == index.end() ? 0 : it->second.first, i - start});
    }
    if (!unresolved) std::stable_sort(run.begin(), run.end());
    for (auto& [pos, off] : run) out.push_back(in[start + off]);
  }
  return out;
}

}  // namespace

std::string py_json(const ojson& v) {
  std::string out;
  py_dump(out, v);
  return out;
}

void Chat::check_effort(const std::string& e) const {
  if (e != "off" && e != "low" && e != "high" && e != "xhigh")
    throw std::runtime_error("unknown reasoning effort: " + e);
}

std::vector<int> Chat::render(const std::vector<ChatMessage>& messages, const std::string& effort,
                              const ojson& tools) const {
  check_effort(effort);
  Out o{tok_};
  bool has_tools = tools.is_array() && !tools.empty();
  // The effort line is a system turn of its own, first; the tools block joins it.
  o.system("Reasoning effort is set to " + effort + ".", has_tools ? &tools : nullptr);
  for (auto& m : reorder_tool_results(messages)) {
    if (m.role == "system") {
      o.sp(std::string(kImStart) + "system\n");
      o.content(m);
      o.sp(std::string(kImEnd) + "\n");
    } else if (m.role == "user") {
      o.sp(std::string(kImStart) + "user\n");
      o.content(m);
      o.sp(std::string(kImEnd) + "\n");
    } else if (m.role == "tool") {
      o.sp(std::string(kImStart) + "tool\n");
      o.content(m);
      o.sp("\n" + std::string(kImEnd) + "\n");
    } else if (m.role == "assistant") {
      o.assistant(m);
    } else {
      throw std::runtime_error("unsupported message role: " + m.role);
    }
  }
  o.generation_prompt(effort);
  return o.ids;
}

std::vector<int> Chat::user_turn(const std::vector<int>& context, const std::string& text,
                                 const std::string& effort) const {
  Out o{tok_};
  if (context.empty()) {
    o.system("Reasoning effort is set to " + effort + ".", nullptr);
  } else {
    if (context.back() != tok_.special(kImEnd)) o.sp(kImEnd);  // the last answer was cut off
    o.sp("\n");
  }
  o.sp(std::string(kImStart) + "user\n");
  o.dt(text);
  o.sp(std::string(kImEnd) + "\n");
  o.generation_prompt(effort);
  return o.ids;
}

std::unique_ptr<OutputParser> Chat::parser(const std::vector<int>& prompt) const {
  bool thinking = !prompt.empty() && prompt.back() == tok_.special("<think>");
  return std::make_unique<Parser>(tok_, thinking);
}

Parser::Parser(const Tokenizer& tok, bool thinking)
    : tok_(tok), state_(thinking ? InThinking : InText) {
  t_think_o = tok.special("<think>");
  t_think_c = tok.special("</think>");
  t_call_o = tok.special("<tool_call>");
  t_call_c = tok.special("</tool_call>");
}

// Hand out buf_ up to its last complete UTF-8 character (all: everything).
void Parser::flush(std::vector<Event>& out, bool all) {
  if (buf_.empty() || state_ == InTool) return;
  size_t n = buf_.size();
  if (!all) {
    size_t i = n;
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
  if (!thinking && !text_started_) {  // the answer's leading whitespace (the encoder strips it)
    size_t k = piece.find_first_not_of(" \t\r\n");
    if (k == std::string::npos) return;
    piece.erase(0, k);
    text_started_ = true;
  }
  (thinking ? msg_.reasoning : msg_.content) += piece;
  out.push_back({thinking ? Thinking : Text, piece, {}});
}

std::vector<OutputParser::Event> Parser::push(int id) {
  std::vector<Event> out;
  if (id == t_think_c && state_ == InThinking) {
    flush(out, true);
    state_ = InText;
    return out;
  }
  if (id == t_call_o) {
    flush(out, true);
    state_ = InTool;
    call_.clear();
    return out;
  }
  if (id == t_call_c && state_ == InTool) {
    // "\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n...</function>\n"
    ToolCall tc;
    tc.id = "call_" + std::to_string(++calls_);
    size_t f = call_.find("<function=");
    if (f != std::string::npos) {
      size_t e = call_.find('>', f);
      tc.name = call_.substr(f + 10, e - f - 10);
      size_t p = e;
      while ((p = call_.find("<parameter=", p)) != std::string::npos) {
        size_t ke = call_.find('>', p);
        std::string key = call_.substr(p + 11, ke - p - 11);
        size_t vs = ke + 1;
        if (vs < call_.size() && call_[vs] == '\n') ++vs;
        size_t ve = call_.find("\n</parameter>", vs);
        if (ve == std::string::npos) break;
        std::string val = call_.substr(vs, ve - vs);
        try {
          tc.args[key] = ojson::parse(val);
        } catch (const std::exception&) {
          tc.args[key] = val;
        }
        p = ve + 13;
      }
    }
    msg_.tool_calls.push_back(tc);
    out.push_back({Tool, {}, tc});
    state_ = InText;
    return out;
  }
  if (tok_.is_special(id)) return out;  // <|im_end|> and other control tokens
  std::string bytes = tok_.piece(id);
  if (state_ == InTool) {
    call_ += bytes;
    return out;
  }
  buf_ += bytes;
  flush(out, false);
  return out;
}

std::vector<OutputParser::Event> Parser::finish() {
  std::vector<Event> out;
  flush(out, true);
  return out;
}

}  // namespace inkling::qwen4
