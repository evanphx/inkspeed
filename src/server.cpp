// OpenAI-compatible HTTP server: `inkspeed server` (or the binary named inkspeed-server).
//
//   POST /v1/chat/completions   messages, stream, max_tokens / max_completion_tokens,
//                               temperature, reasoning_effort, tools (function calling)
//   GET  /v1/models, /health
//
// Thinking comes back as `reasoning_content` (as DeepSeek's API does). One request runs at a
// time, on the main thread (where the model was loaded). The context of the last request is
// kept: a request whose rendered tokens extend it (the same conversation plus new messages, with
// the assistant's reasoning_content sent back) only prefills the new part; anything else starts
// over.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <future>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

#include "frontends.h"

namespace inkling {

// (ordered: tool schemas and arguments keep the client's key order, which some chat formats
// render as is)
using json = nlohmann::ordered_json;
using ojson = nlohmann::ordered_json;

namespace {

struct HttpError : std::runtime_error {
  int status;
  HttpError(int s, const std::string& m) : std::runtime_error(m), status(s) {}
};

struct Request {
  std::string method, path, body;
};

bool send_all(int fd, const std::string& s) {
  size_t off = 0;
  while (off < s.size()) {
    ssize_t n = ::send(fd, s.data() + off, s.size() - off, 0);
    if (n <= 0) return false;
    off += n;
  }
  return true;
}

const char* reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    default: return "Internal Server Error";
  }
}

void respond(int fd, int status, const json& body) {
  std::string b = body.dump();
  send_all(fd, "HTTP/1.1 " + std::to_string(status) + " " + reason(status) +
                   "\r\nContent-Type: application/json\r\nContent-Length: " +
                   std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
}

json error_body(const std::string& msg, const char* type = "invalid_request_error") {
  return {{"error", {{"message", msg}, {"type", type}}}};
}

bool read_request(int fd, Request& r) {
  std::string data;
  char buf[65536];
  size_t head_end;
  while ((head_end = data.find("\r\n\r\n")) == std::string::npos) {
    if (data.size() > (1 << 20)) throw HttpError(413, "headers too large");
    ssize_t n = ::recv(fd, buf, sizeof buf, 0);
    if (n <= 0) return false;
    data.append(buf, n);
  }
  std::string head = data.substr(0, head_end);
  size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) throw HttpError(400, "bad request line");
  r.method = head.substr(0, sp1);
  r.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
  if (auto q = r.path.find('?'); q != std::string::npos) r.path.resize(q);
  size_t length = 0;
  size_t pos = head.find("\r\n");
  while (pos != std::string::npos) {
    size_t next = head.find("\r\n", pos + 2);
    std::string line = head.substr(pos + 2, next == std::string::npos ? std::string::npos : next - pos - 2);
    size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string k = line.substr(0, colon);
      for (auto& c : k) c = std::tolower(c);
      if (k == "content-length") length = std::stoull(line.substr(colon + 1));
      if (k == "transfer-encoding") throw HttpError(400, "chunked request bodies are not supported");
    }
    pos = next;
  }
  if (length > (256u << 20)) throw HttpError(413, "request body too large");
  r.body = data.substr(head_end + 4);
  while (r.body.size() < length) {
    ssize_t n = ::recv(fd, buf, std::min(sizeof buf, length - r.body.size()), 0);
    if (n <= 0) return false;
    r.body.append(buf, n);
  }
  r.body.resize(length);
  return true;
}

std::string content_text(const json& c) {
  if (c.is_null()) return "";
  if (c.is_string()) return c.get<std::string>();
  if (!c.is_array()) throw HttpError(400, "message content must be a string or an array of parts");
  std::string out;
  for (auto& part : c) {
    if (part.is_string()) {
      out += part.get<std::string>();
      continue;
    }
    std::string type = part.value("type", "text");
    if (type == "text" || type == "input_text") out += part.value("text", "");
    else throw HttpError(400, "unsupported content part: " + type + " (inkspeed is text only)");
  }
  return out;
}

}  // namespace

std::vector<ChatMessage> parse_messages(const nlohmann::ordered_json& msgs) {
  if (!msgs.is_array() || msgs.empty()) throw HttpError(400, "messages must be a non-empty array");
  std::vector<ChatMessage> out;
  for (auto& m : msgs) {
    ChatMessage c;
    c.role = m.value("role", "");
    if (c.role == "developer") c.role = "system";
    if (c.role != "system" && c.role != "user" && c.role != "assistant" && c.role != "tool")
      throw HttpError(400, "unknown message role: " + c.role);
    c.content = content_text(m.contains("content") ? m["content"] : json());
    if (m.contains("content") && m["content"].is_array())
      for (auto& part : m["content"])
        c.content_parts.push_back(part.is_string() ? part.get<std::string>() : part.value("text", ""));
    if (m.contains("reasoning_content") && m["reasoning_content"].is_string())
      c.reasoning = m["reasoning_content"];
    else if (m.contains("reasoning") && m["reasoning"].is_string())
      c.reasoning = m["reasoning"];
    if (m.contains("name") && m["name"].is_string()) c.name = m["name"];
    if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
      for (auto& tc : m["tool_calls"]) {
        ToolCall t;
        t.id = tc.value("id", "");
        auto& fn = tc.at("function");
        t.name = fn.at("name");
        if (fn.contains("arguments")) {
          auto& a = fn["arguments"];
          t.args = a.is_string() ? (a.get<std::string>().empty() ? ojson::object()
                                                                 : ojson::parse(a.get<std::string>()))
                                 : ojson(a);
        }
        c.tool_calls.push_back(t);
      }
    }
    if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) c.tool_call_id = m["tool_call_id"];
    if (c.role == "tool" && c.name.empty() && m.contains("tool_call_id")) {
      std::string id = m["tool_call_id"];
      for (auto& prev : out)
        for (auto& tc : prev.tool_calls)
          if (tc.id == id) c.name = tc.name;
    }
    out.push_back(std::move(c));
  }
  return out;
}

namespace {

json tool_call_json(const ToolCall& tc, int index) {
  json j = {{"id", tc.id}, {"type", "function"},
            {"function", {{"name", tc.name}, {"arguments", tc.args.dump()}}}};
  if (index >= 0) j["index"] = index;
  return j;
}

class Server {
 public:
  Server(Engine& e, const ServerOptions& o) : e_(e), o_(o), session_(e) {}

  void handle(int fd) {
    try {
      Request r;
      if (!read_request(fd, r)) return;
      if (r.path == "/health") return respond(fd, 200, {{"status", "ok"}});
      if (r.path == "/v1/models" || r.path == "/models") {
        return respond(fd, 200, {{"object", "list"},
                                 {"data", json::array({{{"id", o_.model_name},
                                                        {"object", "model"},
                                                        {"created", 0},
                                                        {"owned_by", "inkspeed"}}})}});
      }
      if (r.path == "/v1/chat/completions" || r.path == "/chat/completions") {
        if (r.method != "POST") throw HttpError(405, "use POST");
        json body;
        try {
          body = json::parse(r.body);
        } catch (const std::exception& ex) {
          throw HttpError(400, std::string("invalid JSON: ") + ex.what());
        }
        // The model runs on the main thread only (where it was loaded); connections wait their turn.
        return run_on_engine([&] { chat(fd, body); });
      }
      throw HttpError(404, "no route for " + r.method + " " + r.path);
    } catch (const HttpError& ex) {
      respond(fd, ex.status, error_body(ex.what()));
    } catch (const std::exception& ex) {
      respond(fd, 500, error_body(ex.what(), "server_error"));
    }
  }

  // The main thread: run queued generations, one at a time.
  [[noreturn]] void work() {
    while (true) {
      std::packaged_task<void()> job;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return !jobs_.empty(); });
        job = std::move(jobs_.front());
        jobs_.pop_front();
      }
      job();
    }
  }

 private:
  void run_on_engine(std::function<void()> f) {
    std::packaged_task<void()> job(std::move(f));
    auto done = job.get_future();
    {
      std::lock_guard<std::mutex> l(mu_);
      jobs_.push_back(std::move(job));
    }
    cv_.notify_one();
    done.get();  // (rethrows what the job threw)
  }

  void chat(int fd, const json& body) {
    auto messages = parse_messages(body.value("messages", json()));
    std::string effort = e_.chat->default_effort();
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
      auto& re = body["reasoning_effort"];
      effort = re.is_string() ? re.get<std::string>() : re.dump();
    }
    try {
      e_.chat->check_effort(effort);
    } catch (const std::exception& ex) {
      throw HttpError(400, ex.what());
    }
    int max_new = o_.default_max_tokens;
    for (const char* k : {"max_completion_tokens", "max_tokens"})
      if (body.contains(k) && body[k].is_number_integer()) max_new = body[k];
    if (max_new < 1) throw HttpError(400, "max_tokens must be positive");
    float temp = body.contains("temperature") && body["temperature"].is_number()
                     ? body["temperature"].get<float>() : 1.0f;
    bool stream = body.value("stream", false);
    bool usage_chunk = stream && body.contains("stream_options") &&
                       body["stream_options"].value("include_usage", false);
    json tools = body.contains("tools") ? body["tools"] : json();
    if (body.value("n", 1) != 1) throw HttpError(400, "n must be 1");

    auto prompt = e_.chat->render(messages, effort, tools);
    std::string id = "chatcmpl-" + std::to_string(++counter_);
    long created = static_cast<long>(time(nullptr));
    auto parser = e_.chat->parser(prompt);
    bool alive = true;
    int tool_index = 0;

    auto chunk = [&](const json& delta, const json& finish) {
      json c = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created},
                {"model", o_.model_name},
                {"choices", json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}})}};
      if (alive) alive = send_all(fd, "data: " + c.dump() + "\n\n");
    };
    auto send_events = [&](const std::vector<OutputParser::Event>& evs) {
      if (!stream) return;
      for (auto& ev : evs) {
        if (ev.part == OutputParser::Thinking) chunk({{"reasoning_content", ev.text}}, nullptr);
        else if (ev.part == OutputParser::Text) chunk({{"content", ev.text}}, nullptr);
        else chunk({{"tool_calls", json::array({tool_call_json(ev.call, tool_index++)})}}, nullptr);
      }
    };
    if (stream) {
      alive = send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                           "Cache-Control: no-cache\r\nConnection: close\r\n\r\n");
      chunk({{"role", "assistant"}, {"content", ""}}, nullptr);
    }
    auto st = session_.generate(prompt, max_new, temp, [&](int tokid) {
      send_events(parser->push(tokid));
      return alive;
    });
    send_events(parser->finish());
    auto msg = parser->message();
    std::string finish = st.finish == "length" ? "length"
                         : !msg.tool_calls.empty() ? "tool_calls" : "stop";
    int completion = st.new_tokens;
    json usage = {{"prompt_tokens", st.prompt_tokens}, {"completion_tokens", completion},
                  {"total_tokens", st.prompt_tokens + completion},
                  {"prompt_tokens_details", {{"cached_tokens", st.reused_tokens}}}};
    fprintf(stderr, "[inkspeed-server] %s: prompt %d (%d cached) | %d tokens in %.2fs (%.1f tok/s) | %s\n",
            id.c_str(), st.prompt_tokens, st.reused_tokens, completion, st.decode_s,
            st.decode_s > 0 ? completion / st.decode_s : 0.0, st.finish.c_str());
    if (stream) {
      chunk(json::object(), finish);
      if (usage_chunk && alive) {
        json c = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created},
                  {"model", o_.model_name}, {"choices", json::array()}, {"usage", usage}};
        alive = send_all(fd, "data: " + c.dump() + "\n\n");
      }
      if (alive) send_all(fd, "data: [DONE]\n\n");
      return;
    }
    json m = {{"role", "assistant"}, {"content", msg.content}};
    if (!msg.reasoning.empty()) m["reasoning_content"] = msg.reasoning;
    if (!msg.tool_calls.empty()) {
      m["tool_calls"] = json::array();
      for (auto& tc : msg.tool_calls) m["tool_calls"].push_back(tool_call_json(tc, -1));
      if (msg.content.empty()) m["content"] = nullptr;
    }
    respond(fd, 200, {{"id", id}, {"object", "chat.completion"}, {"created", created},
                      {"model", o_.model_name},
                      {"choices", json::array({{{"index", 0}, {"message", m}, {"finish_reason", finish}}})},
                      {"usage", usage}});
  }

  Engine& e_;
  const ServerOptions& o_;
  Session session_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::packaged_task<void()>> jobs_;
  std::atomic<long> counter_{0};
};

}  // namespace

int run_server(Engine& e, const ServerOptions& o) {
  signal(SIGPIPE, SIG_IGN);
  int ls = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(o.port);
  if (inet_pton(AF_INET, o.host.c_str(), &addr.sin_addr) != 1) {
    fprintf(stderr, "inkspeed-server: bad host %s (an IPv4 address)\n", o.host.c_str());
    return 2;
  }
  if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || listen(ls, 64) != 0) {
    perror("inkspeed-server: bind");
    return 1;
  }
  fprintf(stderr, "[inkspeed-server] listening on http://%s:%d/v1 (model \"%s\")\n", o.host.c_str(),
          o.port, o.model_name.c_str());
  if (o.host != "127.0.0.1")
    fprintf(stderr, "[inkspeed-server] note: there is no authentication; anyone who can reach this "
                    "address can use it\n");
  static Server server(e, o);
  std::thread([ls] {
    int on = 1;
    while (true) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
      std::thread([fd] {
        server.handle(fd);
        close(fd);
      }).detach();
    }
  }).detach();
  server.work();
}

}  // namespace inkling
