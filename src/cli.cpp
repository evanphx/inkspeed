// Interactive chat: `inkspeed` with no command. Multi-turn; the context (KV cache) is kept between
// turns, so a new turn only prefills what was added. Ctrl+C stops the answer being written.
#include <editline/readline.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "chat.h"
#include "frontends.h"

namespace inkling {

static std::atomic<bool> g_interrupt{false};
static void on_sigint(int) { g_interrupt = true; }

static const char* kHelp =
    "  /help              this list\n"
    "  /read FILE [text]  send a file's contents (with an optional question)\n"
    "  /reset             start a new conversation\n"
    "  /effort E          thinking effort: none minimal low medium high max, or 0..0.99\n"
    "  /temp T            sampling temperature (0 = greedy, fastest)\n"
    "  /thinking          show or hide the model's thinking\n"
    "  /ctx               tokens in context\n"
    "  /quit              exit (or Ctrl+D)\n"
    "  Ctrl+C stops the answer being written.\n";

namespace {

struct Turn {
  Engine& e;
  Session& s;
  ChatOptions& o;
  bool tty_out = isatty(1), tty_err = isatty(2);

  // Run one user message; returns false on a fatal error.
  void run(const std::string& text, bool oneshot) {
    auto& tok = e.tok;
    std::vector<int> prompt = s.context();
    if (!prompt.empty() && prompt.back() != e.eos) {  // the last answer was cut off: close it
      prompt.push_back(tok.special("<|end_message|>"));
      prompt.push_back(e.eos);
    }
    auto turn = render_user_turn(tok, text, prompt.empty(), o.effort);
    prompt.insert(prompt.end(), turn.begin(), turn.end());

    OutputParser parser(tok);
    // Thinking: dim on a terminal; in one-shot mode it goes to stderr so stdout is the answer.
    FILE* think_f = oneshot ? stderr : stdout;
    bool think_tty = oneshot ? tty_err : tty_out;
    OutputParser::Part shown = OutputParser::Text;
    bool any = false;
    auto show = [&](const OutputParser::Event& ev) {
      if (ev.part == OutputParser::Thinking) {
        if (!o.show_thinking) return;
        if (shown != OutputParser::Thinking && think_tty) fputs("\033[2m", think_f);
        fputs(ev.text.c_str(), think_f);
        fflush(think_f);
        shown = ev.part;
        return;
      }
      if (shown == OutputParser::Thinking) {
        if (think_tty) fputs("\033[0m", think_f);
        fputs("\n\n", think_f);
        fflush(think_f);
      }
      shown = ev.part;
      if (ev.part == OutputParser::Text) {
        std::string t = ev.text;
        if (!any) t.erase(0, t.find_first_not_of("\n"));  // (no leading blank lines)
        any = any || !t.empty();
        fputs(t.c_str(), stdout);
      } else {
        fprintf(stdout, "[tool call %s %s]\n", ev.call.name.c_str(), ev.call.args.dump().c_str());
      }
      fflush(stdout);
    };

    g_interrupt = false;
    struct sigaction sa {}, old {};
    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, &old);
    auto st = s.generate(prompt, o.max_new, o.temp, [&](int id) {
      for (auto& ev : parser.push(id)) show(ev);
      return !g_interrupt.load();
    });
    for (auto& ev : parser.finish()) show(ev);
    sigaction(SIGINT, &old, nullptr);
    if (shown == OutputParser::Thinking && think_tty) fputs("\033[0m", think_f);
    fputs("\n", stdout);
    fflush(stdout);
    if (st.finish == "cancelled") fputs("[stopped]\n", stderr);
    if (st.finish == "length") fputs("[reached the token limit]\n", stderr);
    double tps = st.decode_s > 0 ? st.new_tokens / st.decode_s : 0;
    fprintf(stderr, "%s[%d tokens, %.1f tok/s | prefill %d tokens in %.2fs | context %zu]%s\n",
            tty_err ? "\033[2m" : "", st.new_tokens, tps, st.prompt_tokens - st.reused_tokens,
            st.prefill_s, s.context().size(), tty_err ? "\033[0m" : "");
  }
};

std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

}  // namespace

int run_chat(Engine& e, ChatOptions o) {
  Session s(e);
  Turn t{e, s, o};
  if (!o.prompt.empty()) {
    t.run(o.prompt, /*oneshot=*/true);
    return 0;
  }
  fprintf(stderr, "Inkling 2 Mini. /help for commands, Ctrl+D to exit.\n");
  std::string hist = std::string(getenv("HOME") ? getenv("HOME") : ".") + "/.inkspeed_history";
  read_history(hist.c_str());
  while (true) {
    char* raw = readline(t.tty_out ? "\n\033[1m>\033[0m " : "> ");
    if (!raw) break;
    std::string line = trim(raw);
    free(raw);
    if (line.empty()) continue;
    add_history(line.c_str());
    write_history(hist.c_str());
    if (line[0] == '/') {
      std::istringstream in(line);
      std::string cmd, arg;
      in >> cmd;
      std::getline(in >> std::ws, arg);
      try {
        if (cmd == "/quit" || cmd == "/exit") break;
        if (cmd == "/help") {
          fputs(kHelp, stderr);
        } else if (cmd == "/reset") {
          s.reset();
          fputs("[new conversation]\n", stderr);
        } else if (cmd == "/effort") {
          effort_text(arg);  // (validates)
          o.effort = arg;
          fprintf(stderr, "[thinking effort %s from the next conversation]\n", arg.c_str());
        } else if (cmd == "/temp") {
          o.temp = std::stof(arg);
          fprintf(stderr, "[temperature %g]\n", o.temp);
        } else if (cmd == "/thinking") {
          o.show_thinking = !o.show_thinking;
          fprintf(stderr, "[thinking %s]\n", o.show_thinking ? "shown" : "hidden");
        } else if (cmd == "/ctx") {
          fprintf(stderr, "[%zu tokens in context]\n", s.context().size());
        } else if (cmd == "/read") {
          std::string file = arg.substr(0, arg.find(' '));
          std::string rest = file.size() < arg.size() ? trim(arg.substr(file.size())) : "";
          std::ifstream f(file);
          if (!f) {
            fprintf(stderr, "cannot read %s\n", file.c_str());
            continue;
          }
          std::stringstream body;
          body << f.rdbuf();
          std::string msg = "File " + file + ":\n```\n" + body.str() + "\n```";
          if (!rest.empty()) msg += "\n\n" + rest;
          t.run(msg, false);
        } else {
          fprintf(stderr, "unknown command %s (/help)\n", cmd.c_str());
        }
      } catch (const std::exception& ex) {
        fprintf(stderr, "error: %s\n", ex.what());
      }
      continue;
    }
    t.run(line, false);
  }
  return 0;
}

}  // namespace inkling
