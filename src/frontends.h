// The user-facing programs on top of Session: the interactive chat (and one-shot -p) and the
// OpenAI-compatible HTTP server.
#pragma once
#include <string>

#include "session.h"

namespace inkling {

struct ChatOptions {
  std::string prompt;          // non-empty: answer it and exit (-p)
  std::string effort = "0.9";  // thinking effort (template default); --nothink = "0"
  float temp = 1.0f;           // the model's generation_config default
  int max_new = 32768;
  bool show_thinking = true;
};
int run_chat(Engine& e, ChatOptions o);

struct ServerOptions {
  std::string host = "127.0.0.1";
  int port = 8000;
  std::string model_name = "inkling-2-mini";
  int default_max_tokens = 32768;
};
int run_server(Engine& e, const ServerOptions& o);

}  // namespace inkling
