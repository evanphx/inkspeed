#include "engine.h"

#include <stdexcept>

#include <nlohmann/json.hpp>

#include "chat.h"
#include "files.h"
#include "inkling_runner.h"
#include "qwen4/chat.h"
#include "qwen4/model.h"

namespace inkling {

std::unique_ptr<Engine> load_engine(const std::string& path, int depth, bool with_runner) {
  auto config = nlohmann::json::parse(ModelFiles::at(path).text("config.json"));
  std::string type = config.value("model_type", "");
  auto e = std::make_unique<Engine>();
  if (type == "inkling2_loop") {
    e->name = "inkling-2-mini";
    e->title = "Inkling 2 Mini";
    e->tok = std::make_unique<Tokenizer>(path);
    e->chat = std::make_unique<InklingChat>(*e->tok);
    if (with_runner) e->runner = std::make_unique<InklingRunner>(path, depth);
    e->stop = {e->tok->special("<|content_model_end_sampling|>")};
    return e;
  }
  if (type == "qwen4_moe") {
    e->name = "qwen4-35b-a3b";
    e->title = "Qwen4-35B-A3B";
    e->tok = std::make_unique<Tokenizer>(path);
    e->chat = std::make_unique<qwen4::Chat>(*e->tok);
    if (with_runner) e->runner = std::make_unique<qwen4::Runner>(path);
    e->stop = {e->tok->special("<|im_end|>"), e->tok->special("<|endoftext|>")};
    return e;
  }
  throw std::runtime_error(path + ": model type \"" + type + "\" is not supported");
}

}  // namespace inkling
