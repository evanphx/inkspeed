#include "weights.h"

#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace inkling {
namespace fs = std::filesystem;

static json read_json(const fs::path& p) {
  std::ifstream f(p);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  return json::parse(f);
}

mx::array linear(const mx::array& x, const Weight& W) {
  if (W.affine())
    return mx::quantized_matmul(x, W.w, *W.scales, W.biases, /*transpose=*/true, W.group_size,
                                W.bits, "affine");
  return mx::matmul(x, mx::transpose(W.w));
}

Checkpoint Checkpoint::load(const std::string& dir_s, bool include_draft) {
  fs::path dir(dir_s);
  Checkpoint ck;
  ck.dir = dir_s;
  ck.config = read_json(dir / "config.json");
  if (ck.config.value("model_type", "") != "inkling2_loop")
    throw std::runtime_error("expected an Inkling 2 Mini (inkling2_loop) checkpoint");
  ck.text = ck.config["text_config"];

  auto index = read_json(dir / "model.safetensors.index.json")["weight_map"];
  std::set<std::string> shards;
  for (auto& [k, v] : index.items()) shards.insert(v.get<std::string>());

  const std::string llm = "model.llm.";
  for (auto& shard : shards) {
    auto [arrays, meta] = mx::load_safetensors((dir / shard).string());
    for (auto& [k, a] : arrays) {
      if (k.rfind(llm, 0) != 0) continue;  // vision tower stays on disk
      ck.tensors.insert_or_assign(k.substr(llm.size()), a);
    }
  }
  if (ck.config.contains("mtplx_inkling_precision")) {
    for (auto& [k, v] : ck.config["mtplx_inkling_precision"].items()) {
      if (k.rfind(llm, 0) != 0) continue;
      ck.affine[k.substr(llm.size())] = {v["bits"].get<int>(), v["group_size"].get<int>()};
    }
  }

  // Trained activation precision of the routed experts, per layer.
  auto quant = read_json(dir / "hf_quant_config.json");
  std::unordered_map<std::string, std::string> modes;
  for (auto& g : quant["model"]["parameter_groups"]) {
    auto m = g["compute_dtype"].get<std::string>();
    if (m != "nvfp4" && m != "mxfp8") continue;
    for (auto& t : g["tensors"]) modes[t.get<std::string>()] = m;
  }
  int layers = ck.text["num_hidden_layers"];
  for (int i = 0; i < layers; ++i) {
    auto p = "model.llm.layers." + std::to_string(i) + ".mlp.experts.";
    auto a = modes.at(p + "w13_weight"), b = modes.at(p + "w2_weight");
    if (a != b) throw std::runtime_error("inconsistent expert precision in layer " + std::to_string(i));
    ck.expert_modes.push_back(a);
  }

  if (include_draft && fs::exists(dir / "mtp.safetensors")) {
    auto [arrays, meta] = mx::load_safetensors((dir / "mtp.safetensors").string());
    ck.draft = std::move(arrays);
  }
  return ck;
}

mx::array Checkpoint::take(const std::string& k) {
  auto it = tensors.find(k);
  if (it == tensors.end()) throw std::runtime_error("missing tensor: " + k);
  auto a = it->second;
  tensors.erase(it);
  return a;
}

Weight Checkpoint::take_weight(const std::string& k) {
  Weight W;
  W.w = take(k);
  if (auto it = affine.find(k); it != affine.end()) {
    W.scales = take(k + ".mtplx_scales");
    W.biases = take(k + ".mtplx_biases");
    W.bits = it->second.first;
    W.group_size = it->second.second;
  }
  return W;
}

}  // namespace inkling
