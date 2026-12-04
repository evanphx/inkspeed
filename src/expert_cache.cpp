#include "expert_cache.h"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <thread>

namespace inkling {

namespace {
ExpertCache* g_cache = nullptr;
using json = nlohmann::json;
}  // namespace

ExpertCache* expert_cache() { return g_cache; }
void set_expert_cache(ExpertCache* c) { g_cache = c; }

int expert_slots_requested() {
  static int v = [] {
    if (const char* e = std::getenv("INKSPEED_EXPERT_SLOTS")) return std::atoi(e);
    if (const char* e = std::getenv("INKSPEED_LOWMEM")) return std::atoi(e) ? 48 : 0;
    return 0;
  }();
  return v;
}

ExpertCache::ExpertCache(const std::string& dir, int layers, int slots, mx::Dtype scale_dtype)
    : slots_(slots) {
  std::ifstream in(dir + "/model.safetensors.index.json");
  json index = json::parse(in)["weight_map"];
  std::map<std::string, std::pair<int, json>> headers;  // shard -> (fd, header)
  auto header = [&](const std::string& shard) -> std::pair<int, json>& {
    auto it = headers.find(shard);
    if (it != headers.end()) return it->second;
    std::string path = dir + "/" + shard;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("expert cache: cannot open " + path);
    fds_.push_back(fd);
    uint64_t n = 0;
    if (pread(fd, &n, 8, 0) != 8) throw std::runtime_error("expert cache: bad header " + path);
    std::string h(n, '\0');
    if (pread(fd, h.data(), n, 8) != static_cast<ssize_t>(n)) throw std::runtime_error("expert cache: bad header");
    json j = json::parse(h);
    j["__base"] = 8 + n;
    return headers.emplace(shard, std::make_pair(fd, j)).first->second;
  };
  const char* names[4] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
  L_.resize(layers);
  for (int l = 0; l < layers; ++l) {
    auto& L = L_[l];
    for (int t = 0; t < 4; ++t) {
      std::string key = "model.llm.layers." + std::to_string(l) + ".mlp.experts." + names[t];
      auto& [fd, h] = header(index.at(key).get<std::string>());
      auto& e = h.at(key);
      uint64_t b0 = e["data_offsets"][0], b1 = e["data_offsets"][1];
      uint64_t base = h["__base"];
      if ((b1 - b0) % 128) throw std::runtime_error("expert cache: odd tensor " + key);
      L.src[t] = {fd, base + b0, (b1 - b0) / 128};
      bool codes = t % 2 == 0;
      int elems = static_cast<int>(slots * L.src[t].bytes / (codes ? 4 : 1));
      auto b = mx::zeros({elems}, codes ? mx::uint32 : scale_dtype);
      mx::eval(b);
      L.buf.push_back(b);
    }
    L.expert_in.assign(slots, -1);
    L.last_use.assign(slots, 0);
  }
  double gb = 0;
  for (auto& L : L_)
    for (auto& b : L.buf) gb += b.nbytes() / 1e9;
  fprintf(stderr, "[inkspeed] low-memory mode: %d expert slots a layer (%.2f GB of experts)\n",
          slots, gb);
}

ExpertCache::~ExpertCache() {
  for (int fd : fds_) close(fd);
}

mx::array ExpertCache::ensure(int layer, const std::vector<uint32_t>& experts) {
  auto& L = L_[layer];
  ++tick_;
  std::vector<int> want;
  for (uint32_t e : experts) {
    if (e >= 128) throw std::runtime_error("expert cache: bad expert id");
    bool dup = false;
    for (int w : want) dup |= w == static_cast<int>(e);
    if (!dup) want.push_back(e);
  }
  if (static_cast<int>(want.size()) > slots_)
    throw std::runtime_error("expert cache: a visit routes to more experts than there are slots");
  std::vector<std::pair<int, int>> loads;  // (expert, slot)
  for (int e : want) {
    ++lookups_;
    int s = L.slot_of[e];
    if (s >= 0) {
      L.last_use[s] = tick_;
      continue;
    }
    // a free slot, else the least recently used one not routed to in this visit
    int best = -1;
    for (int c = 0; c < slots_; ++c) {
      if (L.expert_in[c] < 0) { best = c; break; }
      if (L.last_use[c] == tick_) continue;
      if (best < 0 || L.last_use[c] < L.last_use[best]) best = c;
    }
    if (L.expert_in[best] >= 0) L.slot_of[L.expert_in[best]] = -1;
    L.expert_in[best] = e;
    L.slot_of[e] = best;
    L.last_use[best] = tick_;
    loads.push_back({e, best});
  }
  if (!loads.empty()) {
    auto t0 = std::chrono::steady_clock::now();
    // One reader per (expert, tensor); the GPU is idle here (the caller just synchronized).
    std::vector<std::thread> th;
    for (auto [e, s] : loads)
      for (int t = 0; t < 4; ++t)
        th.emplace_back([&, e = e, s = s, t] {
          auto& src = L.src[t];
          auto* dst = const_cast<uint8_t*>(L.buf[t].data<uint8_t>()) + s * src.bytes;
          uint64_t done = 0;
          while (done < src.bytes) {
            ssize_t r = pread(src.fd, dst + done, src.bytes - done, src.offset + e * src.bytes + done);
            if (r <= 0) throw std::runtime_error("expert cache: read failed");
            done += r;
          }
        });
    for (auto& t : th) t.join();
    misses_ += loads.size();
    for (int t = 0; t < 4; ++t) bytes_ += loads.size() * L.src[t].bytes;
    load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::vector<int32_t> table(128);
  for (int e = 0; e < 128; ++e) table[e] = std::max(0, L.slot_of[e]);
  return mx::array(table.data(), {128}, mx::int32);
}

void ExpertCache::report() const {
  if (!lookups_) return;
  fprintf(stderr, "[expert cache] %llu lookups, hit %.1f%% | loaded %.2f GB in %.2f s (%.1f GB/s)\n",
          (unsigned long long)lookups_, 100.0 * (lookups_ - misses_) / lookups_, bytes_ / 1e9,
          load_s_, load_s_ > 0 ? bytes_ / 1e9 / load_s_ : 0.0);
}

}  // namespace inkling
