#include "expert_cache.h"

#include "files.h"

#include <fcntl.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace inkling {

namespace {
ExpertCache* g_cache = nullptr;
using json = nlohmann::json;
}  // namespace

ExpertCache* expert_cache() { return g_cache; }
void set_expert_cache(ExpertCache* c) { g_cache = c; }

namespace {
// Physical memory and what is available now (free + inactive + purgeable + speculative pages),
// in bytes. INKSPEED_ASSUME_MEM_GB=N pretends both are N GB (to test the automatic choice).
std::pair<double, double> memory_bytes() {
  if (const char* e = std::getenv("INKSPEED_ASSUME_MEM_GB")) {
    double b = std::atof(e) * 1e9;
    return {b, b};
  }
  uint64_t total = 0;
  size_t len = sizeof(total);
  sysctlbyname("hw.memsize", &total, &len, nullptr, 0);
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  double avail = static_cast<double>(total);
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm),
                        &count) == KERN_SUCCESS) {
    vm_size_t page = 0;
    host_page_size(mach_host_self(), &page);
    avail = static_cast<double>(vm.free_count + vm.inactive_count + vm.purgeable_count +
                                vm.speculative_count) * page;
  }
  return {static_cast<double>(total), avail};
}
}  // namespace

SlotPolicy inkling_slot_policy() {
  // normal mode peaks near 17 GB; MTPLX's floor for this pack is 24 GiB; non-expert weights,
  // drafter and runtime ~2.5 GB; a slot in each of 24 layers is 24 x 4.48 MB
  return {"Inkling", 17e9, 24.0 * (1ull << 30), 2.5e9, 24 * 4.48e6, 32, 96, 48};
}

SlotPolicy qwen4_slot_policy() {
  // normal mode peaks at ~23.2 GB (20.2 resident + activations); non-expert weights (1.7 GB),
  // the MTP head (0.5 GB, resident) and runtime ~2.6 GB; a slot in each of 40 layers is
  // 40 x 1.77 MB. Past ~160 slots the hit rate stops climbing (bench/routesim.py).
  return {"Qwen4", 23.2e9, 32.0 * (1ull << 30), 2.6e9, 40 * 1.77e6, 32, 160, 96};
}

namespace {
SlotPolicy& policy() {
  static SlotPolicy p = inkling_slot_policy();
  return p;
}
}  // namespace

void set_slot_policy(const SlotPolicy& p) { policy() = p; }

// Experts kept per layer (0 = all resident). Explicit settings win: INKSPEED_EXPERT_SLOTS=N,
// INKSPEED_LOWMEM=1 (the policy's count) or 0 (off). Otherwise the mode turns on by itself when
// the machine is under the policy's size or normal mode's peak (+2 GB) isn't available now,
// with as many slots as half the memory affords, in the policy's range.
int expert_slots_requested() {
  static int v = [] {
    const SlotPolicy& p = policy();
    if (const char* e = std::getenv("INKSPEED_EXPERT_SLOTS")) return std::atoi(e);
    if (const char* e = std::getenv("INKSPEED_LOWMEM")) return std::atoi(e) ? p.forced : 0;
    auto [total, avail] = memory_bytes();
    const double headroom = 2e9;
    if (total >= p.min_total && avail >= p.normal_peak + headroom) return 0;
    // Budget: what's available, but at most half the machine (the OS and other apps keep the
    // rest), minus what stays resident besides the experts.
    double budget = std::min(avail, total / 2) - p.fixed;
    int slots = std::clamp(static_cast<int>(budget / p.per_slot), p.lo, p.hi);
    fprintf(stderr,
            "[inkspeed] %.1f GB of memory, %.1f GB available: low-memory mode on, %d experts a "
            "layer (INKSPEED_LOWMEM=0 turns it off)\n",
            total / 1e9, avail / 1e9, slots);
    return slots;
  }();
  return v;
}

struct ExpertCache::Headers {
  ModelFiles& files;
  json index;
  std::map<std::string, std::pair<int, json>> by_shard;  // shard -> (fd, header)
  // The tensor's (fd, its first byte, its header entry).
  std::tuple<int, uint64_t, json> find(const std::string& key) {
    auto shard = index.at(key).get<std::string>();
    auto it = by_shard.find(shard);
    if (it == by_shard.end()) {
      auto sl = files.slice(shard);  // (the descriptor belongs to the model source)
      uint64_t n = 0;
      if (pread(sl.fd, &n, 8, sl.offset) != 8) throw std::runtime_error("expert cache: bad header " + sl.label);
      std::string h(n, '\0');
      if (pread(sl.fd, h.data(), n, sl.offset + 8) != static_cast<ssize_t>(n))
        throw std::runtime_error("expert cache: bad header");
      json j = json::parse(h);
      j["__base"] = sl.offset + 8 + n;
      it = by_shard.emplace(shard, std::make_pair(sl.fd, j)).first;
    }
    auto& [fd, h] = it->second;
    auto& e = h.at(key);
    return {fd, h["__base"].get<uint64_t>() + e["data_offsets"][0].get<uint64_t>(), e};
  }
};

void ExpertCache::finish(const char* what) {
  for (auto& L : L_) {
    L.slot_of.assign(experts_, -1);
    L.expert_in.assign(slots_, -1);
    L.last_use.assign(slots_, 0);
  }
  double gb = 0;
  for (auto& L : L_)
    for (auto& b : L.buf) gb += b.nbytes() / 1e9;
  fprintf(stderr, "[inkspeed] low-memory mode: %d expert slots a layer (%.2f GB of %s experts)\n",
          slots_, gb, what);
}

ExpertCache::ExpertCache(const std::string& dir, const std::vector<std::vector<std::string>>& keys,
                         int experts, int slots)
    : slots_(slots), experts_(experts) {
  auto& files = ModelFiles::at(dir);
  Headers hs{files, json::parse(files.text("model.safetensors.index.json"))["weight_map"], {}};
  static const std::map<std::string, mx::Dtype> dtypes = {
      {"U32", mx::uint32}, {"U8", mx::uint8}, {"BF16", mx::bfloat16}, {"F16", mx::float16},
      {"F32", mx::float32}};
  L_.resize(keys.size());
  for (size_t l = 0; l < keys.size(); ++l) {
    for (auto& key : keys[l]) {
      auto [fd, first, e] = hs.find(key);
      uint64_t n = e["data_offsets"][1].get<uint64_t>() - e["data_offsets"][0].get<uint64_t>();
      auto shape = e["shape"].get<std::vector<int>>();
      if (shape.empty() || shape[0] != experts || n % experts)
        throw std::runtime_error("expert cache: unexpected tensor " + key);
      L_[l].src.push_back({fd, first, n / experts});
      shape[0] = slots;
      auto b = mx::zeros(mx::Shape(shape.begin(), shape.end()), dtypes.at(e["dtype"].get<std::string>()));
      mx::eval(b);
      L_[l].buf.push_back(b);
    }
  }
  finish("the");
}

ExpertCache::ExpertCache(const std::string& dir, int layers, int slots, mx::Dtype scale_dtype)
    : slots_(slots) {
  auto& files = ModelFiles::at(dir);
  Headers hs{files, json::parse(files.text("model.safetensors.index.json"))["weight_map"], {}};
  const char* names[4] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
  L_.resize(layers);
  for (int l = 0; l < layers; ++l) {
    auto& L = L_[l];
    for (int t = 0; t < 4; ++t) {
      std::string key = "model.llm.layers." + std::to_string(l) + ".mlp.experts." + names[t];
      auto [fd, first, e] = hs.find(key);
      uint64_t b0 = e["data_offsets"][0], b1 = e["data_offsets"][1];
      if ((b1 - b0) % 128) throw std::runtime_error("expert cache: odd tensor " + key);
      L.src.push_back({fd, first, (b1 - b0) / 128});
      bool codes = t % 2 == 0;
      int elems = static_cast<int>(slots * L.src[t].bytes / (codes ? 4 : 1));
      auto b = mx::zeros({elems}, codes ? mx::uint32 : scale_dtype);
      mx::eval(b);
      L.buf.push_back(b);
    }
  }
  finish("Inkling");
}

ExpertCache::~ExpertCache() = default;

mx::array ExpertCache::ensure(int layer, const std::vector<uint32_t>& experts) {
  auto& L = L_[layer];
  ++tick_;
  std::vector<int> want;
  for (uint32_t e : experts) {
    if (e >= static_cast<uint32_t>(experts_)) throw std::runtime_error("expert cache: bad expert id");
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
      for (size_t t = 0; t < L.src.size(); ++t)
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
    for (auto& src : L.src) bytes_ += loads.size() * src.bytes;
    load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::vector<int32_t> table(experts_);
  for (int e = 0; e < experts_; ++e) table[e] = std::max(0, L.slot_of[e]);
  return mx::array(table.data(), {experts_}, mx::int32);
}

void ExpertCache::report() const {
  if (!lookups_) return;
  fprintf(stderr, "[expert cache] %llu lookups, hit %.1f%% | loaded %.2f GB in %.2f s (%.1f GB/s)\n",
          (unsigned long long)lookups_, 100.0 * (lookups_ - misses_) / lookups_, bytes_ / 1e9,
          load_s_, load_s_ > 0 ? bytes_ / 1e9 / load_s_ : 0.0);
}

}  // namespace inkling
