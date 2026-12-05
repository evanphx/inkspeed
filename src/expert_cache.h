// Low-memory mode (INKSPEED_EXPERT_SLOTS=N, or INKSPEED_LOWMEM=1 for 48): instead of all 128
// experts of every MoE layer (13.8 GB), each layer keeps N expert slots in GPU memory. A visit
// first routes, reads the routed experts back on the CPU, loads any missing ones from the
// safetensors shards straight into free or least-recently-used slots, and then runs the expert
// kernels through a 128-entry expert -> slot table.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace inkling {

class ExpertCache {
 public:
  // Inkling: dir: the pack; layers: MoE layer count; slots: experts kept per layer
  ExpertCache(const std::string& dir, int layers, int slots, mx::Dtype scale_dtype);
  // Any model: per layer, the safetensors names of its [experts, ...] tensors. Slot buffers are
  // [slots, ...] in each tensor's dtype (buffer(l, t)).
  ExpertCache(const std::string& dir, const std::vector<std::vector<std::string>>& keys,
              int experts, int slots);
  ~ExpertCache();
  // Make `experts` resident for `layer`; returns the expert -> slot table (int32 [experts]).
  mx::array ensure(int layer, const std::vector<uint32_t>& experts);
  // Flattened slot buffers of a layer (same dtypes as the full tensors the kernels expect).
  const mx::array& gu_codes(int l) const { return L_[l].buf[0]; }
  const mx::array& gu_scales(int l) const { return L_[l].buf[1]; }
  const mx::array& dn_codes(int l) const { return L_[l].buf[2]; }
  const mx::array& dn_scales(int l) const { return L_[l].buf[3]; }
  const mx::array& buffer(int l, int t) const { return L_[l].buf[t]; }
  bool resident(int l, int e) const { return L_[l].slot_of[e] >= 0; }
  void report() const;
  int slots() const { return slots_; }

 private:
  struct Src {
    int fd = -1;
    uint64_t offset = 0;  // first expert's bytes in the file
    uint64_t bytes = 0;   // one expert
  };
  struct Layer {
    std::vector<Src> src;                         // one a tensor
    std::vector<mx::array> buf;                   // slot buffers, one a tensor
    std::vector<int> slot_of;                     // expert -> slot (-1 not resident)
    std::vector<int> expert_in;                   // slot -> expert (-1 free)
    std::vector<uint64_t> last_use;               // slot -> tick
  };
  // Where each tensor's experts are: (fd, header with "__base") a shard.
  struct Headers;
  void finish(const char* what);
  std::vector<Layer> L_;
  int slots_, experts_ = 128;
  uint64_t tick_ = 0;
  // stats
  uint64_t lookups_ = 0, misses_ = 0, bytes_ = 0;
  double load_s_ = 0;
};

// The process-wide cache (nullptr when the mode is off); created by Model.
ExpertCache* expert_cache();
void set_expert_cache(ExpertCache* c);
// When low-memory mode turns on by itself, per model: normal mode's peak, the smallest machine
// it runs on comfortably, what stays resident besides the experts, and one slot in every layer.
struct SlotPolicy {
  const char* model;
  double normal_peak, min_total, fixed, per_slot;
  int lo, hi, forced;  // slot range; INKSPEED_LOWMEM=1's count
};
SlotPolicy inkling_slot_policy();
SlotPolicy qwen4_slot_policy();
// Pick the policy (before the first expert_slots_requested(); Inkling's by default).
void set_slot_policy(const SlotPolicy& p);
// Experts kept per layer in low-memory mode, 0 when off.
int expert_slots_requested();

}  // namespace inkling
