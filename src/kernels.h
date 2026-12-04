// Custom Metal kernels and the op-level switchboard used for experiments.
//
// Every op that has a custom kernel also has a pure-MLX reference. Pick per op with
//   INKSPEED_KERNELS=bias:ref,expert_inputs:metal,...   (default: all "metal")
// so a new kernel can be A/B'd for speed and checked for bits against the reference.
#pragma once
#include <string>

#include <mlx/mlx.h>

namespace inkling::kernels {
namespace mx = mlx::core;

// True when op `name` should use its custom Metal kernel (vs. the MLX reference).
bool use_metal(const std::string& name);

// Attention bias with the query-dependent sink as an extra key column.
// profiles [B, rows, H, extent], sink [B, rows, H] -> [B, H, rows, keys + 1]
mx::array relative_bias(const mx::array& profiles, const mx::array& sink, int keys, int first,
                        int window);

// Round routed activations to the experts' trained format (NVFP4: per-16 E4M3 block scale
// chosen between max/6 and max/4 by error, per-row outer scale peak/1536).
// Returns {values (f32, same shape), outer [..., 1] f32}.
std::pair<mx::array, mx::array> expert_inputs(const mx::array& x);

}  // namespace inkling::kernels
