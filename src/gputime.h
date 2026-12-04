// GPU time per pipeline stage, from command buffer timestamps (INKSPEED_GPUTIME=1).
#pragma once
#include <string>

#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace inkling::gputime {

bool on();
// x, unchanged; when evaluated, the GPU work encoded since the previous mark is timed as `tag`.
mx::array mark(const mx::array& x, const std::string& tag);
// After a step's eval: read the kept buffers' timestamps into the totals.
void step_done();
void report(int skip = 0);
void reset();

}  // namespace inkling::gputime
