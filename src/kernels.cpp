#include "kernels.h"
#include "dispatch.h"

#include <cmath>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace inkling::kernels {

bool use_metal(const std::string& name) {
  static std::unordered_map<std::string, bool> choice;
  static std::once_flag once;
  std::call_once(once, [] {
    const char* env = std::getenv("INKSPEED_KERNELS");
    if (!env) return;
    std::string s(env);
    size_t pos = 0;
    while (pos < s.size()) {
      auto end = s.find(',', pos);
      auto item = s.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
      auto colon = item.find(':');
      if (colon != std::string::npos) choice[item.substr(0, colon)] = item.substr(colon + 1) != "ref";
      if (end == std::string::npos) break;
      pos = end + 1;
    }
  });
  auto it = choice.find(name);
  return it == choice.end() ? true : it->second;
}

// ---------------------------------------------------------------------------------------------
// relative_bias — same source as MTPLX's mtplx_inkling_relative_bias.
static const char* kBiasSource = R"(
    const uint i = thread_position_in_grid.x;
    const int keys = geometry[0], first = geometry[1], window = geometry[2];
    const int heads = profiles_shape[2], rows = profiles_shape[1], extent = profiles_shape[3];
    const int col = i % (keys + 1);
    uint plane = i / (keys + 1);
    const int row = plane % rows;
    plane /= rows;
    const int head = plane % heads, batch = plane / heads;
    const uint p = (batch * rows + row) * heads + head;
    const int distance = first + row - col;
    if (col == keys) bias[i] = sink[p];
    else if (distance < 0 || (window && distance >= window)) bias[i] = T(-INFINITY);
    else if (distance >= extent) bias[i] = T(0);
    else bias[i] = profiles[p * extent + distance];
)";

mx::array relative_bias(const mx::array& profiles, const mx::array& sink, int keys, int first,
                        int window) {
  int batch = profiles.shape(0), rows = profiles.shape(1), heads = profiles.shape(2),
      extent = profiles.shape(3);
  mx::Shape shape{batch, heads, rows, keys + 1};
  if (use_metal("bias")) {
    static Kernel kernel = mx::fast::metal_kernel("inkspeed_relative_bias",
                                                {"profiles", "sink", "geometry"}, {"bias"},
                                                kBiasSource);
    auto geometry = mx::array({keys, first, window});
    int n = batch * heads * rows * (keys + 1);
    return kernel({profiles, sink, geometry}, {shape}, {profiles.dtype()}, {n, 1, 1},
                  {128, 1, 1}, {{"T", profiles.dtype()}}, std::nullopt, false, {})[0];
  }
  // Reference (MTPLX's non-Metal branch).
  auto distance = mx::subtract(mx::reshape(mx::arange(first, first + rows, mx::int32), {rows, 1}),
                               mx::reshape(mx::arange(keys, mx::int32), {1, keys}));
  auto idx = mx::expand_dims(mx::clip(distance, mx::array(0), mx::array(extent - 1)), {0, 1});
  auto values = mx::take_along_axis(mx::transpose(profiles, {0, 2, 1, 3}),
                                    mx::broadcast_to(idx, {batch, heads, rows, keys}), -1);
  values = mx::where(mx::greater_equal(distance, mx::array(extent)),
                     mx::zeros({}, profiles.dtype()), values);
  auto valid = mx::greater_equal(distance, mx::array(0));
  if (window) valid = mx::logical_and(valid, mx::less(distance, mx::array(window)));
  auto masked = mx::where(valid, values, mx::array(-INFINITY, profiles.dtype()));
  return mx::concatenate({masked, mx::expand_dims(mx::transpose(sink, {0, 2, 1}), -1)}, -1);
}

// ---------------------------------------------------------------------------------------------
// expert_inputs — same source as MTPLX's mtplx_inkling_expert_inputs (NVFP4 branch kept; the
// MXFP8 branch is included too so the kernel is a faithful copy).
static const char* kExpertInputsHeader = R"(
    inline float inkling_e4m3(float x) {
        float a = min(abs(x), 448.0f);
        float unit = ldexp(1.0f, max(-9, ilogb(max(a, 0.015625f)) - 3));
        return copysign(rint(a / unit) * unit, x);
    }
    inline float inkling_e2m1(float x) {
        float a = abs(x);
        float y = a > 5 ? 6 : a >= 3.5f ? 4 : a > 2.5f ? 3 : a >= 1.75f ? 2 :
                  a > 1.25f ? 1.5f : a >= .75f ? 1 : a > .25f ? .5f : 0;
        return copysign(y, x);
    }
)";
static const char* kExpertInputsSource = R"(
    uint i = thread_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    float x = float(input[i]);
    if (FP4) {
        float peak = peaks[i / WIDTH];
        float outer = peak / 1536.0f;
        uint first = lane & 16u;
        float top = abs(x);
        for (uint d = 1; d < 16; d *= 2)
            top = max(top, simd_shuffle_xor(top, d));
        float encoder = peak > 0 ? 1536.0f / peak : 0;
        float s6 = inkling_e4m3(top * (encoder / 6.0f));
        float s4 = inkling_e4m3(top * (encoder / 4.0f));
        float a = s6 == 0 ? 0 : inkling_e2m1(x / (s6 * outer)) * s6;
        float b = s4 == 0 ? 0 : inkling_e2m1(x / (s4 * outer)) * s4;
        float ae = abs(a * outer - x), be = abs(b * outer - x);
        for (uint d = 1; d < 16; d *= 2) {
            ae += simd_shuffle_xor(ae, d);
            be += simd_shuffle_xor(be, d);
        }
        values[i] = simd_shuffle(be, first) < simd_shuffle(ae, first) ? b : a;
    } else {
        float top = simd_max(abs(x));
        float scale = top > 0 ? exp2(ceil(log2(top / 448.0f))) : 1.0f;
        values[i] = inkling_e4m3(x / scale) * scale;
    }
)";

static mx::array e4m3_ref(const mx::array& x) {
  auto mag = mx::minimum(mx::abs(x), mx::array(448.0f));
  auto unit = mx::power(mx::array(2.0f),
                        mx::maximum(mx::array(-9.0f),
                                    mx::subtract(mx::floor(mx::log2(mx::maximum(
                                                     mag, mx::array(0.015625f)))),
                                                 mx::array(3.0f))));
  return mx::multiply(mx::sign(x), mx::multiply(mx::round(mx::divide(mag, unit)), unit));
}

static mx::array e2m1_ref(const mx::array& x) {
  auto a = mx::abs(x);
  auto code = mx::astype(mx::greater(a, mx::array(0.25f)), mx::int32);
  const std::pair<float, bool> mids[] = {{0.75f, true}, {1.25f, false}, {1.75f, true},
                                         {2.5f, false}, {3.5f, true},   {5.0f, false}};
  for (auto [m, closed] : mids)
    code = mx::add(code, mx::astype(closed ? mx::greater_equal(a, mx::array(m))
                                           : mx::greater(a, mx::array(m)),
                                    mx::int32));
  auto table = mx::array({0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f});
  return mx::multiply(mx::sign(x), mx::take(table, code));
}

std::pair<mx::array, mx::array> expert_inputs(const mx::array& x) {
  int width = x.shape(-1);
  auto peaks = mx::astype(mx::max(mx::abs(x), -1, /*keepdims=*/true), mx::float32);
  auto outer = mx::divide(peaks, mx::array(1536.0f));
  if (use_metal("expert_inputs")) {
    static Kernel kernel = mx::fast::metal_kernel("inkspeed_expert_inputs", {"input", "peaks"},
                                                {"values"}, kExpertInputsSource,
                                                kExpertInputsHeader);
    int n = static_cast<int>(x.size());
    auto v = kernel({x, peaks}, {x.shape()}, {mx::float32}, {n, 1, 1}, {128, 1, 1},
                    {{"WIDTH", width}, {"FP4", true}}, std::nullopt, false, {})[0];
    return {v, outer};
  }
  // Reference (MTPLX's non-Metal NVFP4 branch).
  auto shape = x.shape();
  mx::Shape bshape(shape.begin(), shape.end() - 1);
  bshape.push_back(width / 16);
  bshape.push_back(16);
  auto blocks = mx::reshape(mx::astype(x, mx::float32), bshape);
  auto high = mx::max(mx::abs(blocks), -1, true);
  auto encoder = mx::expand_dims(
      mx::where(mx::greater(peaks, mx::array(0.0f)), mx::divide(mx::array(1536.0f), peaks),
                mx::array(0.0f)),
      -1);
  auto outer_block = mx::expand_dims(outer, -1);
  auto candidate = [&](float limit) {
    auto scale = e4m3_ref(mx::multiply(high, mx::divide(encoder, mx::array(limit))));
    auto divisor = mx::multiply(scale, outer_block);
    auto safe = mx::where(mx::not_equal(divisor, mx::array(0.0f)), divisor, mx::array(1.0f));
    auto rounded = mx::multiply(e2m1_ref(mx::divide(blocks, safe)), scale);
    auto err = mx::sum(mx::abs(mx::subtract(mx::multiply(rounded, outer_block), blocks)), -1, true);
    return std::pair{rounded, err};
  };
  auto [four, err4] = candidate(4.0f);
  auto [six, err6] = candidate(6.0f);
  return {mx::reshape(mx::where(mx::less(err4, err6), four, six), shape), outer};
}

}  // namespace inkling::kernels
