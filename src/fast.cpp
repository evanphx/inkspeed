// Fused decode/verify path for Inkling 2 Mini (T <= 8 rows, batch 1).
//
// The reference path spends ~340 MLX nodes per layer visit, and a node costs ~3 us of fixed
// overhead whatever its size, so decode is launch-bound. Here a visit is ~16 nodes: MLX's own
// heavy kernels (4-bit projections, NVFP4 expert gathers) plus fused kernels for everything
// between them. The arithmetic follows the reference op by op (same bf16 rounding points); only
// reduction orders differ. FP4 activation rounding matches MTPLX's kernel bit for bit.
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <set>
#include <mutex>
#include <sstream>
#include <stdexcept>

#include "dispatch.h"
#include "expert_cache.h"
#include "gputime.h"
#include "kernels.h"
#include "model.h"

namespace inkling {
namespace {

constexpr int D = 2304, KVW = 1024, QW = 3072, HD = 128, NH = 24, NKV = 8, EXT = 1024;

mx::array f32(const mx::array& a) { return mx::astype(a, mx::float32); }

std::string flit(float v) {  // exact float literal for Metal source
  char b[64];
  snprintf(b, sizeof b, "as_type<float>(0x%08xu)", *reinterpret_cast<uint32_t*>(&v));
  return b;
}

// ---------------------------------------------------------------------------------------------
// Shared Metal helpers
const char* kCommon = R"(
inline float rbf(float x) { return float(bfloat16_t(x)); }

// Sum K values over a threadgroup of `nsg` simdgroups; every thread receives the totals.
// After the barrier each simdgroup reduces the nsg partials itself: lane g loads partial g and
// a simd_sum finishes (one load a value, not nsg serial loads).
template <int K>
inline void tg_sum(thread float* acc, threadgroup float* scratch, uint sg, uint lane, uint nsg) {
  for (int k = 0; k < K; ++k) acc[k] = simd_sum(acc[k]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) for (int k = 0; k < K; ++k) scratch[sg * K + k] = acc[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = 0; k < K; ++k) acc[k] = simd_sum(lane < nsg ? scratch[lane * K + k] : 0.0f);
}
inline float tg_max(float v, threadgroup float* scratch, uint sg, uint lane, uint nsg) {
  v = simd_max(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_max(lane < nsg ? scratch[lane] : -INFINITY);
}

// MTPLX's NVFP4 activation rounding (activations._quantizer), one 16-value block per thread.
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
// The reference reduces the two candidates' errors with a 16-lane xor butterfly; lane 0's
// result is this pairwise tree, so the scale choice is bit-identical.
inline float tree16(thread const float* e) {
  float s1[8], s2[4];
  for (int k = 0; k < 8; ++k) s1[k] = e[2 * k] + e[2 * k + 1];
  for (int k = 0; k < 4; ++k) s2[k] = s1[2 * k] + s1[2 * k + 1];
  return (s2[0] + s2[1]) + (s2[2] + s2[3]);
}
inline void fp4_block(thread float* x, float peak) {
  float outer = peak / 1536.0f;
  float encoder = peak > 0 ? 1536.0f / peak : 0;
  float top = 0;
  for (int i = 0; i < 16; ++i) top = max(top, abs(x[i]));
  float s6 = inkling_e4m3(top * (encoder / 6.0f));
  float s4 = inkling_e4m3(top * (encoder / 4.0f));
  float a[16], b[16], ae[16], be[16];
  for (int i = 0; i < 16; ++i) {
    a[i] = s6 == 0 ? 0 : inkling_e2m1(x[i] / (s6 * outer)) * s6;
    b[i] = s4 == 0 ? 0 : inkling_e2m1(x[i] / (s4 * outer)) * s4;
    ae[i] = abs(a[i] * outer - x[i]);
    be[i] = abs(b[i] * outer - x[i]);
  }
  bool use4 = tree16(be) < tree16(ae);
  for (int i = 0; i < 16; ++i) x[i] = use4 ? b[i] : a[i];
}
// FP4 epilogue for a row held as v[e] at d = t + e * 256 (16 consecutive elements = 16
// consecutive lanes): MTPLX's activations._quantizer, op for op.
inline float fp4_lane(float x, float peak, uint lane) {
  float outer = peak / 1536.0f;
  uint first = lane & 16u;
  float top = abs(x);
  for (uint d = 1; d < 16; d *= 2) top = max(top, simd_shuffle_xor(top, d));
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
  return simd_shuffle(be, first) < simd_shuffle(ae, first) ? b : a;
}
)";

using Kernel = inkling::Kernel;

Kernel& kernel_cache(const std::string& key, const std::function<Kernel()>& make) {
  static std::map<std::string, Kernel> cache;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it == cache.end()) it = cache.emplace(key, make()).first;
  return it->second;
}

// ---------------------------------------------------------------------------------------------
// READ: depth read (+ cross-pass message and controller) + input norm, one threadgroup per
// (row, source). Optional prologue (`conv`) computes the partial as the attention conv +
// residual of the visit tail. Serves the attention input, the MLP input and the final hidden.
// Threads per (row, source) in READ: D = 2304 = 768 x 3 values a thread, except the attention
// message read, which measured faster at 256 x 9.

struct ReadSpec {
  int nb;        // blocks read incl. the partial (0 = no read: the partial itself)
  int nq;        // read queries (1 or 3; source i reads query nq == 1 ? 0 : i)
  int nw;        // norm weights (1 or 3)
  int nsrc;      // outputs (sources)
  int p;         // prior message states (0 = no message / controller)
  int mq_base;   // first message query this kernel's sources use (0 attention, 3 MLP)
  bool conv;     // partial = f32(bf16(conv(attn))) + (boundary ? 0 : x)
  bool boundary;
  bool fp4 = false;  // also emit the FP4-rounded output (expert input) and its outer scale
  int threads() const {
    static int pnt = std::getenv("INKSPEED_READ_P_NT") ? std::atoi(std::getenv("INKSPEED_READ_P_NT")) : 768;
    return p && !conv ? pnt : 768;
  }
  std::string key() const {
    std::ostringstream o;
    o << "read_nb" << nb << "_q" << nq << "_w" << nw << "_s" << nsrc << "_p" << p << "_m" << mq_base
      << "_c" << conv << boundary << fp4;
    return o.str();
  }
};

Kernel make_read(const ReadSpec& s) {
  std::vector<std::string> in;
  if (s.conv) in = {"attn", "aprev", "aw"};
  in.push_back("x");
  for (int b = 0; b + 1 < s.nb; ++b) in.push_back("c" + std::to_string(b));
  if (s.nb) in.push_back("query");
  in.push_back("nw");
  if (s.p) {
    in.pop_back();  // no norm here: the controller kernels finish the source
    in.insert(in.end(), {"ms", "mq"});
  }
  std::vector<std::string> out{"out"};
  if (s.p) out = {"hout", "mout", "mixed"};
  if (s.conv) out.insert(out.end(), {"res", "ahist"});
  if (s.fp4 && !s.p) out.insert(out.end(), {"xin", "rs"});

  std::ostringstream src;
  float rsd = 1.0f / std::sqrt(static_cast<float>(D)), sq5 = std::sqrt(5.0f), eps = 1e-6f;
  src << "constexpr int D = " << D << ", NT = " << s.threads() << ", E = D / NT, NB = " << s.nb
      << ", P = " << s.p << ", NSG = NT / 32;\n"
      << "const float RSD = " << flit(rsd) << ", EPS = " << flit(eps) << ";\n"
      << R"(
  uint row = threadgroup_position_in_grid.x, src = threadgroup_position_in_grid.y;
  uint t = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  const int W = x_shape[1];
  threadgroup float scratch[1024];
  float part[E];
)";
  if (s.conv) {
    src << "  const float SQ5 = " << flit(sq5) << ";\n" << R"(
  for (int e = 0; e < E; ++e) {
    int d = t + e * NT;
    float cur = float(attn[row * D + d]);
    float ws = 0;
    for (int j = 0; j < 4; ++j) {
      int hr = row + j;
      float hv = hr < 3 ? aprev[hr * D + d] : float(attn[(hr - 3) * D + d]);
      ws += hv * aw[j * D + d];
    }
    float o = rbf((cur + ws) / SQ5);
)" << (s.boundary ? "    part[e] = o;\n" : "    part[e] = o + float(x[row * D + d]);\n")
        << R"(
    if (src == 0) {
      res[row * D + d] = part[e];
      ahist[(row + 3) * D + d] = cur;
      if (row == 0) for (int j = 0; j < 3; ++j) ahist[j * D + d] = aprev[j * D + d];
    }
  }
)";
  } else {
    src << "  for (int e = 0; e < E; ++e) part[e] = float(x[row * D + t + e * NT]);\n";
  }
  src << "  float h[E];\n";
  if (s.nb == 0) {
    src << "  for (int e = 0; e < E; ++e) h[e] = part[e];\n";
  } else {
    src << "  float v[NB][E];\n";
    for (int b = 0; b + 1 < s.nb; ++b)
      src << "  for (int e = 0; e < E; ++e) v[" << b << "][e] = float(c" << b
          << "[row * D + t + e * NT]);\n";
    src << "  for (int e = 0; e < E; ++e) v[NB - 1][e] = part[e];\n"
        << "  const int qi = " << (s.nq == 1 ? "0" : "int(src)") << ";\n"
        << R"(
  float acc[2 * NB];
  for (int b = 0; b < NB; ++b) {
    float ss = 0, dt = 0;
    for (int e = 0; e < E; ++e) {
      float vv = v[b][e];
      ss += vv * vv;
      dt += vv * query[qi * D + t + e * NT];
    }
    acc[b] = ss;
    acc[NB + b] = dt;
  }
  tg_sum<2 * NB>(acc, scratch, sg, lane, NSG);
  float inv[NB], sc[NB], m = -INFINITY;
  for (int b = 0; b < NB; ++b) {
    inv[b] = metal::precise::rsqrt(acc[b] / D + EPS);
    sc[b] = acc[NB + b] * inv[b] * RSD;
    m = max(m, sc[b]);
  }
  float z = 0;
  for (int b = 0; b < NB; ++b) { sc[b] = exp(sc[b] - m); z += sc[b]; }
  for (int e = 0; e < E; ++e) {
    float o = 0;
    for (int b = 0; b < NB; ++b) o += (sc[b] / z) * (v[b][e] * inv[b]);
    h[e] = o;
  }
)";
  }
  if (s.p) {
    src << "  const int MQB = " << s.mq_base << ";\n" << R"(
  {
    // message: softmax over the prior states of (query . state) * D^-0.5, weighted sum
    float st[P][E];
    for (int p = 0; p < P; ++p)
      for (int e = 0; e < E; ++e) st[p][e] = ms[(row * P + p) * D + t + e * NT];
    float a2[P];
    for (int p = 0; p < P; ++p) {
      float dt = 0;
      for (int e = 0; e < E; ++e) dt += st[p][e] * mq[(MQB + src) * D + t + e * NT];
      a2[p] = dt;
    }
    tg_sum<P>(a2, scratch, sg, lane, NSG);
    float mm = -INFINITY;
    for (int p = 0; p < P; ++p) { a2[p] *= RSD; mm = max(mm, a2[p]); }
    float zz = 0;
    for (int p = 0; p < P; ++p) { a2[p] = exp(a2[p] - mm); zz += a2[p]; }
    float msg[E];
    for (int e = 0; e < E; ++e) {
      float o = 0;
      for (int p = 0; p < P; ++p) o += (a2[p] / zz) * st[p][e];
      msg[e] = o;
    }
    // controller inputs; the down / forget-gain / norm kernels run spread over the GPU
    float a3[2] = {0, 0};
    for (int e = 0; e < E; ++e) { a3[0] += h[e] * h[e]; a3[1] += msg[e] * msg[e]; }
    tg_sum<2>(a3, scratch, sg, lane, NSG);
    float ih = metal::precise::rsqrt(a3[0] / D + EPS), im = metal::precise::rsqrt(a3[1] / D + EPS);
    int o = (src * W + row) * D;
    for (int e = 0; e < E; ++e) {
      int d = t + e * NT;
      hout[o + d] = h[e];
      mout[o + d] = msg[e];
      mixed[2 * o + d] = bfloat16_t(h[e] * ih);
      mixed[2 * o + D + d] = bfloat16_t(msg[e] * im);
    }
  }
)";
    return mx::fast::metal_kernel("inkspeed_t" + std::to_string(s.threads()) + "_" + s.key(), in, out, src.str(), kCommon);
  }
  src << "  const int wi = " << (s.nw == 1 ? "0" : "int(src)") << ";\n" << R"(
  float a4[1] = {0};
  for (int e = 0; e < E; ++e) a4[0] += h[e] * h[e];
  tg_sum<1>(a4, scratch, sg, lane, NSG);
  float iv = metal::precise::rsqrt(a4[0] / D + EPS);
  float ov[E], pk = 0;
  for (int e = 0; e < E; ++e) {
    int d = t + e * NT;
    bfloat16_t b = bfloat16_t((h[e] * iv) * float(nw[wi * D + d]));
    out[(src * W + row) * D + d] = b;
    ov[e] = float(b);
    pk = max(pk, abs(ov[e]));
  }
)";
  if (s.fp4) src << R"(
  float peak = tg_max(pk, scratch, sg, lane, NSG);
  for (int e = 0; e < E; ++e) xin[row * D + t + e * NT] = fp4_lane(ov[e], peak, lane);
  if (t == 0) rs[row] = peak / 1536.0f;
)";
  src << R"(
)";
  return mx::fast::metal_kernel("inkspeed_t" + std::to_string(s.threads()) + "_" + s.key(), in, out, src.str(), kCommon);
}

// Controller, spread over the GPU (each weight byte read by many cores in parallel):
//   CTRL_DOWN   state[s, r, o] = bf16(mixed[s, r] . down[s, o])      one simdgroup per (s, o)
//   CTRL_MIX    hc[s, r, d] = (1 - tanh(state . forget[d])) h + tanh(state . gain[d]) msg
//   CTRL_NORM   out[s, r] = bf16(rms_norm(hc[s, r]) * w)               one threadgroup per (r, s)
Kernel make_ctrl_down() {  // one simdgroup (threadgroup) per (source, output); 16-byte loads
  const char* src = R"(
  constexpr int D2 = 2 * 2304, Q = D2 / 8;  // uint4 (8 bf16) per row
  constexpr int S = 6;  // simdgroups per output, each a sixth of the row
  uint gs = threadgroup_position_in_grid.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  threadgroup float part[S][8];
  const int W = mixed_shape[1];
  int s = gs / 64, o = gs % 64;
  const device uint4* w = (const device uint4*)(cd + (s * 64 + o) * D2);
  const device uint4* xm = (const device uint4*)(mixed + s * W * D2);
  float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < Q / 32 / S; ++it) {
    int q = (sg * (Q / 32 / S) + it) * 32 + lane;
    uint4 wv = w[q];
    float wf[8];
    for (int j = 0; j < 4; ++j) {
      wf[2 * j] = as_type<float>(wv[j] << 16);
      wf[2 * j + 1] = as_type<float>(wv[j] & 0xffff0000u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < W) {
        uint4 xv = xm[r * Q + q];
        float d = 0;
        for (int j = 0; j < 4; ++j)
          d += as_type<float>(xv[j] << 16) * wf[2 * j] +
               as_type<float>(xv[j] & 0xffff0000u) * wf[2 * j + 1];
        a[r] += d;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float v = simd_sum(a[r]);
    if (lane == 0) part[sg][r] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < uint(W)) {
    float v = 0;
    for (int k = 0; k < S; ++k) v += part[k][lane];
    state[(s * W + lane) * 64 + o] = float(bfloat16_t(v));
  }
)";
  return mx::fast::metal_kernel("inkspeed_ctrl_down3", {"mixed", "cd"}, {"state"}, src);
}
Kernel make_ctrl_mix() {  // one thread per (source, row, channel); weights stream from cache
  const char* src = R"(
  constexpr int D = 2304;
  uint idx = thread_position_in_grid.x;
  const int W = h_shape[1], NS = h_shape[0];
  if (idx >= uint(NS * W * D)) return;
  int d = idx % D, sr = idx / D, s = sr / W;
  const device float* st = state + sr * 64;
  const device bfloat16_t* fw = cf + (s * D + d) * 64;
  const device bfloat16_t* gw = cg + (s * D + d) * 64;
  float f = 0, g = 0;
  for (int o = 0; o < 64; ++o) { float sv = st[o]; f += sv * float(fw[o]); g += sv * float(gw[o]); }
  int i = sr * D + d;
  hc[i] = (1.0f - metal::precise::tanh(f)) * h[i] + metal::precise::tanh(g) * m[i];
)";
  return mx::fast::metal_kernel("inkspeed_ctrl_mix2", {"state", "cf", "cg", "h", "m"}, {"hc"}, src);
}

// Threads per row: 768 (3 values a thread) unless INKSPEED_NORM_NT says otherwise. The FP4
// epilogue is a serial chain per value, so fewer values a thread is what makes it fast.
int norm_nt() {
  static int v = std::getenv("INKSPEED_NORM_NT") ? std::atoi(std::getenv("INKSPEED_NORM_NT")) : 768;
  return v;
}
Kernel make_norm_rows(bool fp4) {  // out[s, r] = bf16(rms_norm(x[s, r]) * w[nw == 1 ? 0 : s])
  std::ostringstream src;
  src << "const float EPS = " << flit(1e-6f) << ";\nconstexpr int NT = " << norm_nt() << ";\n" << R"(
  constexpr int D = 2304, E = D / NT;
  uint row = threadgroup_position_in_grid.x, s = threadgroup_position_in_grid.y;
  uint t = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  const int W = x_shape[1], NW = nw_shape[0];
  threadgroup float scratch[64];
  float v[E], a[1] = {0};
  int o = (s * W + row) * D;
  for (int e = 0; e < E; ++e) { v[e] = x[o + t + e * NT]; a[0] += v[e] * v[e]; }
  tg_sum<1>(a, scratch, sg, lane, NT / 32);
  float iv = metal::precise::rsqrt(a[0] / D + EPS);
  int wi = NW == 1 ? 0 : int(s);
  float ov[E], pk = 0;
  for (int e = 0; e < E; ++e) {
    int d = t + e * NT;
    bfloat16_t b = bfloat16_t((v[e] * iv) * float(nw[wi * D + d]));
    out[o + d] = b;
    ov[e] = float(b);
    pk = max(pk, abs(ov[e]));
  }
)";
  if (fp4) src << R"(
  float peak = tg_max(pk, scratch, sg, lane, NT / 32);
  for (int e = 0; e < E; ++e) xin[row * D + t + e * NT] = fp4_lane(ov[e], peak, lane);
  if (t == 0) rs[row] = peak / 1536.0f;
)";
  std::vector<std::string> outs{"out"};
  if (fp4) outs.insert(outs.end(), {"xin", "rs"});
  return mx::fast::metal_kernel(std::string("inkspeed_norm_rows") + (fp4 ? "_fp4" : "") + "_" + std::to_string(norm_nt()),
                                {"x", "nw"}, outs, src.str(), kCommon);
}

// ---------------------------------------------------------------------------------------------
// POST: per-head work after the projections. Threadgroups 0-23: query heads (clip, position
// scale, relative profile, sink); 24-31: key heads; 32-39: value heads (short conv, clip / norm).
// POST: clips, short convs, value norm, position scale, profiles, sink; one threadgroup per (unit, row): units 0-23 q clip (+ tau),
// 24-47 relative profile, 48-71 sink logit, 72-79 key conv + clip, 80-87 value conv + norm.
// Rows are independent (a conv row reads the input rows before it, all known up front).
Kernel make_post2(bool sliding) {
  std::ostringstream src;
  float qclip = 22.627416997969522f, rclip = 8.0f, eps = 1e-6f;
  float div = sliding ? std::sqrt(5.0f) : std::sqrt(9.0f);
  src << "constexpr int D = " << D << ", KVW = " << KVW << ", EXT = " << EXT
      << ", SLIDING = " << (sliding ? 1 : 0) << ";\n"
      << "const float QCLIP = " << flit(qclip) << ", RCLIP = " << flit(rclip) << ", EPS = "
      << flit(eps) << ", DIV = " << flit(div) << ";\n"
      << R"(
  uint b = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
  uint c = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int W = qs_shape[1], QS = qs_shape[2], KS = ks_shape[2], VS = vs_shape[2];
  const int NSRC = qin_shape[0];
  const int qoff = prm[0], roff = prm[1], koff = prm[2], voff = prm[3];
  threadgroup float scratch[64];
  threadgroup float relv[16];
  if (b < 24) {
    int h = b;
    float q = float(qs[r * QS + qoff + h * 128 + c]) * float(qsc[h * 128 + c]);
    float a[1] = {q * q};
    tg_sum<1>(a, scratch, sg, lane, 4);
    float f = min(1.0f, QCLIP / (sqrt(a[0]) + 1e-6f));
    float qb = rbf(q * f);
    if (!SLIDING) qb = rbf(qb * tau[r]);
    qo[(h * W + r) * 128 + c] = bfloat16_t(qb);
  } else if (b < 48) {
    int h = b - 24;
    if (sg == 0) {
      float rv = lane < 16 ? float(qs[r * QS + roff + h * 16 + lane]) * float(rsc[h * 16 + lane]) : 0.0f;
      float n2 = simd_sum(rv * rv);
      float rf = min(1.0f, RCLIP / (sqrt(n2) + 1e-6f));
      if (lane < 16) {
        float rb = rbf(rv * rf);
        if (!SLIDING) rb = rbf(rb * tau[r]);
        relv[lane] = rb;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = c; e < EXT; e += 128) {
      float s = 0;
      for (int i = 0; i < 16; ++i) s += relv[i] * float(basis[i * EXT + e]);
      prof[(r * 24 + h) * EXT + e] = bfloat16_t(s);
    }
  } else if (b < 72) {
    int h = b - 48;
    float sd = 0;
    for (int d = c; d < D; d += 128) sd += float(qin[r * D + d]) * float(sinkw[h * D + d]);
    float a3[1] = {sd};
    tg_sum<1>(a3, scratch, sg, lane, 4);
    if (c == 0) sk[r * 24 + h] = bfloat16_t(a3[0]);
  } else {
    bool isv = b >= 80;
    int kh = isv ? b - 80 : b - 72, ch = kh * 128 + c;
    const device bfloat16_t* in = isv ? vs : ks;
    int S = isv ? VS : KS, off = isv ? voff : koff;
    const device float* prev = isv ? vprev : kprev;
    const device float* w = isv ? vw : kw;
    device float* hist = isv ? vh : kh_;
    int drive = NSRC == 3 ? (isv ? 2 : 1) : 0;
    float hv[3];
    for (int j = 0; j < 3; ++j) {
      int row = int(r) - 3 + j;
      hv[j] = row < 0 ? prev[(3 + row) * KVW + ch] : float(in[row * S + off + ch]);
    }
    float h0 = hv[0], h1 = hv[1], h2 = hv[2];
    float cur = float(in[r * S + off + ch]);
    if (r == 0) { hist[0 * KVW + ch] = h0; hist[1 * KVW + ch] = h1; hist[2 * KVW + ch] = h2; }
    hist[(r + 3) * KVW + ch] = cur;
    float ws = 0;
)" << (sliding ? R"(
    ws += h0 * w[0 * KVW + ch]; ws += h1 * w[1 * KVW + ch];
    ws += h2 * w[2 * KVW + ch]; ws += cur * w[3 * KVW + ch];
)" : R"(
    {
      const device bfloat16_t* dyn = isv ? vdyn : kdyn;
      float a[4] = {0, 0, 0, 0};
      for (int d = c; d < D; d += 128) {
        float xv = float(qin[(drive * W + r) * D + d]);
        for (int l = 0; l < 4; ++l) a[l] += xv * float(dyn[(kh * 4 + l) * D + d]);
      }
      tg_sum<4>(a, scratch, sg, lane, 4);
      ws = ws + cur * (w[0 * KVW + ch] + rbf(a[0]));
      ws = ws + h2 * (w[1 * KVW + ch] + rbf(a[1]));
      ws = ws + h1 * (w[2 * KVW + ch] + rbf(a[2]));
      ws = ws + h0 * (w[3 * KVW + ch] + rbf(a[3]));
    }
)") << R"(
    float o = rbf((cur + ws) / DIV);
    float a5[1] = {o * o};
    tg_sum<1>(a5, scratch, sg, lane, 4);
    // the row goes straight into the visit's KV cache at row prm[4] + r (capacity prm[5])
    const int wrow = prm[4] + int(r), cap = prm[5];
    if (!isv) {
      float f = min(1.0f, QCLIP / (sqrt(a5[0]) + 1e-6f));
      ((device bfloat16_t*)kcache)[(kh * cap + wrow) * 128 + c] = bfloat16_t(o * f);
    } else {
      float iv = metal::precise::rsqrt(a5[0] / 128 + EPS);
      ((device bfloat16_t*)vcache)[(kh * cap + wrow) * 128 + c] = bfloat16_t(o * iv);
    }
  }
)";
  std::vector<std::string> in{"qs",  "ks",    "vs", "qin",  "qsc",  "rsc",   "basis", "sinkw",
                              "kw",  "vw",    "kdyn", "vdyn", "kprev", "vprev", "tau",  "prm",
                              "kcache", "vcache"};
  return mx::fast::metal_kernel(std::string("inkspeed_post3_") + (sliding ? "s" : "g"), in,
                                {"qo", "prof", "sk", "kh_", "vh"}, src.str(), kCommon);
}

Kernel make_attn(bool sliding) {
  std::ostringstream src;
  float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  src << "constexpr int SLIDING = " << (sliding ? 1 : 0) << ", EXT = " << EXT << ";\n"
      << "const float SCALE = " << flit(scale) << ";\n"
      << R"(
  uint s = threadgroup_position_in_grid.x, kh = threadgroup_position_in_grid.y;
  uint g = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int W = qq_shape[2], cap = kb_shape[2];
  const int start = prm[0], len = prm[1], chunk = prm[2], S = prm[3];
  int r = g / 3, h = kh * 3 + g % 3;
  int j0 = start + s * chunk, j1 = min(len, j0 + chunk);
  float q[4], acc[4] = {0, 0, 0, 0};
  for (int i = 0; i < 4; ++i) q[i] = float(qq[(h * W + r) * 128 + lane * 4 + i]);
  const device bfloat16_t* K = kb + kh * cap * 128;
  const device bfloat16_t* V = vb + kh * cap * 128;
  float m = -INFINITY, l = 0;
  for (int j = j0; j < j1; ++j) {
    int dist = len - W + r - j;
    if (dist < 0 || (SLIDING && dist >= EXT)) continue;
    float d = 0;
    for (int i = 0; i < 4; ++i) d += q[i] * float(K[j * 128 + lane * 4 + i]);
    float sc = simd_sum(d) * SCALE + (dist >= EXT ? 0.0f : float(prof[(r * 24 + h) * EXT + dist]));
    float mn = max(m, sc), corr = exp(m - mn), pe = exp(sc - mn);
    l = l * corr + pe;
    for (int i = 0; i < 4; ++i) acc[i] = acc[i] * corr + pe * float(V[j * 128 + lane * 4 + i]);
    m = mn;
  }
  int o = (r * 24 + h) * S + s;
  for (int i = 0; i < 4; ++i) po[o * 128 + lane * 4 + i] = acc[i];
  if (lane == 0) { pm[o] = m; pl[o] = l; }
)";
  return mx::fast::metal_kernel(std::string("inkspeed_attn_") + (sliding ? "s" : "g"),
                                {"qq", "kb", "vb", "prof", "prm"}, {"po", "pm", "pl"}, src.str());
}

Kernel make_attn_reduce() {
  const char* src = R"(
  uint tg = threadgroup_position_in_grid.x, c = thread_position_in_threadgroup.x;
  const int S = prm[0], goff = prm[1], QS = gs_shape[2];
  int r = tg / 24, h = tg % 24;
  float sink = float(sk[r * 24 + h]);
  float M = sink;
  for (int s = 0; s < S; ++s) M = max(M, pm[(r * 24 + h) * S + s]);
  float L = exp(sink - M), o = 0;
  for (int s = 0; s < S; ++s) {
    int i = (r * 24 + h) * S + s;
    if (pm[i] == -INFINITY) continue;
    float w = exp(pm[i] - M);
    L += pl[i] * w;
    o += po[i * 128 + c] * w;
  }
  float hb = float(bfloat16_t(o / L));
  float gt = float(gs[r * QS + goff + h * 128 + c]);
  gated[r * 3072 + h * 128 + c] = bfloat16_t(hb * (1.0f / (1.0f + exp(-gt))));
)";
  return mx::fast::metal_kernel("inkspeed_attn_reduce", {"po", "pm", "pl", "sk", "gs", "prm"},
                                {"gated"}, src);
}

// ---------------------------------------------------------------------------------------------
// Experts: router (one simdgroup per expert), top-8 + FP4 input rounding (one threadgroup per
// row), gate/up activation + FP4 rounding (one threadgroup per routed row), and the combine +
// MLP conv + residual (one thread per channel, rows in order for the conv).
Kernel make_router() {
  const char* src = R"(
  constexpr int D = 2304;
  uint e = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  const int W = fin_shape[1];
  float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int d = lane; d < D; d += 32) {
    float w = float(rw[e * D + d]);
    for (int r = 0; r < W; ++r) a[r] += float(fin[r * D + d]) * w;
  }
  for (int r = 0; r < W; ++r) {
    float v = simd_sum(a[r]);
    if (lane == 0) sc[r * 128 + e] = 1.0f / (1.0f + exp(-v));
  }
)";
  return mx::fast::metal_kernel("inkspeed_router", {"fin", "rw"}, {"sc"}, src);
}

Kernel make_topk() {
  const char* src = R"(
  constexpr int D = 2304, K = 8;
  uint row = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup float scratch[64];
  threadgroup uint sel[K];
  if (sg == 0) {
    float v[4];
    bool used[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) v[i] = sc[row * 128 + lane * 4 + i] + bias[lane * 4 + i];
    for (int k = 0; k < K; ++k) {
      float best = -INFINITY; uint bi = 1000;
      for (int i = 0; i < 4; ++i) if (!used[i] && v[i] > best) { best = v[i]; bi = lane * 4 + i; }
      float m = simd_max(best);
      uint idx = simd_min(best == m ? bi : 1000u);
      if (idx / 4 == lane) used[idx % 4] = true;
      if (lane == 0) sel[k] = idx;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float p[K], z = 0;
    for (int k = 0; k < K; ++k) { p[k] = sc[row * 128 + sel[k]]; z += p[k]; }
    for (int k = 0; k < K; ++k) {
      ex[row * K + k] = sel[k];
      rid[row * K + k] = row;
      prob[row * K + k] = p[k] / (z + 1e-20f) * 8.0f;
    }
  }
  // FP4 rounding of this row's expert input
  float pk = 0;
  for (int d = t; d < D; d += 256) pk = max(pk, abs(float(fin[row * D + d])));
  float peak = tg_max(pk, scratch, sg, lane, 8);
  if (t < D / 16) {
    float x[16];
    for (int i = 0; i < 16; ++i) x[i] = float(fin[row * D + t * 16 + i]);
    fp4_block(x, peak);
    for (int i = 0; i < 16; ++i) xin[row * D + t * 16 + i] = x[i];
  }
  if (t == 0) rs[row] = peak / 1536.0f;
)";
  return mx::fast::metal_kernel("inkspeed_topk", {"sc", "bias", "fin"},
                                {"ex", "rid", "prob", "xin", "rs"}, src, kCommon);
}

Kernel make_act() {
  const char* src = R"(
  constexpr int I = 1152;
  uint i = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup float scratch[64];
  threadgroup float mid[I];
  float s = rs[i / 8] * o13[ex[i]];
  float pk = 0;
  for (int k = t; k < I; k += 128) {
    float g = rbf(gu[i * 2 * I + 2 * k] * s), u = rbf(gu[i * 2 * I + 2 * k + 1] * s);
    float a = 4.0f * metal::precise::tanh(g / 4.0f);
    a = a * (1.0f / (1.0f + exp(-g)));
    float b = 25.0f * metal::precise::tanh(u / 25.0f);
    float mv = rbf(a * b);
    mid[k] = mv;
    pk = max(pk, abs(mv));
  }
  float peak = tg_max(pk, scratch, sg, lane, 4);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < I / 16) {
    float x[16];
    for (int j = 0; j < 16; ++j) x[j] = mid[t * 16 + j];
    fp4_block(x, peak);
    for (int j = 0; j < 16; ++j) mq[i * I + t * 16 + j] = x[j];
  }
  if (t == 0) rs2[i] = peak / 1536.0f;
)";
  return mx::fast::metal_kernel("inkspeed_act", {"gu", "rs", "ex", "o13"}, {"mq", "rs2"}, src,
                                kCommon);
}

int act_nt() {  // threads per routed pair (INKSPEED_ACT_NT; 1152 / NT values a thread)
  static int v = std::getenv("INKSPEED_ACT_NT") ? std::atoi(std::getenv("INKSPEED_ACT_NT")) : 576;
  return v;
}
Kernel make_act2() {  // one threadgroup per routed pair
  std::string src = "constexpr int NT = " + std::to_string(act_nt()) + ";\n";
  src += R"(
  constexpr int I = 1152, E = I / NT;
  uint i = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup float scratch[NT / 32];
  float s = rs[i / 8] * o13[ex[i]];
  float mv[E], pk = 0;
  for (int j = 0; j < E; ++j) {
    int k = t + j * NT;
    float2 gu2 = *(const device float2*)(gu + i * 2 * I + 2 * k);
    float g = rbf(gu2.x * s), u = rbf(gu2.y * s);
    float a = 4.0f * metal::precise::tanh(g / 4.0f);
    a = a * (1.0f / (1.0f + exp(-g)));
    float b = 25.0f * metal::precise::tanh(u / 25.0f);
    mv[j] = rbf(a * b);
    pk = max(pk, abs(mv[j]));
  }
  float peak = tg_max(pk, scratch, sg, lane, NT / 32);
  for (int j = 0; j < E; ++j) mq[i * I + t + j * NT] = fp4_lane(mv[j], peak, lane);
  if (t == 0) rs2[i] = peak / 1536.0f;
)";
  return mx::fast::metal_kernel("inkspeed_act2_" + std::to_string(act_nt()), {"gu", "rs", "ex", "o13"}, {"mq", "rs2"}, src,
                                kCommon);
}

Kernel make_combine() {
  std::ostringstream src;
  src << "const float SQ5 = " << flit(std::sqrt(5.0f)) << ";\n" << R"(
  constexpr int D = 2304, K = 8;
  uint c = thread_position_in_grid.x;
  const int W = res_shape[1];
  float h0 = mprev[0 * D + c], h1 = mprev[1 * D + c], h2 = mprev[2 * D + c];
  mh[0 * D + c] = h0; mh[1 * D + c] = h1; mh[2 * D + c] = h2;
  for (int r = 0; r < W; ++r) {
    float acc = 0;
    for (int k = 0; k < K; ++k) {
      int i = r * K + k;
      float y = rbf(dn[i * D + c] * (rs2[i] * o2[ex[i]]));
      acc += y * prob[i];
    }
    float routed = rbf(acc);
    mh[(r + 3) * D + c] = routed;
    float ws = 0;
    ws += h0 * mw[0 * D + c]; ws += h1 * mw[1 * D + c];
    ws += h2 * mw[2 * D + c]; ws += routed * mw[3 * D + c];
    float o = rbf((routed + ws) / SQ5);
    xo[r * D + c] = bfloat16_t(o + res[r * D + c]);
    h0 = h1; h1 = h2; h2 = routed;
  }
)";
  return mx::fast::metal_kernel("inkspeed_combine",
                                {"dn", "rs2", "ex", "o2", "prob", "res", "mprev", "mw"},
                                {"xo", "mh"}, src.str(), kCommon);
}

// ---------------------------------------------------------------------------------------------
// Experts in three launches (replacing router, top-k, two MLX gathers, activation, combine):
//   EXP_ROUTER  router scores (one simdgroup per expert) + FP4 rounding of the input rows
//   EXP_GU      top-8 (redone per threadgroup from the 128 scores) + gate/up NVFP4 matvec +
//               activation, one threadgroup per (routed row, 32 activation outputs)
//   EXP_DOWN    FP4 rounding of each routed activation (redone per threadgroup) + down NVFP4
//               matvec + prob-weighted combine + MLP conv + residual, one threadgroup per 16
//               channels covering every row (the conv runs along rows)
const char* kExpertHeader = R"(
// FP4 (E2M1) decode as MLX does it: the 3 magnitude bits placed as a half's exponent/mantissa,
// times 2^14. Arithmetic, not a table: a per-lane table index serializes the constant cache.
inline float fp4v(uint b) {
  half c = as_type<half>(ushort((b & 7u) << 9)) * 16384.0h;
  return (b & 8u) ? -float(c) : float(c);
}
inline float e4m3_decode(uint b) {
  uint e = (b >> 3) & 15u, m = b & 7u;
  float v = e == 0 ? float(m) * 0.001953125f : ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
  return (b & 128u) ? -v : v;
}
// dot of an NVFP4 row (words: 8 nibbles each, one E4M3 scale per 2 words) with x, over `words`
inline float nvfp4_dot(const device uint* codes, const device uchar* scales, int words,
                       thread const float* xs, uint lane) {
  float acc = 0;
  for (int w = lane; w < words; w += 32) {
    uint bits = codes[w];
    float a = 0;
    for (int i = 0; i < 8; ++i) a += fp4v((bits >> (4 * i)) & 15u) * xs[(w / 32) * 8 + i];
    acc += a * e4m3_decode(scales[w / 2]);
  }
  return simd_sum(acc);
}
)";

// ROUTER3: one threadgroup per expert, 3 simdgroups of 768 values each, 16-byte weight loads.
Kernel make_exp_router3() {
  const char* src = R"(
  constexpr int D = 2304, SPAN = D / 3;
  uint e = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup float part[3][8];
  const int W = fin_shape[1];
  float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < SPAN / 256; ++it) {
    int kk = sg * SPAN + it * 256 + lane * 8;
    uint4 wv = *(const device uint4*)(rw + e * D + kk);
    float w[8];
    for (int j = 0; j < 4; ++j) {
      w[2 * j] = as_type<float>(wv[j] << 16);
      w[2 * j + 1] = as_type<float>(wv[j] & 0xffff0000u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < W) {
        uint4 xv = *(const device uint4*)(fin + r * D + kk);
        float d = 0;
        for (int j = 0; j < 4; ++j)
          d += as_type<float>(xv[j] << 16) * w[2 * j] + as_type<float>(xv[j] & 0xffff0000u) * w[2 * j + 1];
        a[r] += d;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float v = simd_sum(a[r]);
    if (lane == 0) part[sg][r] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < uint(W)) {
    float v = part[0][lane] + part[1][lane] + part[2][lane];
    sc[lane * 128 + e] = 1.0f / (1.0f + exp(-v));
  }
)";
  return mx::fast::metal_kernel("inkspeed_exp_router3", {"fin", "rw"}, {"sc"}, src);
}

Kernel make_exp_router() {  // scores[r, e] = sigmoid(fin[r] . router[e]); one simdgroup/expert
  const char* src = R"(
  constexpr int D = 2304;
  uint e = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  const int W = fin_shape[1];
  float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < D / 256; ++it) {
    int kk = it * 256 + lane * 8;
    float w[8];
    for (int i = 0; i < 8; ++i) w[i] = float(rw[e * D + kk + i]);
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < W)
        for (int i = 0; i < 8; ++i) a[r] += float(fin[r * D + kk + i]) * w[i];
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float v = simd_sum(a[r]);
    if (r < W && lane == 0) sc[r * 128 + e] = 1.0f / (1.0f + exp(-v));
  }
)";
  return mx::fast::metal_kernel("inkspeed_exp_router2", {"fin", "rw"}, {"sc"}, src);
}

// MLX-style NVFP4 matvec: threadgroups of 2 simdgroups x 4 output rows; a lane takes 8
// consecutive inputs (one 32-bit word of codes per row) per 256-input step, so each input load
// feeds 4 rows, loads are wide, and every expert's rows spread over many threadgroups.
Kernel make_exp_gu() {
  const char* src = R"(
  constexpr int D = 2304, I = 1152, K = 8, ROWS_TG = 8, TPS = 2 * I / ROWS_TG;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int slot = tg / TPS, rb = tg % TPS;
  int r = slot / K, k = slot % K;
  // top-8 of (score + bias), lowest index on ties, redone by every simdgroup
  uint e = 0; float pk = 0;
  {
    float v[4];
    bool used[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) v[i] = sc[r * 128 + lane * 4 + i] + bias[lane * 4 + i];
    float z = 0;
    for (int j = 0; j < K; ++j) {
      float best = -INFINITY; uint bi = 1000;
      for (int i = 0; i < 4; ++i) if (!used[i] && v[i] > best) { best = v[i]; bi = lane * 4 + i; }
      float m = simd_max(best);
      uint idx = simd_min(best == m ? bi : 1000u);
      if (idx / 4 == lane) used[idx % 4] = true;
      float p = sc[r * 128 + idx];
      z += p;
      if (j == k) { e = idx; pk = p; }
    }
    pk = pk / (z + 1e-20f) * 8.0f;
  }
  if (rb == 0 && sg == 0 && lane == 0) { ex[slot] = e; prob[slot] = pk; }
  threadgroup float2 lut[256];  // byte -> (low nibble, high nibble) decoded
  for (uint b = sg * 32 + lane; b < 256; b += 64) lut[b] = float2(fp4v(b & 15u), fp4v(b >> 4));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int row0 = rb * ROWS_TG + sg * 4;
  const device uint* w = codes + (size_t)(e * 2 * I + row0) * (D / 8);
  const device uchar* sw = scales + (size_t)(e * 2 * I + row0) * (D / 16);
  const device float* x = xin + r * D;
  float acc[4] = {0, 0, 0, 0};
  for (int it = 0; it < D / 256; ++it) {
    int kk = it * 256 + lane * 8;
    float xv[8];
    for (int i = 0; i < 8; ++i) xv[i] = x[kk + i];
    for (int q = 0; q < 4; ++q) {
      uint wv = w[q * (D / 8) + kk / 8];
      float d = 0;
      for (int i = 0; i < 4; ++i) {
        float2 p = lut[(wv >> (8 * i)) & 255u];
        d += xv[2 * i] * p.x + xv[2 * i + 1] * p.y;
      }
      acc[q] += e4m3_decode(sw[q * (D / 16) + kk / 16]) * d;
    }
  }
  for (int q = 0; q < 4; ++q) acc[q] = simd_sum(acc[q]);
  if (lane < 2) {  // rows (row0, row0+1) and (row0+2, row0+3) are two (gate, up) pairs
    float s = rs[r] * o13[e];
    float g = rbf(acc[2 * lane] * s), u = rbf(acc[2 * lane + 1] * s);
    float a = 4.0f * metal::precise::tanh(g / 4.0f);
    a = a * (1.0f / (1.0f + exp(-g)));
    float b = 25.0f * metal::precise::tanh(u / 25.0f);
    mid[slot * I + row0 / 2 + lane] = rbf(a * b);
  }
)";
  return mx::fast::metal_kernel("inkspeed_exp_gu3",
                                {"sc", "bias", "xin", "rs", "codes", "scales", "o13"},
                                {"mid", "ex", "prob"}, src,
                                std::string(kCommon) + kExpertHeader);
}

// Panels (W > 1): each distinct expert's weights are read once for every row routed to it.
//   EXP_PLAN  top-8 per row (one simdgroup per row) + the distinct-expert table:
//             nu = count, uexp[u] = expert, ucnt[u] = rows using it, uslot[u * 8 + j] = slot
Kernel make_exp_plan() {
  const char* src = R"(
  constexpr int K = 8;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int W = sc_shape[0];
  threadgroup uint sel[64];
  if (int(sg) < W) {
    int r = sg;
    float v[4];
    bool used[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) v[i] = sc[r * 128 + lane * 4 + i] + bias[lane * 4 + i];
    float z = 0, pr[K];
    uint ids[K];
    for (int j = 0; j < K; ++j) {
      float best = -INFINITY; uint bi = 1000;
      for (int i = 0; i < 4; ++i) if (!used[i] && v[i] > best) { best = v[i]; bi = lane * 4 + i; }
      float m = simd_max(best);
      uint idx = simd_min(best == m ? bi : 1000u);
      if (idx / 4 == lane) used[idx % 4] = true;
      ids[j] = idx;
      pr[j] = sc[r * 128 + idx];
      z += pr[j];
    }
    if (lane == 0)
      for (int j = 0; j < K; ++j) {
        ex[r * K + j] = ids[j];
        prob[r * K + j] = pr[j] / (z + 1e-20f) * 8.0f;
        sel[r * K + j] = ids[j];
      }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup uint te[64];
  threadgroup int tc[64], ts[64 * 8];
  threadgroup int tn;
  if (sg == 0 && lane == 0) {  // dedup in threadgroup memory (device round trips are slow)
    int n = 0;
    for (int i = 0; i < W * K; ++i) {
      uint e = sel[i];
      int u = 0;
      while (u < n && te[u] != e) ++u;
      if (u == n) { te[n] = e; tc[n] = 0; ++n; }
      ts[u * K + tc[u]] = i;
      tc[u] += 1;
    }
    tn = n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int n = tn;
  for (uint i = sg * 32 + lane; i < uint(W * K); i += 256) {
    if (int(i) < n) { uexp[i] = te[i]; ucnt[i] = tc[i]; }
    for (int j = 0; j < K; ++j) uslot[i * K + j] = (int(i) < n && j < tc[i]) ? ts[i * K + j] : 0;
  }
  if (sg == 0 && lane == 0) nu[0] = n;
)";
  return mx::fast::metal_kernel("inkspeed_exp_plan", {"sc", "bias"},
                                {"ex", "prob", "nu", "uexp", "ucnt", "uslot"}, src);
}

// Gate/up for a panel: one threadgroup per (distinct expert, 8 weight rows), every routed row.
Kernel make_exp_gu_shared() {
  const char* src = R"(
  constexpr int D = 2304, I = 1152, K = 8, ROWS_TG = 8, TPS = 2 * I / ROWS_TG;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int u = tg / TPS, rb = tg % TPS;
  if (u >= int(nu[0])) return;
  uint e = uexp[u];
  int n = ucnt[u];
  int sl[K];
  for (int j = 0; j < K; ++j) sl[j] = j < n ? uslot[u * K + j] : 0;
  int row0 = rb * ROWS_TG + sg * 4;
  const device uint* w = codes + (size_t)(e * 2 * I + row0) * (D / 8);
  const device uchar* sw = scales + (size_t)(e * 2 * I + row0) * (D / 16);
  float acc[K][4];
  for (int j = 0; j < K; ++j) for (int q = 0; q < 4; ++q) acc[j][q] = 0;
  for (int it = 0; it < D / 256; ++it) {
    int kk = it * 256 + lane * 8;
    float wd[4][8], sv[4];
    for (int q = 0; q < 4; ++q) {
      uint wv = w[q * (D / 8) + kk / 8];
      for (int i = 0; i < 8; ++i) wd[q][i] = fp4v((wv >> (4 * i)) & 15u);
      sv[q] = e4m3_decode(sw[q * (D / 16) + kk / 16]);
    }
#pragma unroll
    for (int j = 0; j < K; ++j) {
      if (j >= n) break;
      const device float* x = xin + (sl[j] / K) * D + kk;
      float xv[8];
      for (int i = 0; i < 8; ++i) xv[i] = x[i];
      for (int q = 0; q < 4; ++q) {
        float d = 0;
        for (int i = 0; i < 8; ++i) d += xv[i] * wd[q][i];
        acc[j][q] += sv[q] * d;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < K; ++j) {
    if (j >= n) break;
    float a4[4];
    for (int q = 0; q < 4; ++q) a4[q] = simd_sum(acc[j][q]);
    if (lane < 2) {
      int slot = sl[j], r = slot / K;
      float s = rs[r] * o13[e];
      float g = rbf(a4[2 * lane] * s), up = rbf(a4[2 * lane + 1] * s);
      float a = 4.0f * metal::precise::tanh(g / 4.0f);
      a = a * (1.0f / (1.0f + exp(-g)));
      float b = 25.0f * metal::precise::tanh(up / 25.0f);
      mid[slot * I + row0 / 2 + lane] = rbf(a * b);
    }
  }
)";
  return mx::fast::metal_kernel(
      "inkspeed_exp_gu_shared",
      {"nu", "uexp", "ucnt", "uslot", "xin", "rs", "codes", "scales", "o13"}, {"mid"}, src,
      std::string(kCommon) + kExpertHeader);
}

// Down for a panel: one threadgroup per (distinct expert, 8 channels), every routed row.
Kernel make_exp_down_shared() {
  const char* src = R"(
  constexpr int D = 2304, I = 1152, K = 8, TPS = D / 8;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int u = tg / TPS, cb = tg % TPS;
  if (u >= int(nu[0])) return;
  uint e = uexp[u];
  int n = ucnt[u];
  int sl[K];
  for (int j = 0; j < K; ++j) sl[j] = j < n ? uslot[u * K + j] : 0;
  int c0 = cb * 8 + sg * 4;
  const device uint* w = codes + (size_t)(e * D + c0) * (I / 8);
  const device uchar* sw = scales + (size_t)(e * D + c0) * (I / 16);
  float acc[K][4];
  for (int j = 0; j < K; ++j) for (int q = 0; q < 4; ++q) acc[j][q] = 0;
  for (int it = 0; it < (I + 255) / 256; ++it) {
    int kk = it * 256 + lane * 8;
    if (kk >= I) break;
    float wd[4][8], sv[4];
    for (int q = 0; q < 4; ++q) {
      uint wv = w[q * (I / 8) + kk / 8];
      for (int i = 0; i < 8; ++i) wd[q][i] = fp4v((wv >> (4 * i)) & 15u);
      sv[q] = e4m3_decode(sw[q * (I / 16) + kk / 16]);
    }
#pragma unroll
    for (int j = 0; j < K; ++j) {
      if (j >= n) break;
      const device float* x = mq + sl[j] * I + kk;
      float xv[8];
      for (int i = 0; i < 8; ++i) xv[i] = x[i];
      for (int q = 0; q < 4; ++q) {
        float d = 0;
        for (int i = 0; i < 8; ++i) d += xv[i] * wd[q][i];
        acc[j][q] += sv[q] * d;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < K; ++j) {
    if (j >= n) break;
    int slot = sl[j];
    float sc = rs2[slot] * o2[e];
    for (int q = 0; q < 4; ++q) {
      float v = simd_sum(acc[j][q]);
      if (lane == 0) y[slot * D + c0 + q] = rbf(v * sc);
    }
  }
)";
  return mx::fast::metal_kernel(
      "inkspeed_exp_down_shared", {"nu", "uexp", "ucnt", "uslot", "mq", "rs2", "codes", "scales", "o2"},
      {"y"}, src, std::string(kCommon) + kExpertHeader);
}

// Wide-load NVFP4 expert kernels: each lane streams 16-byte chunks (32 weights) of a row, 8 lanes
// per gate/up row (72 chunks = 9 steps) and 4 lanes per down row (36 chunks = 9 steps).
// NSG simdgroups per threadgroup, 4 rows each.
Kernel make_exp_gu4(int NSG) {
  std::ostringstream src;
  src << "constexpr int RPT = " << 4 * NSG << ";\n" << R"(
  constexpr int D = 2304, I = 1152, K = 8, TPS = 2 * I / RPT;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int slot = tg / TPS, rb = tg % TPS;
  int r = slot / K, k = slot % K;
  threadgroup uint e_tg;
  if (sg == 0) {  // top-8 of (score + bias) for this row
    float v[4];
    bool used[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) v[i] = sc[r * 128 + lane * 4 + i] + bias[lane * 4 + i];
    float z = 0, pk = 0; uint e = 0;
    for (int j = 0; j < K; ++j) {
      float best = -INFINITY; uint bi = 1000;
      for (int i = 0; i < 4; ++i) if (!used[i] && v[i] > best) { best = v[i]; bi = lane * 4 + i; }
      float m = simd_max(best);
      uint idx = simd_min(best == m ? bi : 1000u);
      if (idx / 4 == lane) used[idx % 4] = true;
      float p = sc[r * 128 + idx];
      z += p;
      if (j == k) { e = idx; pk = p; }
    }
    if (lane == 0) {
      e_tg = e;
      if (rb == 0) { ex[slot] = e; prob[slot] = pk / (z + 1e-20f) * 8.0f; rid[slot] = r; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint e = e_tg;
  int sub = lane / 8, ln = lane % 8;
  int row = rb * RPT + sg * 4 + sub;
  const device uint4* w = (const device uint4*)(codes + (size_t)(e * 2 * I + row) * (D / 8));
  const device uchar* sw = scales + (size_t)(e * 2 * I + row) * (D / 16);
  const device float4* x4 = (const device float4*)(xin + r * D);
  float acc = 0;
  for (int it = 0; it < 9; ++it) {
    int q = it * 8 + ln;
    uint4 v = w[q];
    float d0 = 0, d1 = 0;
    for (int j = 0; j < 4; ++j) {
      uint wv = v[j];
      float4 xa = x4[q * 8 + j * 2], xb = x4[q * 8 + j * 2 + 1];
      float dd = xa.x * fp4v(wv & 15u) + xa.y * fp4v((wv >> 4) & 15u) +
                 xa.z * fp4v((wv >> 8) & 15u) + xa.w * fp4v((wv >> 12) & 15u) +
                 xb.x * fp4v((wv >> 16) & 15u) + xb.y * fp4v((wv >> 20) & 15u) +
                 xb.z * fp4v((wv >> 24) & 15u) + xb.w * fp4v((wv >> 28) & 15u);
      if (j < 2) d0 += dd; else d1 += dd;
    }
    acc += e4m3_decode(sw[q * 2]) * d0 + e4m3_decode(sw[q * 2 + 1]) * d1;
  }
  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 4);
  float up = simd_shuffle_down(acc, 8);  // the row after (lane + 8) = the pair's 'up' row
  if ((lane & 15u) == 0) {  // lanes 0, 16: (gate, up) rows (sub 0, 1) and (sub 2, 3)
    float s = rs[r] * o13[e];
    float g = rbf(acc * s), u = rbf(up * s);
    float a = 4.0f * metal::precise::tanh(g / 4.0f);
    a = a * (1.0f / (1.0f + exp(-g)));
    float b = 25.0f * metal::precise::tanh(u / 25.0f);
    mid[slot * I + (rb * RPT + sg * 4) / 2 + lane / 16] = rbf(a * b);
  }
)";
  return mx::fast::metal_kernel("inkspeed_exp_gu4_" + std::to_string(NSG),
                                {"sc", "bias", "xin", "rs", "codes", "scales", "o13", "slots"},
                                {"mid", "ex", "prob", "rid"}, src.str(),
                                std::string(kCommon) + kExpertHeader);
}

Kernel make_exp_gu4_mem() {  // diagnostic: same loads, no arithmetic
  const char* src = R"(
  constexpr int D = 2304, I = 1152, K = 8, RPT = 32, TPS = 2 * I / RPT;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int slot = tg / TPS, rb = tg % TPS;
  int r = slot / K, k = slot % K;
  threadgroup uint e_tg;
  if (sg == 0) {  // top-8 of (score + bias) for this row
    float v[4];
    bool used[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) v[i] = sc[r * 128 + lane * 4 + i] + bias[lane * 4 + i];
    float z = 0, pk = 0; uint e = 0;
    for (int j = 0; j < K; ++j) {
      float best = -INFINITY; uint bi = 1000;
      for (int i = 0; i < 4; ++i) if (!used[i] && v[i] > best) { best = v[i]; bi = lane * 4 + i; }
      float m = simd_max(best);
      uint idx = simd_min(best == m ? bi : 1000u);
      if (idx / 4 == lane) used[idx % 4] = true;
      float p = sc[r * 128 + idx];
      z += p;
      if (j == k) { e = idx; pk = p; }
    }
    if (lane == 0) {
      e_tg = e;
      if (rb == 0) { ex[slot] = e; prob[slot] = pk / (z + 1e-20f) * 8.0f; rid[slot] = r; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint e = e_tg;
  int sub = lane / 8, ln = lane % 8;
  int row = rb * RPT + sg * 4 + sub;
  const device uint4* w = (const device uint4*)(codes + (size_t)(e * 2 * I + row) * (D / 8));
  const device uchar* sw = scales + (size_t)(e * 2 * I + row) * (D / 16);
  const device float4* x4 = (const device float4*)(xin + r * D);
  float acc = 0;
  for (int it = 0; it < 9; ++it) {
    int q = it * 8 + ln;
    uint4 v = w[q];
    acc += as_type<float>((v.x ^ v.y ^ v.z ^ v.w ^ uint(sw[q * 2])) & 0x007fffffu);
  }
  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 4);
  float up = simd_shuffle_down(acc, 8);  // the row after (lane + 8) = the pair's 'up' row
  if ((lane & 15u) == 0) {  // lanes 0, 16: (gate, up) rows (sub 0, 1) and (sub 2, 3)
    float s = rs[r] * o13[e];
    float g = rbf(acc * s), u = rbf(up * s);
    float a = 4.0f * metal::precise::tanh(g / 4.0f);
    a = a * (1.0f / (1.0f + exp(-g)));
    float b = 25.0f * metal::precise::tanh(u / 25.0f);
    mid[slot * I + (rb * RPT + sg * 4) / 2 + lane / 16] = rbf(a * b);
  }
)";
  return mx::fast::metal_kernel("inkspeed_exp_gu4_mem",
                                {"sc", "bias", "xin", "rs", "codes", "scales", "o13"},
                                {"mid", "ex", "prob", "rid"}, src,
                                std::string(kCommon) + kExpertHeader);
}

// CPT output channels per threadgroup (4 lanes a channel, so 4 * CPT threads).
Kernel make_exp_down4(int CPT) {  // FP4-round the slot's activation (per threadgroup) + down
  std::ostringstream src;
  src << "constexpr int CPT = " << CPT << ", NT = 4 * CPT, NSG = NT / 32;\n" << R"(
  constexpr int D = 2304, I = 1152, TPS = D / CPT, NP = (I + NT - 1) / NT;
  uint tg = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int slot = tg / TPS, cb = tg % TPS;
  threadgroup float xs[I];
  threadgroup float scratch[64];
  uint e = ex[slot];
  int sub = lane / 4, ln = lane % 4;
  int c = cb * CPT + sg * 8 + sub;
  const device uint4* w = (const device uint4*)(codes + (size_t)(slots[e] * D + c) * (I / 8));
  const device uchar* sw = scales + (size_t)(slots[e] * D + c) * (I / 16);
  float mv[NP], pk = 0;
  for (int j = 0; j < NP; ++j) {
    int k = t + NT * j;
    mv[j] = k < I ? mid[slot * I + k] : 0.0f;
    pk = max(pk, abs(mv[j]));
  }
  float peak = tg_max(pk, scratch, sg, lane, NSG);
  for (int j = 0; j < NP; ++j) {  // 16-lane groups are 16-aligned blocks of the row
    int k = t + NT * j;
    if (k < I) xs[k] = fp4_lane(mv[j], peak, lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc = 0;
  for (int it = 0; it < 9; ++it) {
    int q = it * 4 + ln;
    uint4 v = w[q];
    float d0 = 0, d1 = 0;
    for (int j = 0; j < 4; ++j) {
      uint wv = v[j];
      int k0 = q * 32 + j * 8;
      float dd = 0;
      for (int i = 0; i < 8; ++i) dd += xs[k0 + i] * fp4v((wv >> (4 * i)) & 15u);
      if (j < 2) d0 += dd; else d1 += dd;
    }
    acc += e4m3_decode(sw[q * 2]) * d0 + e4m3_decode(sw[q * 2 + 1]) * d1;
  }
  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  if (ln == 0) y[slot * D + c] = rbf(acc * ((peak / 1536.0f) * o2[e]));
)";
  return mx::fast::metal_kernel("inkspeed_exp_down4_" + std::to_string(CPT),
                                {"mid", "ex", "codes", "scales", "o2", "slots"}, {"y"}, src.str(),
                                std::string(kCommon) + kExpertHeader);
}

// Shared wide-load expert kernels for panels: one threadgroup per (distinct expert, row block);
// each 16-byte weight chunk is loaded once and applied to every routed row using that expert.
Kernel make_exp_gu5() {
  const char* src = R"(
  constexpr int D = 2304, I = 1152, K = 8, RPT = 32, TPS = 2 * I / RPT;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int u = tg / TPS, rb = tg % TPS;
  if (u >= int(nu[0])) return;
  uint e = uexp[u];
  int n = ucnt[u];
  int sl[K];
  for (int j = 0; j < K; ++j) sl[j] = j < n ? uslot[u * K + j] : 0;
  int sub = lane / 8, ln = lane % 8;
  int row = rb * RPT + sg * 4 + sub;
  const device uint4* w = (const device uint4*)(codes + (size_t)(e * 2 * I + row) * (D / 8));
  const device uchar* sw = scales + (size_t)(e * 2 * I + row) * (D / 16);
  float acc[K] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < 9; ++it) {
    int q = it * 8 + ln;
    uint4 v = w[q];
    float s0 = e4m3_decode(sw[q * 2]), s1 = e4m3_decode(sw[q * 2 + 1]);
    float wd[32];
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < 8; ++i) wd[j * 8 + i] = fp4v((v[j] >> (4 * i)) & 15u);
#pragma unroll
    for (int j = 0; j < K; ++j) {
      if (j < n) {
        const device float4* x4 = (const device float4*)(xin + (sl[j] / K) * D) + q * 8;
        float d0 = 0, d1 = 0;
        for (int h = 0; h < 4; ++h) {
          float4 a = x4[h];
          d0 += a.x * wd[4 * h] + a.y * wd[4 * h + 1] + a.z * wd[4 * h + 2] + a.w * wd[4 * h + 3];
          float4 b = x4[4 + h];
          d1 += b.x * wd[16 + 4 * h] + b.y * wd[17 + 4 * h] + b.z * wd[18 + 4 * h] + b.w * wd[19 + 4 * h];
        }
        acc[j] += s0 * d0 + s1 * d1;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < K; ++j) {
    if (j < n) {
      float a = acc[j];
      a += simd_shuffle_xor(a, 1);
      a += simd_shuffle_xor(a, 2);
      a += simd_shuffle_xor(a, 4);
      float up = simd_shuffle_down(a, 8);
      if ((lane & 15u) == 0) {
        int slot = sl[j], r = slot / K;
        float s = rs[r] * o13[e];
        float g = rbf(a * s), uu = rbf(up * s);
        float ga = 4.0f * metal::precise::tanh(g / 4.0f);
        ga = ga * (1.0f / (1.0f + exp(-g)));
        float b = 25.0f * metal::precise::tanh(uu / 25.0f);
        mid[slot * I + (rb * RPT + sg * 4) / 2 + lane / 16] = rbf(ga * b);
      }
    }
  }
)";
  return mx::fast::metal_kernel(
      "inkspeed_exp_gu5", {"nu", "uexp", "ucnt", "uslot", "xin", "rs", "codes", "scales", "o13"},
      {"mid"}, src, std::string(kCommon) + kExpertHeader);
}

Kernel make_exp_down5() {  // down products from pre-rounded activations, shared per expert
  const char* src = R"(
  constexpr int D = 2304, I = 1152, K = 8, CPT = 64, TPS = D / CPT;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int u = tg / TPS, cb = tg % TPS;
  if (u >= int(nu[0])) return;
  uint e = uexp[u];
  int n = ucnt[u];
  int sl[K];
  for (int j = 0; j < K; ++j) sl[j] = j < n ? uslot[u * K + j] : 0;
  int sub = lane / 4, ln = lane % 4;
  int c = cb * CPT + sg * 8 + sub;
  const device uint4* w = (const device uint4*)(codes + (size_t)(slots[e] * D + c) * (I / 8));
  const device uchar* sw = scales + (size_t)(slots[e] * D + c) * (I / 16);
  float acc[K] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < 9; ++it) {
    int q = it * 4 + ln;
    uint4 v = w[q];
    float s0 = e4m3_decode(sw[q * 2]), s1 = e4m3_decode(sw[q * 2 + 1]);
    float wd[32];
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < 8; ++i) wd[j * 8 + i] = fp4v((v[j] >> (4 * i)) & 15u);
#pragma unroll
    for (int j = 0; j < K; ++j) {
      if (j < n) {
        const device float4* x4 = (const device float4*)(mq + sl[j] * I) + q * 8;
        float d0 = 0, d1 = 0;
        for (int h = 0; h < 4; ++h) {
          float4 a = x4[h];
          d0 += a.x * wd[4 * h] + a.y * wd[4 * h + 1] + a.z * wd[4 * h + 2] + a.w * wd[4 * h + 3];
          float4 b = x4[4 + h];
          d1 += b.x * wd[16 + 4 * h] + b.y * wd[17 + 4 * h] + b.z * wd[18 + 4 * h] + b.w * wd[19 + 4 * h];
        }
        acc[j] += s0 * d0 + s1 * d1;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < K; ++j) {
    if (j < n) {
      float a = acc[j];
      a += simd_shuffle_xor(a, 1);
      a += simd_shuffle_xor(a, 2);
      if (ln == 0) y[sl[j] * D + c] = rbf(a * (rs2[sl[j]] * o2[e]));
    }
  }
)";
  return mx::fast::metal_kernel(
      "inkspeed_exp_down5", {"nu", "uexp", "ucnt", "uslot", "mq", "rs2", "codes", "scales", "o2"},
      {"y"}, src, std::string(kCommon) + kExpertHeader);
}

// Shared, register-lean: the 16-byte chunk stays packed in registers and is re-decoded for each
// routed row (decode is cheap; the bytes are what cost).
Kernel make_exp_gu6() {
  const char* src = R"(
  constexpr int D = 2304, I = 1152, K = 8, RPT = 32, TPS = 2 * I / RPT;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int u = tg / TPS, rb = tg % TPS;
  if (u >= int(nu[0])) return;
  uint e = uexp[u];
  int n = ucnt[u];
  int sub = lane / 8, ln = lane % 8;
  int row = rb * RPT + sg * 4 + sub;
  const device uint4* w = (const device uint4*)(codes + (size_t)(e * 2 * I + row) * (D / 8));
  const device uchar* sw = scales + (size_t)(e * 2 * I + row) * (D / 16);
  float acc[K] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < 9; ++it) {
    int q = it * 8 + ln;
    uint4 v = w[q];
    float s0 = e4m3_decode(sw[q * 2]), s1 = e4m3_decode(sw[q * 2 + 1]);
#pragma unroll
    for (int j = 0; j < K; ++j) {
      if (j < n) {
        const device float4* x4 = (const device float4*)(xin + (uslot[u * K + j] / K) * D) + q * 8;
        float d0 = 0, d1 = 0;
        for (int h = 0; h < 4; ++h) {
          uint wv = v[h];
          float4 xa = x4[2 * h], xb = x4[2 * h + 1];
          float dd = xa.x * fp4v(wv & 15u) + xa.y * fp4v((wv >> 4) & 15u) +
                     xa.z * fp4v((wv >> 8) & 15u) + xa.w * fp4v((wv >> 12) & 15u) +
                     xb.x * fp4v((wv >> 16) & 15u) + xb.y * fp4v((wv >> 20) & 15u) +
                     xb.z * fp4v((wv >> 24) & 15u) + xb.w * fp4v((wv >> 28) & 15u);
          if (h < 2) d0 += dd; else d1 += dd;
        }
        acc[j] += s0 * d0 + s1 * d1;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < K; ++j) {
    if (j < n) {
      float a = acc[j];
      a += simd_shuffle_xor(a, 1);
      a += simd_shuffle_xor(a, 2);
      a += simd_shuffle_xor(a, 4);
      float up = simd_shuffle_down(a, 8);
      if ((lane & 15u) == 0) {
        int slot = uslot[u * K + j], r = slot / K;
        float s = rs[r] * o13[e];
        float g = rbf(a * s), uu = rbf(up * s);
        float ga = 4.0f * metal::precise::tanh(g / 4.0f);
        ga = ga * (1.0f / (1.0f + exp(-g)));
        float b = 25.0f * metal::precise::tanh(uu / 25.0f);
        mid[slot * I + (rb * RPT + sg * 4) / 2 + lane / 16] = rbf(ga * b);
      }
    }
  }
)";
  return mx::fast::metal_kernel(
      "inkspeed_exp_gu6", {"nu", "uexp", "ucnt", "uslot", "xin", "rs", "codes", "scales", "o13"},
      {"mid"}, src, std::string(kCommon) + kExpertHeader);
}

Kernel make_exp_down6() {
  const char* src = R"(
  constexpr int D = 2304, I = 1152, K = 8, CPT = 64, TPS = D / CPT;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int u = tg / TPS, cb = tg % TPS;
  if (u >= int(nu[0])) return;
  uint e = uexp[u];
  int n = ucnt[u];
  int sub = lane / 4, ln = lane % 4;
  int c = cb * CPT + sg * 8 + sub;
  const device uint4* w = (const device uint4*)(codes + (size_t)(slots[e] * D + c) * (I / 8));
  const device uchar* sw = scales + (size_t)(slots[e] * D + c) * (I / 16);
  float acc[K] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < 9; ++it) {
    int q = it * 4 + ln;
    uint4 v = w[q];
    float s0 = e4m3_decode(sw[q * 2]), s1 = e4m3_decode(sw[q * 2 + 1]);
#pragma unroll
    for (int j = 0; j < K; ++j) {
      if (j < n) {
        const device float4* x4 = (const device float4*)(mq + uslot[u * K + j] * I) + q * 8;
        float d0 = 0, d1 = 0;
        for (int h = 0; h < 4; ++h) {
          uint wv = v[h];
          float4 xa = x4[2 * h], xb = x4[2 * h + 1];
          float dd = xa.x * fp4v(wv & 15u) + xa.y * fp4v((wv >> 4) & 15u) +
                     xa.z * fp4v((wv >> 8) & 15u) + xa.w * fp4v((wv >> 12) & 15u) +
                     xb.x * fp4v((wv >> 16) & 15u) + xb.y * fp4v((wv >> 20) & 15u) +
                     xb.z * fp4v((wv >> 24) & 15u) + xb.w * fp4v((wv >> 28) & 15u);
          if (h < 2) d0 += dd; else d1 += dd;
        }
        acc[j] += s0 * d0 + s1 * d1;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < K; ++j) {
    if (j < n) {
      float a = acc[j];
      a += simd_shuffle_xor(a, 1);
      a += simd_shuffle_xor(a, 2);
      int slot = uslot[u * K + j];
      if (ln == 0) y[slot * D + c] = rbf(a * (rs2[slot] * o2[e]));
    }
  }
)";
  return mx::fast::metal_kernel(
      "inkspeed_exp_down6", {"nu", "uexp", "ucnt", "uslot", "mq", "rs2", "codes", "scales", "o2"},
      {"y"}, src, std::string(kCommon) + kExpertHeader);
}

Kernel make_topk2() {  // top-8 per row, one simdgroup per row: ex, rid, prob per routed slot
  const char* src = R"(
  constexpr int K = 8;
  uint r = simdgroup_index_in_threadgroup + threadgroup_position_in_grid.x * 8;
  uint lane = thread_index_in_simdgroup;
  const int W = sc_shape[0];
  if (int(r) >= W) return;
  float v[4];
  bool used[4] = {false, false, false, false};
  for (int i = 0; i < 4; ++i) v[i] = sc[r * 128 + lane * 4 + i] + bias[lane * 4 + i];
  float z = 0, pr[K];
  uint ids[K];
  for (int j = 0; j < K; ++j) {
    float best = -INFINITY; uint bi = 1000;
    for (int i = 0; i < 4; ++i) if (!used[i] && v[i] > best) { best = v[i]; bi = lane * 4 + i; }
    float m = simd_max(best);
    uint idx = simd_min(best == m ? bi : 1000u);
    if (idx / 4 == lane) used[idx % 4] = true;
    ids[j] = idx;
    pr[j] = sc[r * 128 + idx];
    z += pr[j];
  }
  if (lane < uint(K)) {
    ex[r * K + lane] = ids[lane];
    rid[r * K + lane] = r;
    prob[r * K + lane] = pr[lane] / (z + 1e-20f) * 8.0f;
  }
)";
  return mx::fast::metal_kernel("inkspeed_topk2", {"sc", "bias"}, {"ex", "rid", "prob"}, src);
}

// ---------------------------------------------------------------------------------------------
// PANEL experts (verify panels, W <= 8 rows): each distinct expert of the panel is read once.
// ROUTE_PLAN: top-8 per row (TOPK2's selection), then the plan: plan[0] = distinct experts,
// slot s at 1 + 18 s: {expert, members, member rows[8], member pairs[8]} (rows ascending).
constexpr int PLAN_STRIDE = 18;
Kernel make_route_plan() {
  const char* src = R"(
  constexpr int K = 8, PS = 18;
  const int W = sc_shape[0];
  uint tid = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup uint pe[64];
  threadgroup uint used[128];
  threadgroup uint slot_of[128];
  uint r = sg;
  if (int(r) < W) {
    float v[4];
    bool taken[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) v[i] = sc[r * 128 + lane * 4 + i] + bias[lane * 4 + i];
    float z = 0, pr[K];
    uint ids[K];
    for (int j = 0; j < K; ++j) {
      float best = -INFINITY; uint bi = 1000;
      for (int i = 0; i < 4; ++i) if (!taken[i] && v[i] > best) { best = v[i]; bi = lane * 4 + i; }
      float m = simd_max(best);
      uint idx = simd_min(best == m ? bi : 1000u);
      if (idx / 4 == lane) taken[idx % 4] = true;
      ids[j] = idx;
      pr[j] = sc[r * 128 + idx];
      z += pr[j];
    }
    if (lane < uint(K)) {
      ex[r * K + lane] = ids[lane];
      pe[r * K + lane] = ids[lane];
      prob[r * K + lane] = pr[lane] / (z + 1e-20f) * 8.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < 128u; e += 256u) {
    uint f = 0u;
    for (int i = 0; i < W * K; ++i) f |= pe[i] == e ? 1u : 0u;
    used[e] = f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    uint c[4], mine = 0;
    for (int q = 0; q < 4; ++q) { c[q] = used[4 * lane + q]; mine += c[q]; }
    uint at = simd_prefix_exclusive_sum(mine);
    uint total = simd_sum(mine);
    for (int q = 0; q < 4; ++q)
      if (c[q] != 0u) { slot_of[4 * lane + q] = at; plan[1 + at * PS] = 4 * lane + q; at += 1u; }
    if (lane == 0) plan[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < uint(W * K); p += 256u) {
    uint e = pe[p], before = 0, after = 0;
    for (uint q = 0; q < uint(W * K); ++q) {
      uint same = pe[q] == e ? 1u : 0u;
      before += q < p ? same : 0u;
      after += q > p ? same : 0u;
    }
    uint base = 1 + slot_of[e] * PS;
    plan[base + 2 + before] = p / 8u;
    plan[base + 10 + before] = p;
    if (after == 0u) plan[base + 1] = before + 1u;
  }
)";
  return mx::fast::metal_kernel("inkspeed_route_plan", {"sc", "bias"}, {"ex", "prob", "plan"},
                                src);
}

// PANEL product: raw[pair, n] = sum_k x[member][k] * W_e[n, k] (NVFP4, no outer scale), one
// threadgroup per (distinct expert slot, tile of S*RPS output rows). Each simdgroup decodes R
// rows per step and applies them to up to MC members. A lane covers 8 consecutive values (one
// code word) of each 256-value block. gu: K=2304 (xin rows by member row); dn: K=1152 (x rows by
// member pair; the last block is half: lanes 0-15).
struct PanelSpec {
  bool down;
  int S = 4, RPS = 4, R = 4, MC = 2;
  bool xh = false;  // activations stored as half (exact for FP4-rounded values)
  std::string key() const {
    return "panel" + std::string(down ? "dn" : "gu") + std::to_string(S) + "_" +
           std::to_string(RPS) + "_" + std::to_string(R) + "_" + std::to_string(MC) +
           (xh ? "h" : "");
  }
};
const char* kPanelHeader = R"(
inline float pn_e4m3(uint b) {
  return float(as_type<half>(ushort(((b & 127u) << 7) | ((b & 128u) << 8)))) * 256.0f;
}
// Eight e2m1 codes of a word as half values times 2^-14 (MLX's fp4 decode before its x 2^14).
inline void pn_e2m1x8(uint w, thread float* v) {
  const float2 f04 = float2(as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12)));
  const float2 f15 = float2(as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8)));
  const float2 f26 = float2(as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4)));
  const float2 f37 = float2(as_type<half2>(((w & 0x70007000u) >> 3) | (w & 0x80008000u)));
  v[0] = f04.x; v[1] = f15.x; v[2] = f26.x; v[3] = f37.x;
  v[4] = f04.y; v[5] = f15.y; v[6] = f26.y; v[7] = f37.y;
}
)";
Kernel make_panel(const PanelSpec& p) {
  std::ostringstream src;
  int K = p.down ? 1152 : 2304;
  src << "constexpr int S = " << p.S << ", RPS = " << p.RPS << ", R = " << p.R
      << ", MC = " << p.MC << ", K = " << K << ", CW = " << K / 8 << ", SW = " << K / 16
      << ", NBLK = " << (K + 255) / 256 << ", XSEL = " << (p.down ? 10 : 2)
      << ", PS = " << PLAN_STRIDE << ";\n"
      << "constexpr bool HALF_LAST = " << (p.down ? "true" : "false") << ";\n"
      << "typedef " << (p.xh ? "half" : "float") << " xt;\n";
  src << R"(
  const uint tile = threadgroup_position_in_grid.x, slot = threadgroup_position_in_grid.y;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  if (slot >= plan[0]) return;
  const device uint* ps = plan + 1 + slot * PS;
  const uint e = ps[0], M = ps[1];
  const device uint* wexp = codes + size_t(slots[e]) * 2304 * CW;
  const device uchar* sexp = scales + size_t(slots[e]) * 2304 * SW;
  for (int st = 0; st < RPS / R; ++st) {
    const uint n0 = tile * (S * RPS) + sg * RPS + st * R;
    for (uint m0 = 0; m0 < M; m0 += MC) {
      const uint mc = min(uint(MC), M - m0);
      float res[MC][R];
      for (int m = 0; m < MC; ++m)
        for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
      for (int b = 0; b < NBLK; ++b) {
        if (HALF_LAST && b == NBLK - 1 && lane >= 16) break;
        float wv[R][8], sv[R];
        for (int q = 0; q < R; ++q) {
          const uint n = n0 + q;
          sv[q] = pn_e4m3(sexp[n * SW + 16 * b + lane / 2]) * 16384.0f;
          pn_e2m1x8(wexp[n * CW + 32 * b + lane], wv[q]);
        }
        for (int m = 0; m < MC; ++m) {
          if (uint(m) < mc) {
            const device xt* xr = x + ps[XSEL + m0 + m] * K + 256 * b + 8 * lane;
            float xv[8];
            for (int i = 0; i < 8; ++i) xv[i] = float(xr[i]);
            for (int q = 0; q < R; ++q) {
              float a = (xv[0] * wv[q][0] + xv[1] * wv[q][1] + xv[2] * wv[q][2] + xv[3] * wv[q][3]);
              a += (xv[4] * wv[q][4] + xv[5] * wv[q][5] + xv[6] * wv[q][6] + xv[7] * wv[q][7]);
              res[m][q] += sv[q] * a;
            }
          }
        }
      }
      for (int m = 0; m < MC; ++m) {
        if (uint(m) < mc) {
          const uint pair = ps[10 + m0 + m];
          for (int q = 0; q < R; ++q) {
            const float v = simd_sum(res[m][q]);
            if (lane == uint(q)) raw[pair * 2304 + n0 + q] = v;
          }
        }
      }
    }
  }
)";
  return mx::fast::metal_kernel("inkspeed_" + p.key(), {"plan", "x", "codes", "scales", "slots"}, {"raw"},
                                src.str(), kPanelHeader);
}

// GU7: one-row-panel gate/up in the panel products' layout (one code word a lane, 32 lanes a
// row, S simdgroups of RPS rows), with GU4's per-threadgroup top-8 and the SwiGLU epilogue.
// Rows 2j / 2j+1 of an expert are the gate / up of mid output j.
Kernel make_exp_gu7(int S) {
  std::ostringstream src;
  src << "constexpr int S = " << S << ";\n" << R"(
  constexpr int D = 2304, I = 1152, K = 8, RPS = 2, TPS = 2 * I / (S * RPS);
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int slot = tg / TPS, tile = tg % TPS;
  int r = slot / K, k = slot % K;
  threadgroup uint e_tg;
  if (sg == 0) {  // top-8 of (score + bias) for this row
    float v[4];
    bool used[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) v[i] = sc[r * 128 + lane * 4 + i] + bias[lane * 4 + i];
    float z = 0, pk = 0; uint e = 0;
    for (int j = 0; j < K; ++j) {
      float best = -INFINITY; uint bi = 1000;
      for (int i = 0; i < 4; ++i) if (!used[i] && v[i] > best) { best = v[i]; bi = lane * 4 + i; }
      float m = simd_max(best);
      uint idx = simd_min(best == m ? bi : 1000u);
      if (idx / 4 == lane) used[idx % 4] = true;
      float p = sc[r * 128 + idx];
      z += p;
      if (j == k) { e = idx; pk = p; }
    }
    if (lane == 0) {
      e_tg = e;
      if (tile == 0) { ex[slot] = e; prob[slot] = pk / (z + 1e-20f) * 8.0f; rid[slot] = r; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint e = e_tg;
  const uint n0 = tile * (S * RPS) + sg * RPS;
  const device uint* wexp = codes + size_t(slots[e]) * 2 * I * (D / 8);
  const device uchar* sexp = scales + size_t(slots[e]) * 2 * I * (D / 16);
  const device float* xr = xin + r * D + 8 * lane;
  float res[RPS] = {0, 0};
  for (int b = 0; b < D / 256; ++b) {
    float4 xa = *(const device float4*)(xr + 256 * b), xb = *(const device float4*)(xr + 256 * b + 4);
    for (int q = 0; q < RPS; ++q) {
      const uint n = n0 + q;
      float sv = pn_e4m3(sexp[n * (D / 16) + 16 * b + lane / 2]) * 16384.0f;
      float w8[8];
      pn_e2m1x8(wexp[n * (D / 8) + 32 * b + lane], w8);
      float a = (xa.x * w8[0] + xa.y * w8[1] + xa.z * w8[2] + xa.w * w8[3]) +
                (xb.x * w8[4] + xb.y * w8[5] + xb.z * w8[6] + xb.w * w8[7]);
      res[q] += sv * a;
    }
  }
  float graw = simd_sum(res[0]), uraw = simd_sum(res[1]);
  if (lane == 0) {
    float s = rs[r] * o13[e];
    float g = rbf(graw * s), u = rbf(uraw * s);
    float a = 4.0f * metal::precise::tanh(g / 4.0f);
    a = a * (1.0f / (1.0f + exp(-g)));
    float bb = 25.0f * metal::precise::tanh(u / 25.0f);
    mid[slot * I + n0 / 2] = rbf(a * bb);
  }
)";
  return mx::fast::metal_kernel("inkspeed_exp_gu7_" + std::to_string(S),
                                {"sc", "bias", "xin", "rs", "codes", "scales", "o13", "slots"},
                                {"mid", "ex", "prob", "rid"}, src.str(),
                                std::string(kCommon) + kExpertHeader + kPanelHeader);
}

Kernel make_exp_round() {  // FP4-round each routed activation row (needs the row's peak)
  const char* src = R"(
  constexpr int I = 1152;
  uint i = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup float scratch[64];
  float pk = 0;
  for (int j = t; j < I; j += 128) pk = max(pk, abs(mid[i * I + j]));
  float peak = tg_max(pk, scratch, sg, lane, 4);
  if (t < I / 16) {
    float x[16];
    for (int q = 0; q < 16; ++q) x[q] = mid[i * I + t * 16 + q];
    fp4_block(x, peak);
    for (int q = 0; q < 16; ++q) mq[i * I + t * 16 + q] = x[q];
  }
  if (t == 0) rs2[i] = peak / 1536.0f;
)";
  return mx::fast::metal_kernel("inkspeed_exp_round", {"mid"}, {"mq", "rs2"}, src, kCommon);
}

// Down products per routed row: y[slot, c] = bf16(dot * outer2 * o2[e]); one threadgroup per
// (slot, 8 channels). EXP_COMBINE: prob-weighted sum over the 8 slots, MLP conv, residual.
Kernel make_exp_down() {
  const char* src = R"(
  constexpr int D = 2304, I = 1152, TPS = D / 8;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  int slot = tg / TPS, cb = tg % TPS;
  int c0 = cb * 8 + sg * 4;
  uint e = ex[slot];
  threadgroup float2 lut[256];
  for (uint b = sg * 32 + lane; b < 256; b += 64) lut[b] = float2(fp4v(b & 15u), fp4v(b >> 4));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device uint* w = codes + (size_t)(e * D + c0) * (I / 8);
  const device uchar* sw = scales + (size_t)(e * D + c0) * (I / 16);
  const device float* x = mq + slot * I;
  float acc[4] = {0, 0, 0, 0};
  for (int it = 0; it < (I + 255) / 256; ++it) {
    int kk = it * 256 + lane * 8;
    if (kk >= I) break;
    float xv[8];
    for (int i = 0; i < 8; ++i) xv[i] = x[kk + i];
    for (int q = 0; q < 4; ++q) {
      uint wv = w[q * (I / 8) + kk / 8];
      float d = 0;
      for (int i = 0; i < 4; ++i) {
        float2 p = lut[(wv >> (8 * i)) & 255u];
        d += xv[2 * i] * p.x + xv[2 * i + 1] * p.y;
      }
      acc[q] += e4m3_decode(sw[q * (I / 16) + kk / 16]) * d;
    }
  }
  float sc = rs2[slot] * o2[e];
  for (int q = 0; q < 4; ++q) {
    float v = simd_sum(acc[q]);
    if (lane == 0) y[slot * D + c0 + q] = rbf(v * sc);
  }
)";
  return mx::fast::metal_kernel("inkspeed_exp_down3",
                                {"mq", "rs2", "ex", "codes", "scales", "o2"}, {"y"}, src,
                                std::string(kCommon) + kExpertHeader);
}

Kernel make_exp_combine() {
  std::ostringstream src;
  src << "const float SQ5 = " << flit(std::sqrt(5.0f)) << ";\n" << R"(
  constexpr int D = 2304, K = 8;
  uint c = thread_position_in_grid.x;
  const int W = res_shape[1];
  float h0 = mprev[0 * D + c], h1 = mprev[1 * D + c], h2 = mprev[2 * D + c];
  mh[0 * D + c] = h0; mh[1 * D + c] = h1; mh[2 * D + c] = h2;
  for (int r = 0; r < W; ++r) {
    float yv[K];
    for (int k = 0; k < K; ++k) yv[k] = y[(r * K + k) * D + c];
    float acc = 0;
    for (int k = 0; k < K; ++k) acc += yv[k] * prob[r * K + k];
    float x = rbf(acc);
    mh[(r + 3) * D + c] = x;
    float ws = 0;
    ws += h0 * mw[0 * D + c]; ws += h1 * mw[1 * D + c];
    ws += h2 * mw[2 * D + c]; ws += x * mw[3 * D + c];
    float o = rbf((x + ws) / SQ5);
    xo[r * D + c] = bfloat16_t(o + res[r * D + c]);
    h0 = h1; h1 = h2; h2 = x;
  }
)";
  return mx::fast::metal_kernel("inkspeed_exp_combine2", {"y", "prob", "res", "mprev", "mw"},
                                {"xo", "mh"}, src.str(), kCommon);
}

Weight concat_rows(const std::vector<const Weight*>& ws) {
  Weight out;
  std::vector<mx::array> c, s, b;
  for (auto* w : ws) {
    if (!w->affine() || w->bits != ws[0]->bits || w->group_size != ws[0]->group_size)
      throw std::runtime_error("fast path needs uniformly quantized projections");
    c.push_back(w->w);
    s.push_back(*w->scales);
    b.push_back(*w->biases);
  }
  out.w = mx::concatenate(c, 0);
  out.scales = mx::concatenate(s, 0);
  out.biases = mx::concatenate(b, 0);
  out.bits = ws[0]->bits;
  out.group_size = ws[0]->group_size;
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// INKSPEED_KBENCH=1: for every stage of every visit, queue the stage 32 more times in a single
// eval and time it, so per-launch sync latency amortizes away. Reports per-visit-type averages.
struct KBench {
  bool on = std::getenv("INKSPEED_KBENCH") != nullptr;
  std::map<std::string, std::pair<double, long>> acc;
  long visits = 0;
  std::vector<mx::array> last;  // previous copy's outputs: each copy waits for them (latency)
  std::vector<mx::array> dep(const std::vector<mx::array>& in) {
    return last.empty() ? in : mx::depends(in, last);
  }
  mx::array dep(const mx::array& in) { return dep(std::vector<mx::array>{in})[0]; }
  static std::vector<mx::array> vec(const mx::array& a) { return {a}; }
  static std::vector<mx::array> vec(const std::vector<mx::array>& a) { return a; }
  bool inside = false;
  template <class F>
  void run(const std::string& name, F&& f) {
    if (!on || inside) return;
    inside = true;
    constexpr int N = 32;
    std::vector<mx::array> outs;
    last.clear();
    mx::eval(vec(f()));  // warm
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
      auto o = vec(f());
      last = o;
      outs.insert(outs.end(), o.begin(), o.end());
    }
    mx::eval(outs);
    last.clear();
    inside = false;
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
    auto& e = acc[name];
    e.first += us;
    e.second += 1;
  }
  void visit_done() {
    if (!on || ++visits % 48) return;
    double total = 0;
    for (auto& [k, v] : acc) total += v.first / v.second * (v.second / (visits / 48.0) );
    fprintf(stderr, "[kbench] per step (48 visits), GPU time by stage (x = calls/step):\n");
    for (auto& [k, v] : acc) {
      double per_step = v.first / (visits / 48.0);
      fprintf(stderr, "  %-16s %7.1f us/call  x%-3.0f = %7.1f us/step\n", k.c_str(), v.first / v.second,
              v.second / (visits / 48.0), per_step);
    }
    acc.clear();
    visits = 0;
  }
};
static KBench kbench;

// INKSPEED_ABLATE=experts,attn,post,read,tail,kv: skip a stage group (wrong numbers, real
// timing) to see what each costs inside a whole decode step.
static bool ablate(const char* what) {
  static std::string a = std::getenv("INKSPEED_ABLATE") ? std::getenv("INKSPEED_ABLATE") : "";
  return !a.empty() && a.find(what) != std::string::npos;
}

struct Layer::FastWeights {
  Weight all, qrg;  // q|r|gate|k|v rows (sliding, one input); q|r|gate rows (three inputs)
  mx::array convw[4] = {mx::array(0.0f), mx::array(0.0f), mx::array(0.0f), mx::array(0.0f)};
  mx::array nw = mx::array(0.0f), query = mx::array(0.0f), mlp_query = mx::array(0.0f);
  mx::array cd = mx::array(0.0f), cf = cd, cg = cd, cd3 = cd, cf3 = cd, cg3 = cd;
  mx::array router = mx::array(0.0f), kdyn = mx::array(0.0f), vdyn = kdyn;
};

const Layer::FastWeights& Layer::fast_weights() const {
  if (fw_) return *fw_;
  auto F = std::make_shared<FastWeights>();
  F->all = concat_rows({&q_, &r_, &gate_, &k_, &v_});
  if (!sliding_ || !controllers_.empty()) F->qrg = concat_rows({&q_, &r_, &gate_});
  for (int i = 0; i < 4; ++i) {  // [K, C] f32, materialized row-contiguous (weight() is a view)
    auto w = convs_[i].weight();
    F->convw[i] = mx::reshape(mx::flatten(w), w.shape());
  }
  F->nw = mx::stack(qkv_norm_, 0);
  if (attn_query_) F->query = f32(mx::reshape(*attn_query_, {-1, cfg_.hidden}));
  F->mlp_query = f32(mx::reshape(mlp_query_, {1, cfg_.hidden}));
  if (!controllers_.empty()) {
    auto bf = [](const mx::array& a) { return mx::astype(a, mx::bfloat16); };
    std::vector<mx::array> d, f, g;
    for (int i = 0; i < 3; ++i) {
      d.push_back(controllers_[i].down.w);
      f.push_back(bf(controllers_[i].forget.w));  // stored f32, values are bf16
      g.push_back(bf(controllers_[i].gain.w));
    }
    F->cd = mx::stack(d, 0);
    F->cf = mx::stack(f, 0);
    F->cg = mx::stack(g, 0);
    F->cd3 = mx::expand_dims(controllers_[3].down.w, 0);
    F->cf3 = mx::expand_dims(bf(controllers_[3].forget.w), 0);
    F->cg3 = mx::expand_dims(bf(controllers_[3].gain.w), 0);
  }
  F->router = mx::astype(router_, mx::bfloat16);  // stored f32, values are bf16
  if (!sliding_) {
    F->kdyn = convs_[0].dynamic()->w;
    F->vdyn = convs_[1].dynamic()->w;
  }
  std::vector<mx::array> all{F->nw, F->query, F->mlp_query, F->cd, F->cf, F->cg, F->cd3, F->cf3,
                             F->cg3, F->router, F->kdyn, F->vdyn, F->convw[0], F->convw[1],
                             F->convw[2], F->convw[3]};
  for (auto* w : {&F->all, &F->qrg})
    if (w->affine()) all.insert(all.end(), {w->w, *w->scales, *w->biases});
  mx::eval(all);
  fw_ = F;
  return *F;
}

// ctrl: for a read with messages, {down [n,64,2D], forget [n,D,64], gain [n,D,64], norm w}.
static mx::array run_read(const ReadSpec& spec, std::vector<mx::array> inputs, int W,
                          std::vector<mx::Shape> extra_shapes = {},
                          std::vector<mx::array>* extra_out = nullptr,
                          const std::vector<mx::array>& ctrl = {}) {
  auto& k = kernel_cache(spec.key(), [&] { return make_read(spec); });
  std::vector<mx::Shape> shapes{{spec.nsrc, W, D}};
  std::vector<mx::Dtype> types{mx::bfloat16};
  if (spec.p) {
    shapes = {{spec.nsrc, W, D}, {spec.nsrc, W, D}, {spec.nsrc, W, 2 * D}};
    types = {mx::float32, mx::float32, mx::bfloat16};
  }
  int n_conv = spec.conv ? 2 : 0;
  for (auto& s : extra_shapes) {
    shapes.push_back(s);
    types.push_back(mx::float32);
  }
  if (spec.fp4 && !spec.p) {  // xin, rs
    shapes.push_back({W, D});
    shapes.push_back({W});
    types.push_back(mx::float32);
    types.push_back(mx::float32);
  }
  (void)n_conv;
  auto out = k(inputs, shapes, types, {spec.threads() * W, spec.nsrc, 1}, {spec.threads(), 1, 1}, {},
               std::nullopt, false, {});
  int first_extra = spec.p ? 3 : 1;
  if (extra_out) extra_out->assign(out.begin() + first_extra, out.end());
  if (!spec.p) return out[0];
  int n = spec.nsrc;
  std::string tag = spec.conv ? "ctl.tail." : "ctl.read.";
  kbench.run(tag + "0read", [&] {
    return k(kbench.dep(inputs), shapes, types, {spec.threads() * W, spec.nsrc, 1}, {spec.threads(), 1, 1}, {},
             std::nullopt, false, {});
  });
  std::string gt = spec.conv ? "7t." : "1r.";
  out[2] = gputime::mark(out[2], gt + "a.read");
  auto& kd = kernel_cache("ctrl_down3", [] { return make_ctrl_down(); });
  auto state = kd({out[2], ctrl[0]}, {{n, W, 64}}, {mx::float32}, {192 * n * 64, 1, 1},
                  {192, 1, 1}, {}, std::nullopt, false, {})[0];
  state = gputime::mark(state, gt + "b.down");
  auto& km = kernel_cache("ctrl_mix2", [] { return make_ctrl_mix(); });
  int threads = (n * W * D + 255) / 256 * 256;
  auto hc = km({state, ctrl[1], ctrl[2], out[0], out[1]}, {{n, W, D}}, {mx::float32},
               {threads, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
  kbench.run(tag + "2mix", [&] {
    return km(kbench.dep(std::vector<mx::array>{state, ctrl[1], ctrl[2], out[0], out[1]}),
              {{n, W, D}}, {mx::float32}, {threads, 1, 1}, {256, 1, 1}, {}, std::nullopt, false,
              {})[0];
  });
  hc = gputime::mark(hc, gt + "c.mix");
  auto& kn = kernel_cache(spec.fp4 ? "norm_rows_fp4" : "norm_rows",
                          [&] { return make_norm_rows(spec.fp4); });
  kbench.run(tag + "3norm", [&] {
    if (!spec.fp4)
      return kn(kbench.dep(std::vector<mx::array>{hc, ctrl[3]}), {{n, W, D}}, {mx::bfloat16},
                {norm_nt() * W, n, 1}, {norm_nt(), 1, 1}, {}, std::nullopt, false, {});
    return kn(kbench.dep(std::vector<mx::array>{hc, ctrl[3]}), {{n, W, D}, {W, D}, {W}},
              {mx::bfloat16, mx::float32, mx::float32}, {norm_nt() * W, n, 1}, {norm_nt(), 1, 1}, {},
              std::nullopt, false, {});
  });
  if (!spec.fp4)
    return kn({hc, ctrl[3]}, {{n, W, D}}, {mx::bfloat16}, {norm_nt() * W, n, 1}, {norm_nt(), 1, 1}, {},
              std::nullopt, false, {})[0];
  auto no = kn({hc, ctrl[3]}, {{n, W, D}, {W, D}, {W}}, {mx::bfloat16, mx::float32, mx::float32},
               {norm_nt() * W, n, 1}, {norm_nt(), 1, 1}, {}, std::nullopt, false, {});
  if (extra_out) extra_out->insert(extra_out->end(), {no[1], no[2]});
  return no[0];
}

mx::array fast_qmv(const mx::array& h, const Weight& w, int n_out, float cap, mx::Dtype out_t,
                   int seg1 = 1 << 30, int seg2 = 1 << 30);

// INKSPEED_ROUTELOG=path: every expert visit's routed experts (layer, W*8 ids), written at exit
// by route_log_dump (one line a visit: "layer rows id id ...").
static std::vector<std::pair<int, mx::array>>& route_log() {
  static std::vector<std::pair<int, mx::array>> v;
  return v;
}
static bool route_log_on() {
  static bool v = std::getenv("INKSPEED_ROUTELOG") != nullptr;
  return v;
}
void route_log_dump() {
  if (!route_log_on()) return;
  FILE* f = fopen(std::getenv("INKSPEED_ROUTELOG"), "w");
  for (auto& [layer, ex] : route_log()) {
    auto e = mx::astype(ex, mx::uint32);
    mx::eval(e);
    int n = e.size();
    fprintf(f, "%d %d", layer, n / 8);
    for (int i = 0; i < n; ++i) fprintf(f, " %u", e.data<uint32_t>()[i]);
    fprintf(f, "\n");
  }
  fclose(f);
  fprintf(stderr, "[routelog] %zu visits written\n", route_log().size());
}

mx::array Layer::fast(const mx::array& x, std::vector<mx::array>& closed, VisitState& st,
                      const std::optional<mx::array>& msg_states, const mx::array& msg_queries,
                      bool tape) const {
  const auto& F = fast_weights();
  int W = x.shape(1);
  bool msg = msg_states.has_value();
  int P = msg ? msg_states->shape(2) : 0;
  auto zeros3 = [&](int c) { return mx::zeros({1, 3, c}, mx::float32); };
  auto state = [&](int slot, int c) { return st.conv[slot] ? *st.conv[slot] : zeros3(c); };
  static const mx::array dummy = [] {  // placeholder input for unused kernel arguments
    auto z = mx::zeros({1}, mx::float32);
    mx::eval(z);
    return z;
  }();

  // 1. depth read (+ controllers) + input norms -> [nsrc, W, D]
  int nsrc = (sliding_ && !msg) ? 1 : 3;
  ReadSpec rs{attn_query_ ? static_cast<int>(closed.size()) + 1 : 0,
              (attn_query_ && !sliding_) ? 3 : 1,
              sliding_ ? 1 : 3,
              nsrc,
              P,
              0,
              false,
              false};
  std::vector<mx::array> rin{x};
  if (rs.nb) {
    rin.insert(rin.end(), closed.begin(), closed.end());
    rin.push_back(F.query);
  }
  rin.push_back(F.nw);
  std::vector<mx::array> actrl;
  if (msg) {
    rin.pop_back();
    rin.insert(rin.end(), {mx::reshape(*msg_states, {W, P, D}), msg_queries});
    actrl = {F.cd, F.cf, F.cg, F.nw};
  }
  // ablate=read: skip the read and reuse this visit slot's last real output (realistic values)
  static std::map<const void*, mx::array> last_qin;
  mx::array qin = mx::array(0.0f);
  auto it = last_qin.find(&st);
  if (ablate("read") && it != last_qin.end() && it->second.shape() == mx::Shape{nsrc, W, D}) {
    qin = it->second;
  } else {
    qin = run_read(rs, rin, W, {}, nullptr, actrl);
    if (ablate("read")) {
      mx::eval(qin);
      last_qin.insert_or_assign(&st, qin);
    }
  }
  std::string kind = std::string(sliding_ ? "s" : "g") + (msg ? "+msg" : "");
  qin = gputime::mark(qin, "1.read" + std::string(msg ? "+msg" : ""));
  kbench.run("read." + kind, [&] { return run_read(rs, kbench.dep(rin), W, {}, nullptr, actrl); });

  // 2. projections: MLX's 4-bit products (INKSPEED_QMV=1: ours, which measured no faster here),
  // rows of the weights concatenated so one launch serves q|r|gate(|k|v)
  static bool own_qmv = std::getenv("INKSPEED_QMV") && std::string(std::getenv("INKSPEED_QMV")) == "1";
  auto proj = [&](const mx::array& in, const Weight& w) {
    return own_qmv ? fast_qmv(in, w, w.w.shape(0), 0.0f, mx::bfloat16) : linear(in, w);
  };
  mx::array qs = dummy, ks = dummy, vs = dummy;
  int qoff = 0, roff = QW, goff = QW + NH * 16, koff = 0, voff = 0;
  if (ablate("proj")) {
    qs = ks = vs = mx::zeros({1, W, 2 * QW + NH * 16 + 2 * KVW}, mx::bfloat16) + mx::sum(qin) * 0;
    koff = 2 * QW + NH * 16;
    voff = koff + KVW;
    nsrc = 1;
  } else if (nsrc == 1) {
    qs = ks = vs = proj(mx::reshape(qin, {1, W, D}), F.all);
    koff = 2 * QW + NH * 16;
    voff = koff + KVW;
  } else {
    static bool fused3 = !(std::getenv("INKSPEED_PROJ3") && std::string(std::getenv("INKSPEED_PROJ3")) == "0");
    if (fused3) {  // one launch: q|r|gate rows read source 0, k rows source 1, v rows source 2
      int kb = 2 * QW + NH * 16;
      qs = ks = vs = fast_qmv(qin, F.all, F.all.w.shape(0), 0.0f, mx::bfloat16, kb, kb + KVW);
      koff = kb;
      voff = kb + KVW;
    } else {
      qs = proj(mx::slice(qin, {0, 0, 0}, {1, W, D}), F.qrg);
      ks = proj(mx::slice(qin, {1, 0, 0}, {2, W, D}), k_);
      vs = proj(mx::slice(qin, {2, 0, 0}, {3, W, D}), v_);
    }
  }

  if (gputime::on()) {
    bool separate = qs.id() != vs.id();
    if (separate) {
      qs = gputime::mark(qs, "2.proj");
      ks = gputime::mark(mx::depends({ks}, {qs})[0], "2.proj");
      vs = mx::depends({vs}, {ks})[0];
    }
    vs = gputime::mark(vs, "2.proj");
    if (!separate) qs = ks = vs;
  }
  kbench.run("proj." + kind, [&] {
    auto q = kbench.dep(qin);
    if (nsrc == 1) return std::vector<mx::array>{linear(mx::reshape(q, {1, W, D}), F.all)};
    return std::vector<mx::array>{linear(mx::slice(q, {0, 0, 0}, {1, W, D}), F.qrg),
                                  linear(mx::slice(q, {1, 0, 0}, {2, W, D}), k_),
                                  linear(mx::slice(q, {2, 0, 0}, {3, W, D}), v_)};
  });
  // 3. per-head post-projection work
  auto tau = dummy;
  if (!sliding_) {
    std::vector<float> t(W);
    for (int r = 0; r < W; ++r) {
      float pos = static_cast<float>(st.kv.offset + r + 1);
      t[r] = 1.0f + cfg_.log_alpha * std::log(std::max(pos / cfg_.log_floor, 1.0f));
    }
    tau = mx::array(t.data(), {W}, mx::float32);
  }
  // 4. KV rows: post writes them into the cache buffers directly (rows [len, len + W))
  st.kv.reserve(W, {1, NKV, W, HD}, mx::bfloat16);
  auto prm = mx::array({qoff, roff, koff, voff, st.kv.len, static_cast<int>(st.kv.k->shape(2))});
  auto& post = kernel_cache(sliding_ ? "post3_s" : "post3_g",
                           [&] { return std::move(make_post2(sliding_).writes_inputs()); });
  std::vector<mx::array> post_in{qs, ks, vs, qin, q_scale_, r_scale_, rel_basis_, sink_.w, F.convw[0],
                  F.convw[1], sliding_ ? dummy : F.kdyn, sliding_ ? dummy : F.vdyn,  // (unused when sliding)
                  state(0, KVW), state(1, KVW), tau, prm, *st.kv.k, *st.kv.v};
  auto po = post(post_in, {{1, NH, W, HD}, {W, NH, EXT}, {W, NH}, {1, 3 + W, KVW}, {1, 3 + W, KVW}},
                 {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::float32, mx::float32},
                 {88 * 128, W, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
  po[0] = gputime::mark(po[0], "3.post");
  st.kv.advance(W);

  // 5. attention (reads the cache buffers; ordered after post through qo / profiles)
  int start = st.kv.read_start(W), len = st.kv.len, nkeys = len - start;
  static int kchunk = std::getenv("INKSPEED_ATTN_CHUNK") ? std::atoi(std::getenv("INKSPEED_ATTN_CHUNK")) : 32;
  static int kmaxs = std::getenv("INKSPEED_ATTN_MAXS") ? std::atoi(std::getenv("INKSPEED_ATTN_MAXS")) : 64;
  int S = std::max(1, std::min(kmaxs, (nkeys + kchunk - 1) / kchunk)), chunk = (nkeys + S - 1) / S;
  auto& attn = kernel_cache(sliding_ ? "attn_s" : "attn_g", [&] { return make_attn(sliding_); });
  std::vector<mx::array> attn_in{po[0], *st.kv.k, *st.kv.v, po[1],
                                 mx::array({start, len, chunk, S})};
  auto attn_call = [&] { return attn(kbench.dep(attn_in),
                 {{W, NH, S, HD}, {W, NH, S}, {W, NH, S}},
                 {mx::float32, mx::float32, mx::float32}, {32 * 3 * W * S, NKV, 1},
                 {32 * 3 * W, 1, 1},
                 {}, std::nullopt, false, {}); };
  auto ap = ablate("attn") ? std::vector<mx::array>{mx::zeros({W, NH, S, HD}, mx::float32),
                                                    mx::zeros({W, NH, S}, mx::float32),
                                                    mx::zeros({W, NH, S}, mx::float32)}
                           : attn_call();
  ap[0] = gputime::mark(ap[0], "4.attn");
  kbench.run("attn." + kind, attn_call);
  auto& red = kernel_cache("attn_reduce", [] { return make_attn_reduce(); });
  std::vector<mx::array> red_in{ap[0], ap[1], ap[2], po[2], qs, mx::array({S, goff})};
  auto red_call = [&] {
    return red(kbench.dep(red_in), {{1, W, QW}}, {mx::bfloat16}, {128 * W * NH, 1, 1}, {128, 1, 1}, {},
               std::nullopt, false, {})[0];
  };
  auto gated = gputime::mark(red_call(), "5.reduce");
  if (gputime::on() && std::getenv("INKSPEED_GPUTIME_NOOP")) {  // a one-thread kernel: overhead
    auto& nk = kernel_cache("noop", [] {
      return mx::fast::metal_kernel("inkspeed_noop", {"a"}, {"o"}, "o[0] = a[0];");
    });
    auto n = gputime::mark(nk({gated}, {{1}}, {mx::bfloat16}, {1, 1, 1}, {1, 1, 1}, {},
                              std::nullopt, false, {})[0], "0.noop");
    gated = mx::depends({gated}, {n})[0];
  }
  kbench.run("attn_reduce", red_call);

  // 6. output projection, 7. tail: attention conv + residual + MLP read (+ controller) + norm
  auto attn_out = ablate("oproj") ? mx::zeros({1, W, D}, mx::bfloat16) + mx::sum(gated) * 0
                                   : proj(gated, out_);
  attn_out = gputime::mark(attn_out, "6.oproj");
  kbench.run("out_proj", [&] { return linear(kbench.dep(gated), out_); });
  std::vector<mx::array> blocks = closed;
  if (boundary_) blocks.push_back(x);
  ReadSpec ts{static_cast<int>(blocks.size()) + 1, 1, 1, 1, P, 3, true, boundary_, true};
  std::vector<mx::array> tin{attn_out, state(2, D), F.convw[2], x};
  tin.insert(tin.end(), blocks.begin(), blocks.end());
  tin.push_back(F.mlp_query);
  auto fnw = mx::reshape(ffn_norm_, {1, D});
  std::vector<mx::array> tctrl;
  if (msg) {
    tin.insert(tin.end(), {mx::reshape(*msg_states, {W, P, D}), msg_queries});
    tctrl = {F.cd3, F.cf3, F.cg3, fnw};
  } else {
    tin.push_back(fnw);
  }
  std::vector<mx::array> tail_extra;
  auto ffn_in = ablate("tail") ? mx::zeros({1, W, D}, mx::bfloat16) : mx::array(0.0f);
  if (ablate("tail")) tail_extra = {mx::zeros({1, W, D}, mx::float32), mx::zeros({1, 3 + W, D}, mx::float32)};
  else ffn_in = run_read(ts, tin, W, {{1, W, D}, {1, 3 + W, D}}, &tail_extra, tctrl);
  if (!ablate("tail")) ffn_in = gputime::mark(ffn_in, "7.tail" + std::string(msg ? "+msg" : ""));
  auto& residual = tail_extra[0];
  kbench.run("tail." + kind, [&] { return run_read(ts, kbench.dep(tin), W, {{1, W, D}, {1, 3 + W, D}}, nullptr, tctrl); });

  // 8. experts
  bool skip_experts = ablate("experts");
  auto fin = mx::reshape(ffn_in, {1, W, D});
  std::vector<mx::array> cb;
  // Default: our wide-load kernels for one-row decode, MLX's gathers for verify panels (faster
  // there). INKSPEED_EXPERTS=wide|mlx|shared|own forces one.
  static const char* forced = std::getenv("INKSPEED_EXPERTS");
  std::string emode = forced ? forced : (W == 1 ? "wide" : "panel");
  if (expert_cache() && emode != "wide" && emode != "panel")
    throw std::runtime_error("low-memory mode supports the wide and panel expert paths only");
  // Expert weights for the kernels: the full tensors and an identity table, or (low-memory mode)
  // the layer's slot buffers after a sync that makes this visit's routed experts resident.
  // `r` is the routed expert ids [W * 8] (routed = true) or the router scores [W, 128].
  struct ExpertWeights {
    mx::array gu_codes, gu_scales, dn_codes, dn_scales, slots;
  };
  auto expert_weights = [&](const mx::array& r, int rows, bool routed = false) -> ExpertWeights {
    auto* cache = expert_cache();
    if (!cache) {
      static const mx::array identity = [] {
        auto a = mx::arange(128, mx::int32);
        mx::eval(a);
        return a;
      }();
      return {mx::reshape(gate_up_.codes, {-1}), mx::reshape(gate_up_.scales, {-1}),
              mx::reshape(down_.codes, {-1}), mx::reshape(down_.scales, {-1}), identity};
    }
    mx::array ex = r;
    if (!routed) {
      auto& rp = kernel_cache("route_plan", [] { return make_route_plan(); });
      ex = rp({r, router_bias_}, {{rows * 8}, {rows * 8}, {1 + 128 * PLAN_STRIDE}},
              {mx::uint32, mx::float32, mx::uint32}, {256, 1, 1}, {256, 1, 1}, {}, std::nullopt,
              false, {})[0];
    }
    mx::eval(ex);  // the sync: everything up to this visit's routing
    std::vector<uint32_t> ids(ex.data<uint32_t>(), ex.data<uint32_t>() + rows * 8);
    auto slots = cache->ensure(index_, ids);
    return {cache->gu_codes(index_), cache->gu_scales(index_), cache->dn_codes(index_),
            cache->dn_scales(index_), slots};
  };
  if (skip_experts) {
    cb = {mx::astype(residual, mx::bfloat16), mx::zeros({1, 3 + W, D}, mx::float32)};
  } else if (emode == "wide") {
    auto& xin = tail_extra[2];
    auto& xrs = tail_extra[3];
    auto& er = kernel_cache("exp_router3", [] { return make_exp_router3(); });
    auto sc = er({fin, F.router}, {{W, 128}}, {mx::float32}, {96 * 128, 1, 1}, {96, 1, 1}, {},
                 std::nullopt, false, {})[0];
    sc = gputime::mark(sc, "8.w.router");
    // gate/up: GU7 (panel layout) by default; INKSPEED_GU7_S=0 restores GU4
    static int gs7 = std::getenv("INKSPEED_GU7_S") ? std::atoi(std::getenv("INKSPEED_GU7_S")) : 4;
    std::vector<mx::array> go;
    auto ew = expert_weights(sc, W);
    std::vector<mx::array> gin{sc, router_bias_, xin, xrs, ew.gu_codes, ew.gu_scales,
                               gate_up_.outer, ew.slots};
    std::vector<mx::Shape> gshapes{{W * 8, 1152}, {W * 8}, {W * 8}, {W * 8}};
    std::vector<mx::Dtype> gtypes{mx::float32, mx::uint32, mx::float32, mx::uint32};
    if (gs7 > 0) {
      auto& g7 = kernel_cache("exp_gu7_" + std::to_string(gs7), [] { return make_exp_gu7(gs7); });
      go = g7(gin, gshapes, gtypes, {32 * gs7 * W * 8 * (2304 / (2 * gs7)), 1, 1},
              {32 * gs7, 1, 1}, {}, std::nullopt, false, {});
    } else {
      auto& g4 = kernel_cache("exp_gu4_8", [] { return make_exp_gu4(8); });
      if (expert_cache()) throw std::runtime_error("GU4 does not support the expert cache");
      go = g4(std::vector<mx::array>(gin.begin(), gin.end() - 1), gshapes, gtypes,
              {256 * W * 8 * 72, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
    }
    if (route_log_on()) route_log().push_back({index_, go[1]});
    if (W > 1 && std::getenv("INKSPEED_ROUTESTATS")) {  // distinct experts per verify visit
      static long visits = 0, distinct = 0;
      auto exv = go[1];
      mx::eval(exv);
      std::set<uint32_t> u(exv.data<uint32_t>(), exv.data<uint32_t>() + W * 8);
      distinct += u.size();
      if (++visits % 480 == 0)
        fprintf(stderr, "[routes] W=%d: %.1f distinct experts of %d routed slots per visit\n", W,
                double(distinct) / visits, W * 8);
    }
    go[0] = gputime::mark(go[0], "8.w.gu");
    static int cpt = std::getenv("INKSPEED_DOWN_CPT") ? std::atoi(std::getenv("INKSPEED_DOWN_CPT")) : 128;
    auto& d4 = kernel_cache("exp_down4_" + std::to_string(cpt), [] { return make_exp_down4(cpt); });
    auto yv = d4({go[0], go[1], ew.dn_codes, ew.dn_scales, down_.outer, ew.slots},
                 {{W * 8, D}}, {mx::float32}, {4 * cpt * W * 8 * (D / cpt), 1, 1}, {4 * cpt, 1, 1},
                 {}, std::nullopt, false, {})[0];
    yv = gputime::mark(yv, "8.w.dn");
    auto& ec = kernel_cache("exp_combine2", [] { return make_exp_combine(); });
    cb = ec({yv, go[2], residual, state(3, D), F.convw[3]}, {{1, W, D}, {1, 3 + W, D}},
            {mx::bfloat16, mx::float32}, {D, 1, 1}, {64, 1, 1}, {}, std::nullopt, false, {});
  } else if (emode == "shared") {
    auto& xin = tail_extra[2];
    auto& xrs = tail_extra[3];
    auto& er = kernel_cache("exp_router3", [] { return make_exp_router3(); });
    auto sc = er({fin, F.router}, {{W, 128}}, {mx::float32}, {96 * 128, 1, 1}, {96, 1, 1}, {},
                 std::nullopt, false, {})[0];
    auto& ep = kernel_cache("exp_plan", [] { return make_exp_plan(); });
    auto plan = ep({sc, router_bias_}, {{W * 8}, {W * 8}, {1}, {W * 8}, {W * 8}, {W * 64}},
                   {mx::uint32, mx::float32, mx::int32, mx::uint32, mx::int32, mx::int32},
                   {256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
    auto& g5 = kernel_cache("exp_gu6", [] { return make_exp_gu6(); });
    auto mid = g5({plan[2], plan[3], plan[4], plan[5], xin, xrs,
                   mx::reshape(gate_up_.codes, {-1}), mx::reshape(gate_up_.scales, {-1}),
                   gate_up_.outer},
                  {{W * 8, 1152}}, {mx::float32}, {256 * W * 8 * 72, 1, 1}, {256, 1, 1}, {}, 0.0f,
                  false, {})[0];
    auto& eround = kernel_cache("exp_round", [] { return make_exp_round(); });
    auto rq = eround({mid}, {{W * 8, 1152}, {W * 8}}, {mx::float32, mx::float32},
                     {128 * W * 8, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
    auto& d5 = kernel_cache("exp_down6", [] { return make_exp_down6(); });
    auto yv = d5({plan[2], plan[3], plan[4], plan[5], rq[0], rq[1],
                  mx::reshape(down_.codes, {-1}), mx::reshape(down_.scales, {-1}), down_.outer},
                 {{W * 8, D}}, {mx::float32}, {256 * W * 8 * 36, 1, 1}, {256, 1, 1}, {}, 0.0f,
                 false, {})[0];
    auto& ec = kernel_cache("exp_combine2", [] { return make_exp_combine(); });
    cb = ec({yv, plan[1], residual, state(3, D), F.convw[3]}, {{1, W, D}, {1, 3 + W, D}},
            {mx::bfloat16, mx::float32}, {D, 1, 1}, {64, 1, 1}, {}, std::nullopt, false, {});
  } else if (emode == "panel") {
    // Each distinct expert of the panel read once (MTPLX's panel products): router, top-8 +
    // plan of distinct experts, gate/up products, SwiGLU + FP4 rounding, down products, combine.
    auto& xin = tail_extra[2];
    auto& xrs = tail_extra[3];
    auto& er = kernel_cache("exp_router3", [] { return make_exp_router3(); });
    auto sc = er({fin, F.router}, {{W, 128}}, {mx::float32}, {96 * 128, 1, 1}, {96, 1, 1}, {},
                 std::nullopt, false, {})[0];
    sc = gputime::mark(sc, "8.e.router");
    auto& rp = kernel_cache("route_plan", [] { return make_route_plan(); });
    auto pl = rp({sc, router_bias_}, {{W * 8}, {W * 8}, {1 + 128 * PLAN_STRIDE}},
                 {mx::uint32, mx::float32, mx::uint32}, {256, 1, 1}, {256, 1, 1}, {},
                 std::nullopt, false, {});
    auto ew = expert_weights(pl[0], W, /*routed=*/true);
    auto panel = [&](const PanelSpec& ps, const mx::array& xv, bool down) {
      auto& k = kernel_cache(ps.key(), [&] { return make_panel(ps); });
      int tgr = ps.S * ps.RPS;
      return k({pl[2], xv, down ? ew.dn_codes : ew.gu_codes, down ? ew.dn_scales : ew.gu_scales, ew.slots},
               {{W * 8, D}}, {mx::float32}, {(D / tgr) * 32 * ps.S, std::min(8 * W, 128), 1},
               {32 * ps.S, 1, 1}, {}, std::nullopt, false, {})[0];
    };
    // INKSPEED_PANEL_GU / _DN = "S,RPS,R,MC": threadgroup layout (simdgroups, rows a simdgroup,
    // rows a step, members a pass). The default (4,4,4,2) was fastest for both in a re-sweep on
    // M3 Ultra at 2-5 rows (4,2,2,4 before: 4 rows down 72 -> 60 us, gate/up 115 -> 105 us).
    static PanelSpec gspec = [] {
      PanelSpec s{false};
      if (auto* v = std::getenv("INKSPEED_PANEL_GU"))
        sscanf(v, "%d,%d,%d,%d", &s.S, &s.RPS, &s.R, &s.MC);
      return s;
    }();
    static PanelSpec dspec = [] {
      PanelSpec s{true};
      // FP4-rounded activations are exact in half (<= 6 significant bits, 2^-10 .. 2688)
      s.xh = !(std::getenv("INKSPEED_PANEL_XH") && std::string(std::getenv("INKSPEED_PANEL_XH")) == "0");
      if (auto* v = std::getenv("INKSPEED_PANEL_DN"))
        sscanf(v, "%d,%d,%d,%d", &s.S, &s.RPS, &s.R, &s.MC);
      return s;
    }();
    if (std::getenv("INKSPEED_ROUTESTATS")) {  // distinct experts per verify visit
      static long visits = 0, distinct = 0;
      mx::eval(pl[2]);
      distinct += pl[2].data<uint32_t>()[0];
      if (++visits % 480 == 0)
        fprintf(stderr, "[routes] W=%d: %.1f distinct experts of %d routed slots per visit\n", W,
                double(distinct) / visits, W * 8);
    }
    if (route_log_on()) route_log().push_back({index_, pl[0]});
    pl[2] = gputime::mark(pl[2], "8.e.plan");
    auto gu = gputime::mark(panel(gspec, xin, false), "8.e.gu");
    auto& act = kernel_cache("act2", [] { return make_act2(); });
    auto ac = act({gu, xrs, pl[0], gate_up_.outer}, {{W * 8, 1152}, {W * 8}},
                  {dspec.xh ? mx::float16 : mx::float32, mx::float32}, {act_nt() * W * 8, 1, 1},
                  {act_nt(), 1, 1}, {}, std::nullopt, false, {});
    ac[0] = gputime::mark(ac[0], "8.e.act");
    auto dn = gputime::mark(panel(dspec, ac[0], true), "8.e.dn");
    auto& comb = kernel_cache("combine", [] { return make_combine(); });
    cb = comb({dn, ac[1], pl[0], down_.outer, pl[1], residual, state(3, D), F.convw[3]},
              {{1, W, D}, {1, 3 + W, D}}, {mx::bfloat16, mx::float32}, {D, 1, 1}, {64, 1, 1}, {},
              std::nullopt, false, {});
  } else if (emode == "mlx") {
    // MLX's NVFP4 gathers for the products (faster than ours), fused glue around them
    auto& xin = tail_extra[2];
    auto& xrs = tail_extra[3];
    auto& er = kernel_cache("exp_router3", [] { return make_exp_router3(); });
    auto sc = ablate("g_router") ? mx::random::uniform({W, 128}, mx::random::key(index_))
                                 : er({fin, F.router}, {{W, 128}}, {mx::float32}, {96 * 128, 1, 1},
                                      {96, 1, 1}, {}, std::nullopt, false, {})[0];
    auto& tk2 = kernel_cache("topk2", [] { return make_topk2(); });
    auto tk = tk2({sc, router_bias_}, {{W * 8}, {W * 8}, {W * 8}},
                  {mx::uint32, mx::uint32, mx::float32}, {256 * ((W + 7) / 8), 1, 1}, {256, 1, 1},
                  {}, std::nullopt, false, {});
    auto gu = mx::gather_qmm(mx::reshape(xin, {W, 1, D}), gate_up_.codes, gate_up_.scales,
                             std::nullopt, tk[1], tk[0], true, 16, 4, "nvfp4", false);
    auto& act = kernel_cache("act", [] { return make_act(); });
    auto ac = ablate("g_act") ? std::vector<mx::array>{mx::zeros({W * 8, 1, 1152}) + mx::sum(gu) * 0, mx::ones({W * 8})}
                              : act({gu, xrs, tk[0], gate_up_.outer}, {{W * 8, 1, 1152}, {W * 8}},
                  {mx::float32, mx::float32}, {128 * W * 8, 1, 1}, {128, 1, 1}, {}, std::nullopt,
                  false, {});
    auto dn = mx::gather_qmm(ac[0], down_.codes, down_.scales, std::nullopt, std::nullopt, tk[0],
                             true, 16, 4, "nvfp4", false);
    auto& comb = kernel_cache("combine", [] { return make_combine(); });
    if (ablate("g_combine"))
      cb = {mx::astype(residual + mx::sum(dn) * 0, mx::bfloat16), mx::zeros({1, 3 + W, D}, mx::float32)};
    else
    cb = comb({dn, ac[1], tk[0], down_.outer, tk[2], residual, state(3, D), F.convw[3]},
              {{1, W, D}, {1, 3 + W, D}}, {mx::bfloat16, mx::float32}, {D, 1, 1}, {64, 1, 1}, {},
              std::nullopt, false, {});
  } else {
  auto& xin = tail_extra[2];
    auto& xrs = tail_extra[3];
    auto& er = kernel_cache("exp_router3", [] { return make_exp_router3(); });
    auto router_call = [&](const std::vector<mx::array>& in) {
      return er(in, {{W, 128}}, {mx::float32}, {96 * 128, 1, 1}, {96, 1, 1}, {}, std::nullopt,
                false, {})[0];
    };
    auto sc = router_call({fin, F.router});
    auto& eg = kernel_cache("exp_gu3", [] { return make_exp_gu(); });
    auto gu_codes = mx::reshape(gate_up_.codes, {-1});
    auto gu_scales = mx::reshape(gate_up_.scales, {-1});
    auto gu_call = [&](const std::vector<mx::array>& in) {
      return eg(in, {{W * 8, 1152}, {W * 8}, {W * 8}}, {mx::float32, mx::uint32, mx::float32},
                {64 * W * 8 * 288, 1, 1}, {64, 1, 1}, {}, std::nullopt, false, {});
    };
    std::vector<mx::array> go;  // {mid, ex, prob}
    std::vector<mx::array> plan;
    static bool share = std::getenv("INKSPEED_SHARE_EXPERTS") != nullptr;  // slower so far
    if (W == 1 || !share) {
      go = gu_call({sc, router_bias_, xin, xrs, gu_codes, gu_scales, gate_up_.outer});
    } else {
      auto& ep = kernel_cache("exp_plan", [] { return make_exp_plan(); });
      plan = ep({sc, router_bias_}, {{W * 8}, {W * 8}, {1}, {W * 8}, {W * 8}, {W * 64}},
                {mx::uint32, mx::float32, mx::int32, mx::uint32, mx::int32, mx::int32},
                {256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
      auto& egs = kernel_cache("exp_gu_shared", [] { return make_exp_gu_shared(); });
      auto mid = egs({plan[2], plan[3], plan[4], plan[5], xin, xrs, gu_codes, gu_scales,
                      gate_up_.outer},
                     {{W * 8, 1152}}, {mx::float32}, {64 * W * 8 * 288, 1, 1}, {64, 1, 1}, {},
                     0.0f, false, {})[0];
      go = {mid, plan[0], plan[1]};
      kbench.run("exp_plan", [&] {
        return ep(kbench.dep(std::vector<mx::array>{sc, router_bias_}),
                  {{W * 8}, {W * 8}, {1}, {W * 8}, {W * 8}, {W * 64}},
                  {mx::uint32, mx::float32, mx::int32, mx::uint32, mx::int32, mx::int32},
                  {256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
      });
      kbench.run("exp_gu_shared", [&] {
        return egs(kbench.dep(std::vector<mx::array>{plan[2], plan[3], plan[4], plan[5], xin, xrs,
                                                     gu_codes, gu_scales, gate_up_.outer}),
                   {{W * 8, 1152}}, {mx::float32}, {64 * W * 8 * 288, 1, 1}, {64, 1, 1}, {}, 0.0f,
                   false, {})[0];
      });
    }
    auto& eround = kernel_cache("exp_round", [] { return make_exp_round(); });
    auto round_call = [&](const mx::array& mid) {
      return eround({mid}, {{W * 8, 1152}, {W * 8}}, {mx::float32, mx::float32},
                    {128 * W * 8, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
    };
    auto rq = round_call(go[0]);
    auto& ed = kernel_cache("exp_down3", [] { return make_exp_down(); });
    auto dn_codes = mx::reshape(down_.codes, {-1}), dn_scales = mx::reshape(down_.scales, {-1});
    auto down_call = [&](const std::vector<mx::array>& in) {
      return ed(in, {{W * 8, D}}, {mx::float32}, {64 * W * 8 * (D / 8), 1, 1}, {64, 1, 1}, {},
                std::nullopt, false, {})[0];
    };
    mx::array yv = mx::array(0.0f);
    if (plan.empty()) {
      yv = down_call({rq[0], rq[1], go[1], dn_codes, dn_scales, down_.outer});
    } else {
      auto& eds = kernel_cache("exp_down_shared", [] { return make_exp_down_shared(); });
      yv = eds({plan[2], plan[3], plan[4], plan[5], rq[0], rq[1], dn_codes, dn_scales, down_.outer},
               {{W * 8, D}}, {mx::float32}, {64 * W * 8 * (D / 8), 1, 1}, {64, 1, 1}, {}, 0.0f,
               false, {})[0];
    }
    auto& ec = kernel_cache("exp_combine2", [] { return make_exp_combine(); });
    auto combine_call = [&](const std::vector<mx::array>& in) {
      return ec(in, {{1, W, D}, {1, 3 + W, D}}, {mx::bfloat16, mx::float32}, {D, 1, 1}, {64, 1, 1},
                {}, std::nullopt, false, {});
    };
    cb = combine_call({yv, go[2], residual, state(3, D), F.convw[3]});
    kbench.run("exp_router", [&] { return router_call(kbench.dep(std::vector<mx::array>{fin, F.router})); });
    kbench.run("exp_gu", [&] {
      return gu_call(kbench.dep(std::vector<mx::array>{sc, router_bias_, xin, xrs, gu_codes,
                                                       gu_scales, gate_up_.outer}));
    });
    kbench.run("exp_round", [&] { return round_call(kbench.dep(go[0])); });
    kbench.run("exp_down", [&] {
      return down_call(kbench.dep(std::vector<mx::array>{rq[0], rq[1], go[1], dn_codes, dn_scales,
                                                         down_.outer}));
    });
    kbench.run("exp_combine", [&] {
      return combine_call(kbench.dep(std::vector<mx::array>{yv, go[2], residual, state(3, D), F.convw[3]}));
    });
  }
  cb[0] = gputime::mark(cb[0], emode == "panel" ? "8.e.comb" : "8.experts");
  kbench.visit_done();
  // state: conv tails = last 3 history rows; tapes for a verify
  auto last3 = [&](const mx::array& h) {
    return mx::slice(h, {0, W, 0}, {1, W + 3, h.shape(2)});
  };
  st.conv[0] = last3(po[3]);
  st.conv[1] = last3(po[4]);
  st.conv[2] = last3(tail_extra[1]);
  st.conv[3] = last3(cb[1]);
  for (auto& t : st.tape) t.reset();
  if (tape) {
    st.tape[0] = po[3];
    st.tape[1] = po[4];
    st.tape[2] = tail_extra[1];
    st.tape[3] = cb[1];
  }
  if (boundary_) closed.push_back(x);
  return cb[0];
}

mx::array Layer::bench_experts(const mx::array& xin, const mx::array& sc, int W,
                               const std::string& mode) const {
  int D_ = D;
  auto rs = mx::full({W}, 0.01f);
  if (mode == "none") return mx::multiply(sc, mx::array(0.0f));
  if (mode == "gu" || mode == "dn") {
    auto& g4 = kernel_cache("exp_gu4_8", [] { return make_exp_gu4(8); });
    std::vector<mx::Shape> shapes{{W * 8, 1152}, {W * 8}, {W * 8}, {W * 8}};
    std::vector<mx::Dtype> types{mx::float32, mx::uint32, mx::float32, mx::uint32};
    if (mode == "gu")
      return g4({sc, router_bias_, xin, rs, mx::reshape(gate_up_.codes, {-1}),
                 mx::reshape(gate_up_.scales, {-1}), gate_up_.outer},
                shapes, types, {256 * W * 8 * 72, 1, 1}, {256, 1, 1}, {}, std::nullopt, false,
                {})[0];
    // down only: activation from the (cheap) input, experts from the scores' top indices
    auto ex = mx::astype(mx::reshape(mx::slice(mx::argsort(mx::negative(sc), -1), {0, 0}, {W, 8}), {-1}), mx::uint32);
    auto mid = mx::reshape(mx::slice(mx::tile(mx::reshape(xin, {W, 1, D_}), {1, 8, 1}), {0, 0, 0}, {W, 8, 1152}), {W * 8, 1152});
    auto& d4 = kernel_cache("exp_down4_64", [] { return make_exp_down4(64); });
    return d4({mid, ex, mx::reshape(down_.codes, {-1}), mx::reshape(down_.scales, {-1}), down_.outer},
              {{W * 8, D_}}, {mx::float32}, {256 * W * 8 * 36, 1, 1}, {256, 1, 1}, {},
              std::nullopt, false, {})[0];
  }
  if (mode == "dnprep") {  // the down-only mode's input prep, to subtract
    auto ex = mx::astype(mx::reshape(mx::slice(mx::argsort(mx::negative(sc), -1), {0, 0}, {W, 8}), {-1}), mx::uint32);
    auto mid = mx::reshape(mx::slice(mx::tile(mx::reshape(xin, {W, 1, D_}), {1, 8, 1}), {0, 0, 0}, {W, 8, 1152}), {W * 8, 1152});
    return mx::add(mx::sum(mid), mx::astype(mx::sum(ex), mx::float32));
  }
  if (mode == "wide" || mode == "mem") {
    auto& g4 = mode == "mem" ? kernel_cache("exp_gu4_mem", [] { return make_exp_gu4_mem(); })
                             : kernel_cache("exp_gu4_8", [] { return make_exp_gu4(8); });
    auto go = g4({sc, router_bias_, xin, rs, mx::reshape(gate_up_.codes, {-1}),
                  mx::reshape(gate_up_.scales, {-1}), gate_up_.outer},
                 {{W * 8, 1152}, {W * 8}, {W * 8}, {W * 8}},
                 {mx::float32, mx::uint32, mx::float32, mx::uint32}, {256 * W * 8 * 72, 1, 1},
                 {256, 1, 1}, {}, std::nullopt, false, {});
    auto& d4 = kernel_cache("exp_down4_64", [] { return make_exp_down4(64); });
    return d4({go[0], go[1], mx::reshape(down_.codes, {-1}), mx::reshape(down_.scales, {-1}),
               down_.outer},
              {{W * 8, D_}}, {mx::float32}, {256 * W * 8 * 36, 1, 1}, {256, 1, 1}, {},
              std::nullopt, false, {})[0];
  }
  auto& tk2 = kernel_cache("topk2", [] { return make_topk2(); });
  auto tk = tk2({sc, router_bias_}, {{W * 8}, {W * 8}, {W * 8}},
                {mx::uint32, mx::uint32, mx::float32}, {256 * ((W + 7) / 8), 1, 1}, {256, 1, 1},
                {}, std::nullopt, false, {});
  auto gu = mx::gather_qmm(mx::reshape(xin, {W, 1, D_}), gate_up_.codes, gate_up_.scales,
                           std::nullopt, tk[1], tk[0], true, 16, 4, "nvfp4", false);
  auto mid = mx::slice(gu, {0, 0, 0}, {W * 8, 1, 1152});
  return mx::gather_qmm(mid, down_.codes, down_.scales, std::nullopt, std::nullopt, tk[0], true,
                        16, 4, "nvfp4", false);
}

// Final depth read + norm before the head, as one READ launch.
mx::array fast_final(const std::vector<mx::array>& closed, const mx::array& x,
                     const mx::array& query, const mx::array& norm_w) {
  int W = x.shape(1);
  ReadSpec spec{static_cast<int>(closed.size()) + 1, 1, 1, 1, 0, 0, false, false};
  std::vector<mx::array> in{x};
  in.insert(in.end(), closed.begin(), closed.end());
  in.push_back(f32(mx::reshape(query, {1, D})));
  in.push_back(mx::reshape(norm_w, {1, D}));
  return mx::reshape(run_read(spec, in, W), {1, W, D});
}

// 4-bit affine product for 1-8 rows: out[r, v] = sum_g s_g q.x + b_g sum x, each weight word
// decoded once for every row. cap > 0: tanh soft cap (the output head). Output float32 (head) or
// bfloat16 (projections). One kernel per (rows, input type, cap, output type).
mx::array fast_qmv(const mx::array& h, const Weight& w, int n_out, float cap, mx::Dtype out_t,
                   int seg1, int seg2) {
  int W = h.shape(-2), K = h.shape(-1);
  if (!w.affine() || w.bits != 4 || W > 8 || K % 256) throw std::runtime_error("fast_qmv shape");
  int NS = h.ndim() == 3 ? h.shape(0) : 1;
  auto x = mx::reshape(h, {NS * W, K});
  bool xf = x.dtype() == mx::float32, of = out_t == mx::float32;
  static int QR = std::getenv("INKSPEED_QMV_R") ? std::atoi(std::getenv("INKSPEED_QMV_R")) : 4;
  static int QS = std::getenv("INKSPEED_QMV_S") ? std::atoi(std::getenv("INKSPEED_QMV_S")) : 4;
  int R = cap > 0 ? 4 : QR, S = cap > 0 ? 4 : QS;  // the head keeps its measured layout
  std::string key = "qmv4_" + std::to_string(W) + (xf ? "f" : "b") + (of ? "f" : "b") +
                    (cap > 0 ? "c" : "") + "_" + std::to_string(R) + "_" + std::to_string(S);
  auto& k = kernel_cache(key, [&] {
    std::ostringstream src;
    src << "const float CAP = " << flit(cap) << ";\nconstexpr int W = " << W << ";\n"
        << "constexpr bool HAS_CAP = " << (cap > 0 ? "true" : "false") << ";\n"
        << "typedef " << (of ? "float" : "bfloat16_t") << " ot;\n"
        << "constexpr int R = " << R << ", S = " << S << ";\n" << R"(
  const int K = x_shape[1], CW = K / 8, G = sc_shape[1], GS = K / G;
  const int V = n_out[0];
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  int v0 = (threadgroup_position_in_grid.x * S + sg) * R;
  // input source of these rows (segment bounds are multiples of a threadgroup's rows)
  const device auto* xs = x + ((v0 >= n_out[1]) + (v0 >= n_out[2])) * W * K;
  float acc[W][R];
  for (int r = 0; r < W; ++r) for (int q = 0; q < R; ++q) acc[r][q] = 0;
  for (int b = 0; b < K / 256; ++b) {
    int k0 = 256 * b + 8 * lane, g = k0 / GS;
    float xv[W][8], xsum[W];
#pragma unroll
    for (int r = 0; r < W; ++r) {
      for (int i = 0; i < 8; ++i) xv[r][i] = float(xs[r * K + k0 + i]);
      xsum[r] = ((xv[r][0] + xv[r][1]) + (xv[r][2] + xv[r][3])) +
                ((xv[r][4] + xv[r][5]) + (xv[r][6] + xv[r][7]));
    }
#pragma unroll
    for (int q = 0; q < R; ++q) {
      int v = min(v0 + q, V - 1);
      uint word = wq[v * CW + 32 * b + lane];
      float s = float(sc[v * G + g]), bi = float(bs[v * G + g]);
      float wv[8];
      for (int i = 0; i < 8; ++i) wv[i] = float((word >> (4 * i)) & 15u);
#pragma unroll
      for (int r = 0; r < W; ++r) {
        float d = (xv[r][0] * wv[0] + xv[r][1] * wv[1] + xv[r][2] * wv[2] + xv[r][3] * wv[3]) +
                  (xv[r][4] * wv[4] + xv[r][5] * wv[5] + xv[r][6] * wv[6] + xv[r][7] * wv[7]);
        acc[r][q] += s * d + bi * xsum[r];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < W; ++r) {
    for (int q = 0; q < R; ++q) {
      float t = simd_sum(acc[r][q]);
      if (HAS_CAP) t = CAP * tanh(t / CAP);
      if (lane == uint(q) && v0 + q < V) out[r * V + v0 + q] = ot(t);
    }
  }
)";
    return mx::fast::metal_kernel("inkspeed_" + key, {"x", "wq", "sc", "bs", "n_out"}, {"out"},
                                  src.str());
  });
  int tgs = (n_out + R * S - 1) / (R * S);
  mx::Shape shape{1, W, n_out};
  if (h.ndim() == 2) shape = {W, n_out};
  if (seg1 % (R * S) || seg2 % (R * S)) throw std::runtime_error("fast_qmv segments must align to threadgroups");
  return k({x, w.w, *w.scales, *w.biases, mx::array({n_out, seg1, seg2})}, {shape}, {out_t},
           {tgs * 32 * S, 1, 1}, {32 * S, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Quantized product for up to 8 rows on the simdgroup matrix units: out[M, N] = x[M, K] . W^T
// with 8-bit affine weights repacked by mma_pack. An 8x8 fragment's lane holds elements
// (row fm, cols fn, fn + 1) with qid = lane / 4, fm = (qid & 4) + (lane / 2) % 4,
// fn = (qid & 2) * 2 + (lane % 2) * 2 (MLX steel's BaseMMAFrag). For B = W^T (rows k, cols n),
// the 8 sub-steps of a 64-wide step need, per lane, W[fn + e][8 q + fm] for q < 8, e < 2: those
// 16 bytes are stored together. One threadgroup per CT tiles of 8 columns; its SPLIT simdgroups
// take slices of K and their accumulators are summed at the end.
namespace {
inline int mma_fm(int l) { return ((l / 4) & 4) + (l / 2) % 4; }
inline int mma_fn(int l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }
}  // namespace

MmaWeight mma_pack(const Weight& w) {
  if (!w.affine() || w.bits != 8 || w.group_size != 64) throw std::runtime_error("mma_pack: 8-bit g64 only");
  int N = w.w.shape(0), K = w.w.shape(1) * 4, S = K / 64;
  if (N % 8 || K % 64) throw std::runtime_error("mma_pack shape");
  std::vector<int32_t> idx(static_cast<size_t>(N) * K);
  size_t pos = 0;
  for (int t = 0; t < N / 8; ++t)
    for (int st = 0; st < S; ++st)
      for (int l = 0; l < 32; ++l)
        for (int jb = 0; jb < 16; ++jb) {
          int n = t * 8 + mma_fn(l) + (jb & 1), k = st * 64 + (jb >> 1) * 8 + mma_fm(l);
          idx[pos++] = n * K + k;
        }
  auto bytes = mx::reshape(mx::view(w.w, mx::uint8), {-1});
  auto packed = mx::take(bytes, mx::array(idx.data(), {static_cast<int>(idx.size())}, mx::int32));
  MmaWeight m;
  m.N = N, m.K = K;
  m.q = mx::reshape(mx::view(packed, mx::uint32), {N / 8, S, 32, 4});
  auto sb = mx::stack({mx::astype(*w.scales, mx::float32), mx::astype(*w.biases, mx::float32)}, -1);  // [N, S, 2]
  m.sb = mx::contiguous(mx::transpose(mx::reshape(sb, {N / 8, 8, S, 2}), {0, 2, 1, 3}));
  mx::eval(m.q, m.sb);
  return m;
}

mx::array mma_matmul(const mx::array& h, const MmaWeight& w, mx::Dtype out_t) {
  int K = h.shape(-1), N = w.N;
  int M = static_cast<int>(h.size() / K);
  if (K != w.K || M > 8) throw std::runtime_error("mma_matmul shape");
  static int CT0 = std::getenv("INKSPEED_MMA_CT") ? std::atoi(std::getenv("INKSPEED_MMA_CT")) : 1;
  static int target = std::getenv("INKSPEED_MMA_STEPS") ? std::atoi(std::getenv("INKSPEED_MMA_STEPS")) : 9;
  int ct = CT0;
  while (ct > 1 && (N / 8) % ct) ct /= 2;
  int steps = K / 64, split = 1;
  for (int c = 1; c <= 32; ++c)
    if (steps % c == 0 && steps / c >= target && c * ct <= 16) split = c;
  std::string key = "mmap_" + std::to_string(split) + "_" + std::to_string(ct) +
                    (out_t == mx::float32 ? "f" : "b");
  auto& k = kernel_cache(key, [&] {
    std::ostringstream src;
    src << "constexpr int SPLIT = " << split << ", CT = " << ct << ";\n"
        << "typedef " << (out_t == mx::float32 ? "float" : "bfloat16_t") << " ot;\n" << R"(
  const int K = x_shape[1], N = n_out[0], M = n_out[1], S = K / 64, STEPS = S / SPLIT;
  uint tile = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int qid = int(lane) / 4, fm = (qid & 4) + (int(lane) / 2) % 4, fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  threadgroup float O[SPLIT][CT][64];
  simdgroup_float8x8 acc[CT];
  for (int c = 0; c < CT; ++c) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const int s_first = int(sg) * STEPS;
  const device uint4* q4 = (const device uint4*)wq;
  const device float2* sb2 = (const device float2*)sb;
  uint4 qn[CT];
  float2 an[CT], bn[CT];
  for (int c = 0; c < CT; ++c) {
    int t = int(tile) * CT + c, b = t * S + s_first;
    qn[c] = q4[b * 32 + lane];
    an[c] = sb2[b * 8 + fn];
    bn[c] = sb2[b * 8 + fn + 1];
  }
  for (int st = 0; st < STEPS; ++st) {
    const int s = s_first + st;
    uint4 q[CT];
    float2 a0[CT], a1[CT];
    for (int c = 0; c < CT; ++c) { q[c] = qn[c]; a0[c] = an[c]; a1[c] = bn[c]; }
    if (st + 1 < STEPS)
      for (int c = 0; c < CT; ++c) {
        int b = (int(tile) * CT + c) * S + s + 1;
        qn[c] = q4[b * 32 + lane];
        an[c] = sb2[b * 8 + fn];
        bn[c] = sb2[b * 8 + fn + 1];
      }
    for (int q8 = 0; q8 < 8; ++q8) {
      simdgroup_float8x8 A;
      simdgroup_load(A, x + s * 64 + q8 * 8, K);
      for (int c = 0; c < CT; ++c) {
        uint word = q[c][q8 / 2];
        uint sh = (q8 % 2) * 16;
        simdgroup_float8x8 Bm;
        Bm.thread_elements()[0] = float((word >> sh) & 255u) * a0[c].x + a0[c].y;
        Bm.thread_elements()[1] = float((word >> (sh + 8)) & 255u) * a1[c].x + a1[c].y;
        simdgroup_multiply_accumulate(acc[c], A, Bm, acc[c]);
      }
    }
  }
  for (int c = 0; c < CT; ++c) simdgroup_store(acc[c], O[sg][c], 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(sg * 32 + lane); i < 64 * CT; i += 32 * SPLIT) {
    int c = i / 64, e = i % 64;
    float v = 0;
    for (int s2 = 0; s2 < SPLIT; ++s2) v += O[s2][c][e];
    int m = e / 8, col = e % 8;
    if (m < M) out[m * N + (int(tile) * CT + c) * 8 + col] = ot(v);
  }
)";
    return mx::fast::metal_kernel("inkspeed_" + key, {"x", "wq", "sb", "n_out"}, {"out"}, src.str());
  });
  auto x = mx::astype(mx::reshape(h, {M, K}), mx::float32);
  if (M < 8) x = mx::pad(x, {{0, 8 - M}, {0, 0}});
  auto shape = h.shape();
  shape.back() = N;
  auto o = k({x, w.q, w.sb, mx::array({N, M})}, {{M, N}}, {out_t},
             {(N / (8 * ct)) * 32 * split, 1, 1}, {32 * split, 1, 1}, {}, std::nullopt, false, {})[0];
  return mx::reshape(o, shape);
}

// Output head for 1-8 rows: logits = cap * tanh(unembed(x) / cap), float32.
mx::array fast_head(const mx::array& h, const Weight& w, int vocab, float cap) {
  return fast_qmv(mx::astype(mx::astype(h, w.dtype()), mx::float32), w, vocab, cap, mx::float32,
                  1 << 30, 1 << 30);
}

}  // namespace inkling
