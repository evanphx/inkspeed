// GPU time per pipeline stage (INKSPEED_GPUTIME=1).
//
// mark(x, tag) returns x unchanged, but when the graph is evaluated it closes MLX's current
// command buffer at that point and keeps it. After the step, every kept buffer's GPU start and
// end times give the GPU time of the stage that ended at that mark:
//   end(i) - max(start(i), end(i - 1))
// which counts execution only (not CPU encode lag), including barriers inside the stage.
// Splitting into one command buffer per stage adds a little overhead of its own.
#include "gputime.h"

#include <objc/message.h>
#include <objc/runtime.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

// Diagnostic only: reach the encoder's op count so MLX commits right after the marker.
#define private public
#include "mlx/backend/metal/device.h"
#undef private
#include "mlx/primitives.h"

namespace inkling::gputime {
namespace {

struct Kept {
  std::string tag;
  void* cb;
};
std::mutex mu;
std::vector<Kept> kept;
std::map<std::string, std::pair<double, long>> totals;  // tag -> (seconds, count)
long steps = 0;

double msg_double(void* obj, const char* sel) {
  return reinterpret_cast<double (*)(void*, SEL)>(objc_msgSend)(obj, sel_registerName(sel));
}
void msg_void(void* obj, const char* sel) {
  reinterpret_cast<void (*)(void*, SEL)>(objc_msgSend)(obj, sel_registerName(sel));
}

// INKSPEED_GPUTIME=peek: record the buffers the marks land in without splitting them; reports
// GPU busy time (union of buffer intervals) and idle gaps instead of per-stage times.
bool peek_mode() {
  static bool v = [] {
    const char* e = std::getenv("INKSPEED_GPUTIME");
    return e && std::string(e) == "peek";
  }();
  return v;
}
double peek_busy = 0, peek_gap_in = 0, peek_gap_between = 0, peek_last_end = 0;
long peek_bufs = 0;
double peek_wake = 0, peek_prev_now = 0;
long peek_wakes = 0;

// peek: wrap the queue's commandBufferWithUnretainedReferences to keep every buffer MLX makes.
IMP orig_cb_imp = nullptr;
void* peek_new_cb(void* self, SEL sel) {
  void* cb = reinterpret_cast<void* (*)(void*, SEL)>(orig_cb_imp)(self, sel);
  msg_void(cb, "retain");
  std::lock_guard<std::mutex> lock(mu);
  kept.push_back({"buf", cb});
  return cb;
}
void peek_install(void* queue) {
  static std::once_flag once;
  std::call_once(once, [&] {
    Method m = class_getInstanceMethod(object_getClass((id)queue),
                                       sel_registerName("commandBufferWithUnretainedReferences"));
    orig_cb_imp = method_setImplementation(m, (IMP)peek_new_cb);
  });
}

class Marker : public mx::UnaryPrimitive {
 public:
  Marker(mx::Stream s, std::string tag) : mx::UnaryPrimitive(s), tag_(std::move(tag)) {}
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("gputime marker is GPU-only");
  }
  void eval_gpu(const std::vector<mx::array>& in, mx::array& out) override {
    out.copy_shared_buffer(in[0]);
    auto& enc = mx::metal::get_command_encoder(stream());
    if (peek_mode()) {
      peek_install(enc.queue_.get());
      return;
    }
    void* cb = enc.get_command_buffer();
    {
      std::lock_guard<std::mutex> lock(mu);
      msg_void(cb, "retain");
      kept.push_back({tag_, cb});
    }
    if (!peek_mode()) enc.buffer_ops_ = 1 << 30;  // needs_commit(): MLX commits this buffer now
  }
  const char* name() const override { return "GpuTimeMarker"; }

 private:
  std::string tag_;
};

}  // namespace

bool on() {
  static bool v = std::getenv("INKSPEED_GPUTIME") != nullptr;
  return v;
}

mx::array mark(const mx::array& x, const std::string& tag) {
  if (!on()) return x;
  auto s = mx::default_stream(mx::Device::gpu);
  return mx::array(x.shape(), x.dtype(), std::make_shared<Marker>(s, tag), {x});
}

void step_done() {
  if (!on()) return;
  std::lock_guard<std::mutex> lock(mu);
  if (peek_mode()) {
    // completed buffers in creation order; ones still open/queued stay for the next step
    std::vector<Kept> done, pending;
    for (auto& k : kept) {
      long st = reinterpret_cast<long (*)(void*, SEL)>(objc_msgSend)(k.cb, sel_registerName("status"));
      (st >= 4 ? done : pending).push_back(k);
    }
    double prev = 0;
    bool first = true;
    for (auto& k : done) {
      double s = msg_double(k.cb, "GPUStartTime"), e = msg_double(k.cb, "GPUEndTime");
      msg_void(k.cb, "release");
      if (e - s <= 0 || s <= 0) continue;  // empty buffers carry no real timestamps
      static bool dump = std::getenv("INKSPEED_GPUTIME_DUMP") != nullptr;
      if (dump && steps >= 20 && steps < 23)
        fprintf(stderr, "  step %ld buf: gap %7.1f us  run %7.1f us\n", steps,
                1e6 * (first ? (peek_last_end > 0 ? s - peek_last_end : 0) : s - prev), 1e6 * (e - s));
      if (first) {
        if (peek_prev_now > 0) peek_wake += peek_prev_now - e, ++peek_wakes;
        if (peek_last_end > 0 && steps > 0) peek_gap_between += std::max(0.0, s - peek_last_end);
        first = false;
      } else {
        peek_gap_in += std::max(0.0, s - prev);
      }
      peek_busy += e - std::max(s, prev > 0 ? std::min(prev, e) : s);
      prev = std::max(prev, e);
      ++peek_bufs;
    }
    if (prev > 0) peek_last_end = prev;
    // The CPU is here right after the step's eval returned. The step's last buffer completes
    // (status) a little later, so compare against it next step: wake = this time - its end.
    peek_prev_now = reinterpret_cast<double (*)(void)>(dlsym(RTLD_DEFAULT, "CACurrentMediaTime"))();
    kept = pending;
    ++steps;
    return;
  }
  double prev_end = 0;
  static bool dump = std::getenv("INKSPEED_GPUTIME_DUMP") != nullptr;
  double t0 = kept.empty() ? 0 : msg_double(kept[0].cb, "GPUStartTime");
  for (auto& k : kept) {
    double s = msg_double(k.cb, "GPUStartTime"), e = msg_double(k.cb, "GPUEndTime");
    if (dump && steps == 2)
      fprintf(stderr, "  %-12s start %9.1f end %9.1f us\n", k.tag.c_str(), 1e6 * (s - t0),
              1e6 * (e - t0));
    double from = prev_end > 0 ? std::max(s, prev_end) : s;
    auto& t = totals[k.tag];
    t.first += std::max(0.0, e - from);
    t.second += 1;
    prev_end = e;
    msg_void(k.cb, "release");
  }
  kept.clear();
  ++steps;
}

void report(int skip) {
  if (!on()) return;
  std::lock_guard<std::mutex> lock(mu);
  (void)skip;
  if (peek_mode()) {
    fprintf(stderr, "[gputime peek] per step (%ld): GPU busy %.2f ms | idle inside %.2f ms | "
            "idle before step %.2f ms | %.1f buffers seen | CPU wake after GPU end %.0f us\n", steps, 1e3 * peek_busy / steps,
            1e3 * peek_gap_in / steps, 1e3 * peek_gap_between / std::max(1L, steps - 1),
            double(peek_bufs) / steps, 1e6 * peek_wake / std::max(1L, peek_wakes));
    return;
  }
  double all = 0;
  for (auto& [tag, t] : totals) all += t.first;
  fprintf(stderr, "[gputime] GPU time per step by stage (%ld steps):\n", steps);
  for (auto& [tag, t] : totals)
    fprintf(stderr, "  %-14s %8.1f us/call x%-5.1f = %7.2f ms/step (%4.1f%%)\n", tag.c_str(),
            1e6 * t.first / t.second, double(t.second) / steps, 1e3 * t.first / steps,
            100 * t.first / all);
  fprintf(stderr, "  %-14s %41.2f ms/step\n", "total", 1e3 * all / steps);
}

void reset() {
  std::lock_guard<std::mutex> lock(mu);
  peek_busy = peek_gap_in = peek_gap_between = 0;
  peek_bufs = 0;
  totals.clear();
  steps = 0;
}

}  // namespace inkling::gputime
