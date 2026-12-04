// Raw Metal: cost of N dependent tiny dispatches in one command buffer (CPU encode vs GPU time).
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <chrono>
#include <cstdio>
using clk = std::chrono::steady_clock;
static const char* src = R"(
#include <metal_stdlib>
using namespace metal;
kernel void step(device float* y [[buffer(0)]], uint i [[thread_position_in_grid]]) { y[i] = y[i] * 0.999f + 1e-7f; }
)";
int main() {
  auto dev = MTL::CreateSystemDefaultDevice();
  NS::Error* err = nullptr;
  auto lib = dev->newLibrary(NS::String::string(src, NS::UTF8StringEncoding), nullptr, &err);
  auto fn = lib->newFunction(NS::String::string("step", NS::UTF8StringEncoding));
  auto pso = dev->newComputePipelineState(fn, &err);
  auto q = dev->newCommandQueue();
  for (int mode = 0; mode < 2; ++mode)
  for (int size : {8, 2304, 147456}) {
    auto buf = dev->newBuffer(size * 4, MTL::ResourceStorageModeShared);
    for (int rep = 0; rep < 3; ++rep) {
      int n = 8000;
      auto t0 = clk::now();
      auto cb = q->commandBuffer();
      // mode 0: serial encoder (each dispatch waits for the previous); 1: MLX's style, a
      // concurrent encoder with a buffer barrier between dependent dispatches
      auto enc = cb->computeCommandEncoder(mode ? MTL::DispatchTypeConcurrent : MTL::DispatchTypeSerial);
      enc->setComputePipelineState(pso);
      enc->setBuffer(buf, 0, 0);
      for (int i = 0; i < n; ++i) {
        if (mode) enc->memoryBarrier(MTL::BarrierScopeBuffers);
        enc->dispatchThreads(MTL::Size(size, 1, 1), MTL::Size(std::min(size, 256), 1, 1));
      }
      enc->endEncoding();
      auto t1 = clk::now();
      cb->commit();
      cb->waitUntilCompleted();
      auto t2 = clk::now();
      double gpu = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e6;
      if (rep == 2)
        printf("%s size %7d: encode %.2f us/dispatch | GPU %.2f us/dispatch | wall %.2f us/dispatch\n", mode ? "concurrent+barrier" : "serial", size,
               std::chrono::duration<double, std::micro>(t1 - t0).count() / n, gpu / n,
               std::chrono::duration<double, std::micro>(t2 - t0).count() / n);
    }
  }
}
