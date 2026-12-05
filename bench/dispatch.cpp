// How much does one MLX node cost (CPU encode + GPU), independent of the work it does?
// Build: c++ -std=c++20 -O2 bench/dispatch.cpp -I.venv/lib/python3.*/site-packages/mlx/include -L<mlx lib> -lmlx
#include <chrono>
#include <cstdio>
#include <mlx/mlx.h>
namespace mx = mlx::core;
using clk = std::chrono::steady_clock;
int main() {
  for (int size : {8, 2304, 2304 * 64}) {
    auto x = mx::ones({size}, mx::float32);
    mx::eval(x);
    for (int rep = 0; rep < 2; ++rep) {
      int n = 4000;
      auto y = x;
      auto t0 = clk::now();
      for (int i = 0; i < n; ++i) y = mx::multiply(mx::add(y, mx::array(1e-7f)), mx::array(0.999f));
      auto t1 = clk::now();
      mx::eval(y);
      auto t2 = clk::now();
      if (rep)
        printf("size %7d: build %.2f us/op | eval %.2f us/op (dependent chain of %d ops)\n", size,
               std::chrono::duration<double, std::micro>(t1 - t0).count() / (2 * n),
               std::chrono::duration<double, std::micro>(t2 - t1).count() / (2 * n), 2 * n);
    }
  }
}
