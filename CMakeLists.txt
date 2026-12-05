cmake_minimum_required(VERSION 3.25)
# This machine's Command Line Tools ship a macOS 27 SDK newer than their linker understands;
# default to Xcode's SDK when present (override with -DCMAKE_OSX_SYSROOT=...).
set(_XCODE_SDK "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk")
if(NOT DEFINED CMAKE_OSX_SYSROOT AND EXISTS "${_XCODE_SDK}")
  set(CMAKE_OSX_SYSROOT "${_XCODE_SDK}" CACHE PATH "")
endif()
# The oldest macOS inkspeed (and the MLX built with it) runs on.
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "")
project(inkspeed LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# MLX's C++ library. By default it is built here from third_party/mlx, a submodule pinned to the
# version MTPLX 2.13.3 uses (0.32.2), and linked statically: bit-exact with MTPLX, unaffected by
# Homebrew upgrades, and safe for the MLX internals src/dispatch.cpp relies on. It needs Xcode's
# Metal compiler, and the network on the first configure (MLX fetches metal-cpp, json and fmt).
#   -DINKSPEED_MLX=brew   Homebrew's (brew install mlx): no Metal compiler needed, but its version
#                         moves with Homebrew (0.32.4 rounds quantized_matmul differently)
#   -DINKSPEED_MLX=venv   the MLX 0.32.2 wheel in .venv
#                         (uv venv .venv && uv pip install --python .venv/bin/python mlx==0.32.2)
set(INKSPEED_MLX "vendored" CACHE STRING "where MLX comes from: vendored, brew or venv")
set(MLX_LIB_DIR "")
if(INKSPEED_MLX STREQUAL "vendored")
  if(NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/mlx/CMakeLists.txt")
    message(FATAL_ERROR "third_party/mlx is empty: run `git submodule update --init` "
                        "(or configure with -DINKSPEED_MLX=brew)")
  endif()
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  foreach(opt MLX_BUILD_TESTS MLX_BUILD_EXAMPLES MLX_BUILD_BENCHMARKS MLX_BUILD_PYTHON_BINDINGS
              MLX_BUILD_PYTHON_STUBS MLX_BUILD_GGUF)
    set(${opt} OFF CACHE BOOL "" FORCE)
  endforeach()
  add_subdirectory(third_party/mlx EXCLUDE_FROM_ALL SYSTEM)
  message(STATUS "MLX from third_party/mlx (static)")
else()
  if(INKSPEED_MLX STREQUAL "venv")
    execute_process(
      COMMAND ${CMAKE_SOURCE_DIR}/.venv/bin/python -c "import mlx.core, os; print(os.path.dirname(mlx.core.__file__))"
      OUTPUT_VARIABLE MLX_PY_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    set(MLX_DIR "${MLX_PY_DIR}/share/cmake/MLX")
    find_package(MLX CONFIG REQUIRED)
  else()
    find_package(MLX CONFIG REQUIRED HINTS /opt/homebrew/opt/mlx /usr/local/opt/mlx)
  endif()
  # (from the imported target: MLXConfig's MLX_LIBRARY searches system paths first, so with
  # Homebrew's MLX installed it names that one even for the venv)
  get_target_property(_mlx_loc mlx IMPORTED_LOCATION_RELEASE)
  get_filename_component(MLX_LIB_DIR "${_mlx_loc}" DIRECTORY)
  message(STATUS "MLX ${MLX_VERSION} from ${INKSPEED_MLX}: ${MLX_LIB_DIR}")
endif()
find_package(nlohmann_json REQUIRED)

add_library(inkling STATIC
  src/weights.cpp
  src/kernels.cpp
  src/model.cpp
  src/draft.cpp
  src/fast.cpp
  src/tokenizer.cpp
  src/gputime.cpp
  src/dispatch.cpp
  src/expert_cache.cpp
  src/files.cpp
  src/chat.cpp
  src/session.cpp
  src/engine.cpp
  src/inkling_runner.cpp
  src/qwen4/chat.cpp
  src/qwen4/model.cpp
  src/qwen4/dflash.cpp
  src/cli.cpp
  src/server.cpp
)
target_include_directories(inkling PUBLIC src ${MLX_INCLUDE_DIRS})
target_link_libraries(inkling PUBLIC mlx nlohmann_json::nlohmann_json icucore edit "-framework QuartzCore")
target_compile_options(inkling PUBLIC -Wall -Wno-sign-compare)
set_target_properties(inkling PROPERTIES BUILD_RPATH "${MLX_LIB_DIR}")

add_executable(inkspeed src/main.cpp)
target_link_libraries(inkspeed PRIVATE inkling)
set_target_properties(inkspeed PROPERTIES BUILD_RPATH "${MLX_LIB_DIR}")

# The launcher of a distributable single-file inkspeed (tools/mkdist.py appends the runtime and
# the weights to it). It links nothing from MLX.
add_executable(inkspeed-stub src/stub.cpp)
target_include_directories(inkspeed-stub PRIVATE src)
target_link_libraries(inkspeed-stub PRIVATE nlohmann_json::nlohmann_json)
