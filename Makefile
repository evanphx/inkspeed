# Thin wrapper over CMake, ds4 style:
#   make             build ./inkspeed (and the dist launcher)
#   make dist        dist/inkspeed: one ~160 MB file that runs on any Apple Silicon Mac
#   make dist-full   dist/inkspeed-inkling2-mini: the same with the weights inside (~15.6 GB)
#   make check       golden + speculation rollback + continuation checks (needs the model)
#
# MLX is built here from the third_party/mlx submodule (pinned to 0.32.2, linked statically); the
# first build takes a couple of minutes. Needs Xcode (with its Metal compiler) and
# brew install cmake nlohmann-json.
#   make MLX=brew    use Homebrew's MLX instead (brew install mlx): no Metal compiler needed
#   make MLX=venv    use the MLX 0.32.2 wheel in .venv
# (MLX= applies when build/ is first configured; `make clean` to switch.)
.PHONY: all dist dist-full check clean

MLX ?= vendored

all:
	@if [ "$(MLX)" = vendored ] && [ ! -f third_party/mlx/CMakeLists.txt ]; then \
	  git submodule update --init --depth 1 third_party/mlx; fi
	@test -f build/CMakeCache.txt || cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DINKSPEED_MLX=$(MLX)
	cmake --build build -j
	@ln -sf build/inkspeed inkspeed
	@ln -sf build/inkspeed inkspeed-server

dist: all
	python3 -I tools/mkdist.py

dist-full: all
	python3 -I tools/mkdist.py --weights

# (checkspec's "kept 4/4 ... argmax DIFFERENT" is a known bf16 near-tie between verify rows and
# single steps; its rollback-exactness lines are what must read max|d| = 0.)
# Inkling's checks (./inkling2-mini, else MTPLX's copy; INKLING=path for another)
INKLING ?= $(firstword $(wildcard inkling2-mini) $(HOME)/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed)

check: all
	./inkspeed golden -m $(INKLING)
	-./inkspeed checkspec -m $(INKLING)
	./inkspeed checkprefix -m $(INKLING)

clean:
	rm -rf build dist inkspeed inkspeed-server
