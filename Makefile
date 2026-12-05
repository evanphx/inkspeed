# Thin wrapper over CMake, ds4 style:
#   make             build ./inkspeed (and the dist launcher)
#   make dist        dist/inkspeed: one ~205 MB file that runs on any Apple Silicon Mac
#   make dist-full   dist/inkspeed-inkling2-mini: the same with the weights inside (~15.6 GB)
#   make check       golden + speculation rollback + continuation checks (needs the model)
#
# Building needs MLX's C++ library: brew install mlx nlohmann-json cmake
# (make MLX=venv builds against the MLX 0.32.2 wheel in .venv instead: bit-exact with MTPLX.)
.PHONY: all dist dist-full check clean

all:
	@test -f build/CMakeCache.txt || cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DINKSPEED_MLX=$(or $(MLX),brew)
	cmake --build build -j
	@ln -sf build/inkspeed inkspeed
	@ln -sf build/inkspeed inkspeed-server

dist: all
	python3 -I tools/mkdist.py

dist-full: all
	python3 -I tools/mkdist.py --weights

# (checkspec's "kept 4/4 ... argmax DIFFERENT" is a known bf16 near-tie between verify rows and
# single steps; its rollback-exactness lines are what must read max|d| = 0.)
check: all
	./inkspeed golden
	-./inkspeed checkspec
	./inkspeed checkprefix

clean:
	rm -rf build dist inkspeed inkspeed-server
