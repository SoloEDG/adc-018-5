CXX = c++
CXXFLAGS = -O3 -std=c++20 -Wall -Wextra -Werror -fPIC
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
NATIVE_LIB := build/libmass.dylib
else
NATIVE_LIB := build/libmass.so
endif
all: $(NATIVE_LIB) build/libmass.dylib

build/libmass.dylib: native.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared $< -o $@

build/libmass.so: native.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared $< -o $@

check: all
	python3 -m unittest discover -s tests -v
bench: all
	python3 benchmark.py
bench-match: all
	python3 bench_match.py
sanitize:
	mkdir -p build
	$(CXX) -O1 -g -std=c++20 -fsanitize=address,undefined -fPIC -shared native.cpp -o build/libmass-sanitize.dylib
	ASAN_OPTIONS=detect_leaks=0 DYLD_INSERT_LIBRARIES=/Library/Developer/CommandLineTools/usr/lib/clang/21/lib/darwin/libclang_rt.asan_osx_dynamic.dylib MASSLAB_LIB=build/libmass-sanitize.dylib python3.11 -m unittest discover -s tests -v -k analytic -k cost_offsets -k limit -k reject -k gradient
