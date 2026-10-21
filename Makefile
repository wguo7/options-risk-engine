CXX      = clang++
CXXFLAGS ?= -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Iinclude
LDLIBS   = -lpthread $(if $(filter Darwin,$(shell uname)),-framework Accelerate)
SAN      := -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude

.PHONY: all test sanitize bench clean
all: build/tests build/bench_risk build/bench_mc

build/bench_%: bench/bench_%.cpp include/risk/*.h | build
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDLIBS)
build/tests: tests/test_main.cpp include/risk/*.h | build
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDLIBS)

build:
	mkdir -p build

test: build/tests
	./build/tests

sanitize: | build
	$(CXX) $(SAN) tests/test_main.cpp -o build/tests_asan $(LDLIBS) && ./build/tests_asan

bench: build/bench_risk build/bench_mc
	./build/bench_risk
	./build/bench_mc

clean:
	rm -rf build
