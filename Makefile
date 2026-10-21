CXX      ?= clang++
CXXFLAGS ?= -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Iinclude
LDLIBS   = -lpthread $(if $(filter Darwin,$(shell uname)),-framework Accelerate)
SAN      := -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude
GTEST_PREFIX := $(shell brew --prefix googletest 2>/dev/null)
GTEST    := $(if $(GTEST_PREFIX),-I$(GTEST_PREFIX)/include -L$(GTEST_PREFIX)/lib) -lgtest_main -lgtest

.PHONY: all test sanitize bench clean
all: build/tests build/bench_risk build/bench_mc

build/bench_%: bench/bench_%.cpp include/risk/*.h | build
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDLIBS)
build/tests: tests/risk_test.cpp include/risk/*.h | build
	$(CXX) $(CXXFLAGS) $< -o $@ $(GTEST) $(LDLIBS)

build:
	mkdir -p build

test: build/tests
	./build/tests

sanitize: | build
	$(CXX) $(SAN) tests/risk_test.cpp -o build/tests_asan $(GTEST) $(LDLIBS) && ./build/tests_asan

bench: build/bench_risk build/bench_mc
	./build/bench_risk
	./build/bench_mc

clean:
	rm -rf build
