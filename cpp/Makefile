CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
BUILD_DIR ?= build

.PHONY: all test clean

all: $(BUILD_DIR)/heston_mc

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/heston_mc: src/main.cpp include/heston.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/main.cpp -o $@

$(BUILD_DIR)/heston_tests: tests/test_heston.cpp include/heston.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_heston.cpp -o $@

test: $(BUILD_DIR)/heston_tests
	./$(BUILD_DIR)/heston_tests

clean:
	rm -rf $(BUILD_DIR)
