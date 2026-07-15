cmake_minimum_required(VERSION 3.20)
project(qflab_monte_carlo VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(qflab_quant STATIC src/monte_carlo.cpp)
target_include_directories(qflab_quant PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(qflab_quant PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(qflab_quant PRIVATE /W4 /permissive-)
else()
  target_compile_options(qflab_quant PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

add_executable(qflab_mc src/main.cpp)
target_link_libraries(qflab_mc PRIVATE qflab_quant)

enable_testing()
add_executable(qflab_cpp_tests tests/test_monte_carlo.cpp)
target_link_libraries(qflab_cpp_tests PRIVATE qflab_quant)
add_test(NAME qflab_cpp_tests COMMAND qflab_cpp_tests)
add_test(NAME qflab_mc_rejects_negative_paths COMMAND qflab_mc --paths -2)
set_tests_properties(qflab_mc_rejects_negative_paths PROPERTIES WILL_FAIL TRUE)
