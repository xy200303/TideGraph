# A standalone include checks that each public header declares its own dependencies.
foreach(header IN ITEMS error arrow_batch arrow_options remote batches sbm handle graph io operators arrow features build meta tidegraph)
  set(unit "${CMAKE_CURRENT_BINARY_DIR}/include_${header}.cpp")
  file(GENERATE OUTPUT "${unit}" CONTENT "#include <tidegraph/${header}.hpp>\n")
  add_library(tidegraph_include_${header} OBJECT "${unit}")
  target_link_libraries(tidegraph_include_${header} PRIVATE tidegraph::tidegraph)
endforeach()

set(_tg_second_tu "${CMAKE_CURRENT_BINARY_DIR}/second_tu.cpp")
file(GENERATE OUTPUT "${_tg_second_tu}" CONTENT
  "#include <tidegraph/tidegraph.hpp>\n#include <tidegraph/tidegraph.hpp>\nstd::string_view tidegraph_second_tu_version() { return tidegraph::version(); }\n")
add_executable(tidegraph_cpp_smoke smoke_test.cpp "${_tg_second_tu}")
target_link_libraries(tidegraph_cpp_smoke PRIVATE tidegraph::tidegraph)
if(TIDEGRAPH_FFI_GPU)
  target_compile_definitions(tidegraph_cpp_smoke PRIVATE TIDEGRAPH_TEST_GPU_BUILD=1)
endif()

add_executable(tidegraph_c_smoke c_smoke.c)
target_link_libraries(tidegraph_c_smoke PRIVATE tidegraph::ffi)
set_target_properties(tidegraph_c_smoke PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)

add_test(NAME tidegraph_cpp_smoke COMMAND tidegraph_cpp_smoke)
add_test(NAME tidegraph_c_smoke COMMAND tidegraph_c_smoke)

add_executable(tidegraph_c_remote remote_c_test.c)
target_link_libraries(tidegraph_c_remote PRIVATE tidegraph::ffi)
set_target_properties(tidegraph_c_remote PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
add_executable(tidegraph_cpp_remote remote_test.cpp)
target_link_libraries(tidegraph_cpp_remote PRIVATE tidegraph::tidegraph)

set(_tg_tests tidegraph_cpp_smoke tidegraph_c_smoke)
if(TIDEGRAPH_TEST_SERVER)
  if(TIDEGRAPH_BUILD_FFI AND NOT TIDEGRAPH_FFI_FLIGHT)
    message(FATAL_ERROR "TIDEGRAPH_TEST_SERVER requires TIDEGRAPH_FFI_FLIGHT=ON when building the Rust library")
  endif()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  foreach(test IN ITEMS tidegraph_c_remote tidegraph_cpp_remote)
    add_test(NAME ${test} COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/run_remote.py" "${TIDEGRAPH_TEST_SERVER}" "$<TARGET_FILE:${test}>")
    set_tests_properties(${test} PROPERTIES TIMEOUT 65)
    list(APPEND _tg_tests ${test})
  endforeach()
elseif(TIDEGRAPH_BUILD_FFI AND NOT TIDEGRAPH_FFI_FLIGHT)
  add_test(NAME tidegraph_c_remote_disabled COMMAND tidegraph_c_remote --disabled)
  list(APPEND _tg_tests tidegraph_c_remote_disabled)
endif()

# Let the loader find libtidegraph_ffi when the tests run from the build tree.
if(WIN32)
  set(_tg_path_var PATH)
elseif(APPLE)
  set(_tg_path_var DYLD_LIBRARY_PATH)
else()
  set(_tg_path_var LD_LIBRARY_PATH)
endif()
set_tests_properties(${_tg_tests} PROPERTIES
  ENVIRONMENT_MODIFICATION "${_tg_path_var}=path_list_prepend:${TIDEGRAPH_RUNTIME_DIR}")
