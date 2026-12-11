add_executable(tidegraph_cpp_smoke smoke_test.cpp)
target_link_libraries(tidegraph_cpp_smoke PRIVATE tidegraph::tidegraph)
if(TIDEGRAPH_FFI_GPU)
  target_compile_definitions(tidegraph_cpp_smoke PRIVATE TIDEGRAPH_TEST_GPU_BUILD=1)
endif()

add_executable(tidegraph_c_smoke c_smoke.c)
target_link_libraries(tidegraph_c_smoke PRIVATE tidegraph::ffi)
set_target_properties(tidegraph_c_smoke PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)

add_test(NAME tidegraph_cpp_smoke COMMAND tidegraph_cpp_smoke)
add_test(NAME tidegraph_c_smoke COMMAND tidegraph_c_smoke)

# Let the loader find libtidegraph_ffi when the tests run from the build tree.
if(WIN32)
  set(_tg_path_var PATH)
elseif(APPLE)
  set(_tg_path_var DYLD_LIBRARY_PATH)
else()
  set(_tg_path_var LD_LIBRARY_PATH)
endif()
set_tests_properties(tidegraph_cpp_smoke tidegraph_c_smoke PROPERTIES
  ENVIRONMENT_MODIFICATION "${_tg_path_var}=path_list_prepend:${TIDEGRAPH_RUNTIME_DIR}")
