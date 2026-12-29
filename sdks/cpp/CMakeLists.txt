cmake_minimum_required(VERSION 3.22)

# versions.toml ([sdks].cpp) holds the C++ SDK version; the synced fallback keeps standalone trees working.
get_filename_component(_tg_default_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(TIDEGRAPH_SOURCE_DIR "${_tg_default_root}" CACHE PATH
    "TideGraph repository root (contains Cargo.toml and include/tidegraph.h)")

set(_tg_cpp_sdk_version "0.5.7")
if(NOT DEFINED TIDEGRAPH_VERSION)
  set(_tg_versions_manifest "${TIDEGRAPH_SOURCE_DIR}/versions.toml")
  if(EXISTS "${_tg_versions_manifest}")
    file(READ "${_tg_versions_manifest}" _tg_versions_text)
    string(REGEX MATCH "cpp = \"([0-9]+\\.[0-9]+\\.[0-9]+)\"" _ "${_tg_versions_text}")
    set(TIDEGRAPH_VERSION "${CMAKE_MATCH_1}")
  endif()
  if(NOT TIDEGRAPH_VERSION)
    set(TIDEGRAPH_VERSION "${_tg_cpp_sdk_version}")
  endif()
endif()

project(tidegraph
  VERSION "${TIDEGRAPH_VERSION}"
  DESCRIPTION "C++20 SDK for TideGraph, a graph computing library written in Rust"
  HOMEPAGE_URL "https://tg.xyun.dev"
  LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
if(EXISTS "${TIDEGRAPH_SOURCE_DIR}/Cargo.toml")
  set(_tg_build_ffi_default ON)
else()
  set(_tg_build_ffi_default OFF)
endif()

option(TIDEGRAPH_BUILD_FFI "Build libtidegraph_ffi from the Rust workspace with cargo" ${_tg_build_ffi_default})
option(TIDEGRAPH_FFI_FLIGHT "Enable direct graph spaces and remote Workers in libtidegraph_ffi" OFF)
option(TIDEGRAPH_FFI_GPU "Enable the Rust gpu feature (CUDA and wgpu kernels) in libtidegraph_ffi" OFF)
option(TIDEGRAPH_FFI_POSTGRES "Enable the Rust postgres binary COPY connector feature in libtidegraph_ffi" OFF)
option(TIDEGRAPH_FFI_REDB "Enable the Rust redb embedded MVCC metadata store feature in libtidegraph_ffi" OFF)
option(TIDEGRAPH_FFI_OBJECT_STORE "Enable the Rust object-store GraphAr URI feature in libtidegraph_ffi" OFF)
set(TIDEGRAPH_CARGO_TARGET "" CACHE STRING
    "Rust target triple passed to cargo --target; empty uses the host toolchain")
set(TIDEGRAPH_CARGO_TARGET_DIR "${TIDEGRAPH_SOURCE_DIR}/target" CACHE PATH
    "cargo --target-dir; defaults to the workspace target directory so builds are shared")
set(TIDEGRAPH_TEST_SERVER "" CACHE FILEPATH "Optional flight,redb tidegraphd for loopback tests")
option(TIDEGRAPH_BUILD_TESTS "Build the C and C++ smoke tests" ${PROJECT_IS_TOP_LEVEL})
option(TIDEGRAPH_BUILD_EXAMPLES "Build the examples" ${PROJECT_IS_TOP_LEVEL})

# ---------------------------------------------------------------------------
# Native library: tidegraph::ffi (C ABI, shared library)
# ---------------------------------------------------------------------------
if(TIDEGRAPH_BUILD_FFI)
  find_program(CARGO_EXECUTABLE cargo REQUIRED)

  set(_tg_triple "${TIDEGRAPH_CARGO_TARGET}")
  if(_tg_triple STREQUAL "")
    execute_process(
      COMMAND rustc -vV
      OUTPUT_VARIABLE _tg_rustc_info
      OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCH "host: ([^\n]+)" _ "${_tg_rustc_info}")
    set(_tg_host_triple "${CMAKE_MATCH_1}")
    set(_tg_out_dir "${TIDEGRAPH_CARGO_TARGET_DIR}/release")
    set(_tg_cargo_target_args "")
  else()
    set(_tg_host_triple "${_tg_triple}")
    set(_tg_out_dir "${TIDEGRAPH_CARGO_TARGET_DIR}/${_tg_triple}/release")
    set(_tg_cargo_target_args --target "${_tg_triple}")
  endif()

  # File names produced by cargo for a cdylib named tidegraph_ffi.
  if(_tg_host_triple MATCHES "windows-msvc")
    if(NOT MSVC)
      message(FATAL_ERROR
        "The Rust toolchain targets ${_tg_host_triple} but the C++ compiler is not MSVC. "
        "Use MSVC, or set -DTIDEGRAPH_CARGO_TARGET=x86_64-pc-windows-gnu for MinGW.")
    endif()
    set(_tg_ffi_location "${_tg_out_dir}/tidegraph_ffi.dll")
    set(_tg_ffi_implib "${_tg_out_dir}/tidegraph_ffi.dll.lib")
  elseif(_tg_host_triple MATCHES "windows-gnu")
    set(_tg_ffi_location "${_tg_out_dir}/tidegraph_ffi.dll")
    set(_tg_ffi_implib "${_tg_out_dir}/libtidegraph_ffi.dll.a")
  elseif(_tg_host_triple MATCHES "apple")
    set(_tg_ffi_location "${_tg_out_dir}/libtidegraph_ffi.dylib")
    set(_tg_ffi_implib "")
  else()
    set(_tg_ffi_location "${_tg_out_dir}/libtidegraph_ffi.so")
    set(_tg_ffi_implib "")
  endif()

  set(_tg_ffi_features "")
  if(TIDEGRAPH_FFI_FLIGHT)
    list(APPEND _tg_ffi_features "tg-ffi/flight")
  endif()
  if(TIDEGRAPH_FFI_GPU)
    list(APPEND _tg_ffi_features "tg-ffi/gpu")
  endif()
  if(TIDEGRAPH_FFI_POSTGRES)
    list(APPEND _tg_ffi_features "tg-ffi/postgres")
  endif()
  if(TIDEGRAPH_FFI_REDB)
    list(APPEND _tg_ffi_features "tg-ffi/redb")
  endif()
  if(TIDEGRAPH_FFI_OBJECT_STORE)
    list(APPEND _tg_ffi_features "tg-ffi/object-store")
  endif()
  set(_tg_cargo_feature_args "")
  if(_tg_ffi_features)
    list(JOIN _tg_ffi_features "," _tg_ffi_features_csv)
    set(_tg_cargo_feature_args --features "${_tg_ffi_features_csv}")
  endif()

  # cargo decides what to rebuild, so the step always runs and is a no-op when up to date.
  add_custom_target(tidegraph_ffi_cargo ALL
    COMMAND "${CARGO_EXECUTABLE}" build -p tg-ffi --release --locked
            --target-dir "${TIDEGRAPH_CARGO_TARGET_DIR}"
            ${_tg_cargo_target_args} ${_tg_cargo_feature_args}
    WORKING_DIRECTORY "${TIDEGRAPH_SOURCE_DIR}"
    BYPRODUCTS "${_tg_ffi_location}" ${_tg_ffi_implib}
    COMMENT "Building libtidegraph_ffi with cargo"
    USES_TERMINAL
    VERBATIM)

  add_library(tidegraph_ffi SHARED IMPORTED GLOBAL)
  set_target_properties(tidegraph_ffi PROPERTIES
    IMPORTED_LOCATION "${_tg_ffi_location}"
    INTERFACE_INCLUDE_DIRECTORIES "${TIDEGRAPH_SOURCE_DIR}/include")
  if(_tg_ffi_implib)
    set_target_properties(tidegraph_ffi PROPERTIES IMPORTED_IMPLIB "${_tg_ffi_implib}")
  else()
    # Rust cdylibs carry no SONAME; link by name so DT_NEEDED is not an absolute build path.
    set_target_properties(tidegraph_ffi PROPERTIES IMPORTED_NO_SONAME TRUE)
  endif()
  add_dependencies(tidegraph_ffi tidegraph_ffi_cargo)
  set(_tg_c_include_dir "${TIDEGRAPH_SOURCE_DIR}/include")
else()
  # Prebuilt library, for example from a release archive or a system package.
  find_path(TIDEGRAPH_FFI_INCLUDE_DIR tidegraph.h REQUIRED)
  find_library(TIDEGRAPH_FFI_LIBRARY NAMES tidegraph_ffi tidegraph_ffi.dll REQUIRED)
  if(WIN32)
    # Install the runtime DLL in bin and the import library in lib. A .lib
    # alone cannot be loaded at runtime by a downstream find_package client.
    get_filename_component(_tg_link_dir "${TIDEGRAPH_FFI_LIBRARY}" DIRECTORY)
    find_file(TIDEGRAPH_FFI_DLL NAMES tidegraph_ffi.dll
              HINTS "${_tg_link_dir}" "${_tg_link_dir}/../bin" REQUIRED)
    get_filename_component(_tg_ffi_location "${TIDEGRAPH_FFI_DLL}" ABSOLUTE)
    get_filename_component(_tg_ffi_implib "${TIDEGRAPH_FFI_LIBRARY}" ABSOLUTE)
    add_library(tidegraph_ffi SHARED IMPORTED GLOBAL)
    set_target_properties(tidegraph_ffi PROPERTIES IMPORTED_IMPLIB "${_tg_ffi_implib}")
  else()
    get_filename_component(_tg_ffi_location "${TIDEGRAPH_FFI_LIBRARY}" ABSOLUTE)
    set(_tg_ffi_implib "")
    add_library(tidegraph_ffi UNKNOWN IMPORTED GLOBAL)
  endif()
  set_target_properties(tidegraph_ffi PROPERTIES
    IMPORTED_LOCATION "${_tg_ffi_location}"
    INTERFACE_INCLUDE_DIRECTORIES "${TIDEGRAPH_FFI_INCLUDE_DIR}")
  set(_tg_c_include_dir "${TIDEGRAPH_FFI_INCLUDE_DIR}")
endif()

add_library(tidegraph::ffi ALIAS tidegraph_ffi)

# ---------------------------------------------------------------------------
# Header-only C++ wrapper: tidegraph::tidegraph
# ---------------------------------------------------------------------------
add_library(tidegraph INTERFACE)
add_library(tidegraph::tidegraph ALIAS tidegraph)
target_include_directories(tidegraph INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(tidegraph INTERFACE cxx_std_20)
target_link_libraries(tidegraph INTERFACE tidegraph_ffi)

# Directory the loader must search when running programs from the build tree.
get_filename_component(_tg_runtime_dir "${_tg_ffi_location}" DIRECTORY)
set(TIDEGRAPH_RUNTIME_DIR "${_tg_runtime_dir}" CACHE INTERNAL "Directory containing libtidegraph_ffi")

# ---------------------------------------------------------------------------
# Tests and examples
# ---------------------------------------------------------------------------
if(TIDEGRAPH_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(TIDEGRAPH_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# ---------------------------------------------------------------------------
# Install: headers, the native library, CMake package and pkg-config file
# ---------------------------------------------------------------------------
install(FILES "${_tg_c_include_dir}/tidegraph.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(DIRECTORY include/tidegraph DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

# Dual-license texts travel with the package so downstream notices stay accurate.
foreach(_tg_license LICENSE-APACHE LICENSE-MIT)
  if(EXISTS "${TIDEGRAPH_SOURCE_DIR}/${_tg_license}")
    install(FILES "${TIDEGRAPH_SOURCE_DIR}/${_tg_license}"
      DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/tidegraph")
  endif()
endforeach()

if(WIN32)
  install(FILES "${_tg_ffi_location}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
  if(_tg_ffi_implib)
    install(FILES "${_tg_ffi_implib}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()
else()
  install(FILES "${_tg_ffi_location}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()

if(_tg_ffi_implib)
  get_filename_component(TIDEGRAPH_INSTALL_IMPLIB_NAME "${_tg_ffi_implib}" NAME)
else()
  set(TIDEGRAPH_INSTALL_IMPLIB_NAME "")
endif()
get_filename_component(TIDEGRAPH_INSTALL_LIBRARY_NAME "${_tg_ffi_location}" NAME)

set(TIDEGRAPH_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/tidegraph")
configure_package_config_file(
  cmake/tidegraphConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/tidegraphConfig.cmake"
  INSTALL_DESTINATION "${TIDEGRAPH_INSTALL_CMAKEDIR}"
  PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_BINDIR)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/tidegraphConfigVersion.cmake"
  COMPATIBILITY SameMinorVersion)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/tidegraphConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/tidegraphConfigVersion.cmake"
  DESTINATION "${TIDEGRAPH_INSTALL_CMAKEDIR}")

# pkg-config file with a prefix relative to its own location, so `cmake --install --prefix` works.
file(RELATIVE_PATH TIDEGRAPH_PC_PREFIX_REL
  "/root/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/root")
string(REGEX REPLACE "/$" "" TIDEGRAPH_PC_PREFIX_REL "${TIDEGRAPH_PC_PREFIX_REL}")
configure_file(cmake/tidegraph.pc.in "${CMAKE_CURRENT_BINARY_DIR}/tidegraph.pc" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/tidegraph.pc"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
