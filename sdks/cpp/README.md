# TideGraph C++ SDK

C++20 header-only wrapper over the TideGraph C ABI, packaged with CMake. It owns native handles (move-only `Graph`, `FeatureSet`, `VectorSet`), turns status codes into `tidegraph::Error`, and exposes CSR arrays as `std::span` without copying. The wrapper itself is header-only; the native `libtidegraph_ffi` shared library is linked in and must be present at run time.

Release notes: [CHANGELOG.md](../../CHANGELOG.md).

## Layout

```text
sdks/cpp/
├── CMakeLists.txt                  # targets tidegraph::tidegraph and tidegraph::ffi, install rules
├── cmake/
│   ├── tidegraphConfig.cmake.in    # find_package(tidegraph) support
│   └── tidegraph.pc.in             # pkg-config file for C and Go users
├── include/tidegraph/tidegraph.hpp
├── tests/                          # C++ and C99 smoke tests, run with ctest
└── examples/quickstart.cpp
```

## Build and test from a checkout

Requires CMake 3.22+, a C++20 compiler and a Rust toolchain. CMake runs `cargo build -p tg-ffi --release` for you.

```sh
cmake -S sdks/cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release   # single-config generators only
cmake --build build/cpp --config Release
ctest --test-dir build/cpp -C Release --output-on-failure
```

`CMAKE_BUILD_TYPE` is read by the Makefile and Ninja generators. Visual Studio and Xcode are multi-config, so they take the configuration from `--build` and `ctest -C` instead. The package version is read from the workspace `Cargo.toml`.

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `TIDEGRAPH_BUILD_FFI` | `ON` inside the repository | Build `libtidegraph_ffi` with cargo. `OFF` looks for a prebuilt library with `find_library`. |
| `TIDEGRAPH_FFI_GPU` | `OFF` | Build the library with CUDA and wgpu kernels. |
| `TIDEGRAPH_CARGO_TARGET` | empty | Rust target triple, for example `x86_64-pc-windows-gnu` when using MinGW. |
| `TIDEGRAPH_BUILD_TESTS`, `TIDEGRAPH_BUILD_EXAMPLES` | `ON` when top level | Smoke tests and the example program. |

On Windows the default Rust toolchain produces MSVC binaries, so use MSVC (`-G "Visual Studio 17 2022"` or newer), or set `TIDEGRAPH_CARGO_TARGET=x86_64-pc-windows-gnu` with MinGW.

## Use from another CMake project

Install once:

```sh
cmake --install build/cpp --config Release --prefix /opt/tidegraph
```

This installs `tidegraph.h`, `tidegraph/tidegraph.hpp`, the shared library, `lib/cmake/tidegraph/`, `lib/pkgconfig/tidegraph.pc`, and the dual-license texts under `share/doc/tidegraph`. Then:

```cmake
find_package(tidegraph 0.3 REQUIRED)   # add /opt/tidegraph to CMAKE_PREFIX_PATH
target_link_libraries(my_app PRIVATE tidegraph::tidegraph)
```

Or build it as part of your project:

```cmake
include(FetchContent)
FetchContent_Declare(tidegraph
  GIT_REPOSITORY https://github.com/xy200303/TideGraph.git
  GIT_TAG v0.3.0
  SOURCE_SUBDIR sdks/cpp)
FetchContent_MakeAvailable(tidegraph)
target_link_libraries(my_app PRIVATE tidegraph::tidegraph)
```

C programs link `tidegraph::ffi` instead, or use pkg-config: `cc app.c $(pkg-config --cflags --libs tidegraph)`.

## Example

```cpp
#include <tidegraph/tidegraph.hpp>

tidegraph::CsvEdgeOpts opts{};
opts.src_col = "from_id";
opts.dst_col = "to_id";

auto g = tidegraph::import_csv("edges.csv", opts);
auto pr = g.pagerank(0.85f);
auto [labels, modularity] = g.leiden(1.0f);

std::span<const int64_t> indptr = g.as_indptr();    // no copy
std::span<const uint32_t> indices = g.as_indices();
```

Explicitly requesting the GPU (`TG_ENGINE_GPU`) on a library built without `TIDEGRAPH_FFI_GPU`, or for an operator without a GPU kernel, throws `tidegraph::Error` with status `TG_STATUS_BACKEND_UNAVAILABLE` or `TG_STATUS_BACKEND_UNSUPPORTED`. It never falls back to the CPU.

`examples/quickstart.cpp` is a complete program: `build/cpp/examples/tidegraph_quickstart edges.csv`.
