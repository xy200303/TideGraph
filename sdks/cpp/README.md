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
├── include/tidegraph/              # tidegraph.hpp, error.hpp, arrow_batch.hpp, arrow_options.hpp, batches.hpp, remote.hpp, sbm.hpp
├── tests/                          # C++ and C99 smoke tests, run with ctest
└── examples/quickstart.cpp
```

## Build and test from a checkout

Requires CMake 3.22+, a C++20 compiler and a Rust toolchain. CMake runs `cargo build -p tg-ffi --release --locked` for you.

```sh
cmake -S sdks/cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release   # single-config generators only
cmake --build build/cpp --config Release
ctest --test-dir build/cpp -C Release --output-on-failure
```

`CMAKE_BUILD_TYPE` is read by the Makefile and Ninja generators. Visual Studio and Xcode are multi-config, so they take the configuration from `--build` and `ctest -C` instead. The package version is read from `versions.toml`.

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `TIDEGRAPH_BUILD_FFI` | `ON` inside the repository | Build `libtidegraph_ffi` with cargo. `OFF` looks for a prebuilt library with `find_library`. |
| `TIDEGRAPH_FFI_DLL` | discovered beside the import library or under `../bin` | Runtime DLL for a prebuilt Windows package. Set `TIDEGRAPH_FFI_LIBRARY` to the matching import library. |
| `TIDEGRAPH_FFI_FLIGHT` | `OFF` | Build the direct space client and remote Worker transport into the Rust library. Prebuilt libraries must already include `flight`. |
| `TIDEGRAPH_TEST_SERVER` | empty | Path to a `flight,redb` server for the C and C++ loopback tests. Requires Python 3. |
| `TIDEGRAPH_FFI_GPU` | `OFF` | Build the library with CUDA and wgpu kernels. |
| `TIDEGRAPH_CARGO_TARGET` | empty | Rust target triple, for example `x86_64-pc-windows-gnu` when using MinGW. |
| `TIDEGRAPH_BUILD_TESTS`, `TIDEGRAPH_BUILD_EXAMPLES` | `ON` when top level | Smoke tests and the example program. |

On Windows the default Rust toolchain produces MSVC binaries, so use MSVC (`-G "Visual Studio 17 2022"` or newer), or set `TIDEGRAPH_CARGO_TARGET=x86_64-pc-windows-gnu` with MinGW.

## Direct graph spaces

Include `<tidegraph/remote.hpp>`. The move-only `SpaceClient` and `EditSnapshot` wrap the C99 client in `tidegraph.h`. They do not register a Worker or change local engine selection. The server authorizes each operation. Supply a business token separately from the numeric IP and port. Use a secure tunnel across untrusted networks because this synchronous transport uses plaintext HTTP/2.

```cpp
#include <tidegraph/remote.hpp>

TgSpaceReceipt mount(const std::string& token, ArrowArrayStream* input, size_t rows) {
    tidegraph::SpaceClient client("127.0.0.1:7687", token, 5000);
    tidegraph::ArrowEdgeOpts opts;
    opts.mode = "full";
    opts.edge_seq_id_col = "edge_seq_id";
    return client.import_arrow_stream("demo", input, rows, 20, opts);
}
```

Mounting requires admin access and can replace an existing space. For edits, use `edit_snapshot`, resolve IDs for that revision, then call `remove_edges_by_id` or `remove_edges_by_id_stream` with a higher sequence number. Resolve IDs again on conflict. Check the server after a timeout before issuing another write. Blocking input callbacks must enforce their own deadlines. One client accepts one operation at a time. Keep handles alive through the call. After any return or exception release only inputs whose `release` callback remains set. Batch schemas stay with the caller. See [C99](tests/remote_c_test.c) and [C++20](tests/remote_test.cpp) for complete ownership checks.

Run both clients against fresh authenticated loopback services from the repository root. On Windows append `.exe` to the server path.

```sh
cargo build --locked -p tg-server --features flight,redb --bin tidegraphd
cmake -S sdks/cpp -B build/cpp-flight -DTIDEGRAPH_FFI_FLIGHT=ON \
  -DTIDEGRAPH_TEST_SERVER="$PWD/target/debug/tidegraphd" -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp-flight --config Release
ctest --test-dir build/cpp-flight -C Release --output-on-failure --no-tests=error
```

## Use from another CMake project

Install once:

```sh
cmake --install build/cpp --config Release --prefix /opt/tidegraph
```

This installs `tidegraph.h`, `tidegraph/tidegraph.hpp`, the shared library, `lib/cmake/tidegraph/`, `lib/pkgconfig/tidegraph.pc`, and the dual-license texts under `share/doc/tidegraph`. Then:

```cmake
find_package(tidegraph CONFIG REQUIRED)   # add /opt/tidegraph to CMAKE_PREFIX_PATH
target_link_libraries(my_app PRIVATE tidegraph::tidegraph)
```

Or build it as part of your project:

```cmake
include(FetchContent)
FetchContent_Declare(tidegraph
  GIT_REPOSITORY https://github.com/xy200303/TideGraph.git
  GIT_TAG v0.4.0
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

## Fixed-membership SBM

For a simple undirected graph with unit weights, supply one group ID per internal node. The group count includes empty groups. This example assumes six nodes.

```cpp
const std::vector<uint32_t> groups{0, 0, 0, 1, 1, 1};
auto fit = graph.sbm_fit(groups, 2, "analytic_mle", TG_ENGINE_CPU);
const auto& between = fit.pairs.at(1);
if (between.probability.has_value()) {
    double p = *between.probability;
    // Use p, including zero for an observed group pair with no edges.
}
```

The rows follow increasing right group ID, then increasing left group ID. The result owns its vectors. An empty probability means that the group pair has no observable dyads. See the [native Arrow contract](../../include/tidegraph.h) for ownership and the [smoke test](tests/smoke_test.cpp) for examples.

## Ordered BFS batches

For a local graph `g`, inspect the plan and consume distances in ascending node order.

```cpp
std::stop_source stop;
tidegraph::BatchOptions options;
options.engine = TG_ENGINE_CPU;
options.host_limit_bytes = 512ULL << 20;
options.cancellation = stop.get_token();
const auto plan = g.explain_bfs_batches_json(0, options);
size_t reached = 0;
const auto report = g.bfs_batches(0, [&](size_t, std::span<const uint32_t> distances) {
    for (auto d : distances) reached += d != UINT32_MAX;
}, options);
```

The host limit is measured in bytes before the worker watermark. A lazy graph can spill distance pages to its scratch directory. Set `scratch_limit_bytes = 0` to forbid spill. Leave `chunk_cache_limit_bytes` unset for adaptive reuse or set it to zero to read through one window.

Traversal finishes before the first callback. The span borrows at most 1,024 distances and expires on return. Throw from the callback to stop delivery, or call `stop.request_stop()` from another thread to cancel traversal or delivery at a checkpoint. Cancellation raises `tidegraph::Error` with status `TG_STATUS_CANCELLED`. Only a fully consumed stream returns the final JSON report.

## Local PageRank batches

Use the same `BatchOptions` as BFS. On a lazy graph the planner can spill scores first, keeping the accumulator resident when possible. The callback receives final scores in node order after the last synchronous iteration.

```cpp
tidegraph::BatchOptions options;
options.engine = TG_ENGINE_CPU;
options.host_limit_bytes = 512ULL << 20;
const tidegraph::PageRankParams params{};
const auto plan = g.explain_pagerank_batches_json(params, options);
double mass = 0;
const auto report = g.pagerank_batches([&](size_t, std::span<const float> scores) {
    for (auto score : scores) mass += score;
}, params, options);
```

The borrowed span expires on return. Check `work.converged` in the JSON report before publishing scores. Reaching the iteration limit also produces a full stream. The `io` section includes score reads during delivery, while `work.accumulator_io` describes temporary contributions.
