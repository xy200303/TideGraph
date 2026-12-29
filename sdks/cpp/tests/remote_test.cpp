#include <tidegraph/remote.hpp>
#include "remote_input.h"
#include <chrono>
#include <thread>
#include <type_traits>

using tidegraph::EditSnapshot;
using tidegraph::SpaceClient;

static_assert(!std::is_copy_constructible_v<SpaceClient>);
static_assert(std::is_nothrow_move_constructible_v<SpaceClient>);
static_assert(!std::is_copy_constructible_v<EditSnapshot>);
static_assert(std::is_nothrow_move_constructible_v<EditSnapshot>);

template<class Function>
static bool rejects(Function action, TgStatus code, const std::string& message = {}) {
    try {
        action();
    } catch (const tidegraph::Error& error) {
        return error.status() == code && std::string(error.what()).find(message) != std::string::npos;
    }
    return false;
}

int main(int argc, char** argv) try {
    REQUIRE(argc == 2);
    const std::string address = argv[1];
    const char* token = std::getenv("TIDEGRAPH_TOKEN");
    REQUIRE(token && *token);
    SpaceClient client(address, token, 5000);
    RemoteInput f;
    remote_init(&f);
    tidegraph::ArrowEdgeOpts opts;
    opts.mode = "full";
    opts.edge_seq_id_col = "edge_seq_id";
    opts.num_nodes_hint = 5;
    auto stream = remote_stream(&f, 0, 3);
    REQUIRE(rejects([&] {
        (void)client.import_arrow_stream(std::string("demo\0shadow", 11), &stream, 3, 20, opts);
    }, TG_STATUS_INVALID_ARGUMENT));
    REQUIRE(stream.release && f.streams_released == 0);
    auto receipt = client.import_arrow_stream("demo", &stream, 3, 20, opts);
    REQUIRE(!stream.release && f.arrays_released == 3 && f.streams_released == 1 && f.schemas_released == 1);
    REQUIRE(receipt.num_nodes == 5 && receipt.num_edges == 3 && receipt.logical_num_edges == 3);
    REQUIRE(receipt.directed && !receipt.disk_scanned && receipt.num_self_loops == 1);

    SpaceClient denied(address, "wrong-test-token");
    REQUIRE(rejects([&] { (void)denied.edit_snapshot("demo"); }, TG_STATUS_RUNTIME_ERROR, "Unauthenticated"));
    auto old = client.edit_snapshot("demo");
    REQUIRE(old.applied_seq() == 20 && old.num_nodes() == 5 && old.directed());
    auto batch = remote_batch(&f, 0, 3);
    receipt = client.import_arrow_batch("demo", &batch, &f.schema, 20, opts);
    REQUIRE(receipt.applied_seq == 20 && f.schema.release && !batch.release);
    batch = remote_batch(&f, 0, 1);
    REQUIRE(rejects([&] { (void)client.remove_edges_by_id(old, &batch, &f.schema, 21); },
                    TG_STATUS_RUNTIME_ERROR, "stale"));
    REQUIRE(!batch.release && f.arrays_released == 5);
    auto head = client.edit_snapshot("demo");
    batch = remote_batch(&f, 0, 1);
    REQUIRE(rejects([&] { (void)client.remove_edges_by_id(head, &batch, &f.schema, 21, 0); },
                    TG_STATUS_RUNTIME_ERROR, "ResourceExhausted"));
    REQUIRE(!batch.release && f.arrays_released == 6);

    // A blocking producer returning after the deadline must not release a final page.
    SpaceClient slow(address, token, 100);
    stream = remote_stream(&f, 0, 1);
    stream.get_next = [](ArrowArrayStream* reader, ArrowArray* out) {
        std::this_thread::sleep_for(std::chrono::milliseconds(180));
        return remote_next(reader, out);
    };
    REQUIRE(rejects([&] { (void)slow.remove_edges_by_id_stream(head, &stream, 1, 21); },
                    TG_STATUS_RUNTIME_ERROR, "deadline"));
    REQUIRE(!stream.release && f.streams_released == 2 && f.schemas_released == 2);
    const auto count = f.arrays_released;
    REQUIRE(client.edit_snapshot("demo").applied_seq() == 20);
    stream = remote_stream(&f, 0, 2);
    receipt = client.remove_edges_by_id_stream(head, &stream, 2, 21);
    REQUIRE(receipt.num_edges == 1 && receipt.num_self_loops == 1 && receipt.applied_seq == 21);
    REQUIRE(!stream.release && f.streams_released == 3 && f.arrays_released == count + 2);
    auto latest = client.edit_snapshot("demo");
    SpaceClient moved(std::move(client));
    auto parent = std::move(latest);
    batch = remote_batch(&f, 2, 1);
    receipt = moved.remove_edges_by_id(parent, &batch, &f.schema, 22);
    REQUIRE(!batch.release && receipt.num_edges == 0 && receipt.applied_seq == 22);
    stream = remote_stream(&f, 0, 0);
    receipt = moved.import_arrow_stream("empty", &stream, 0, 0, opts);
    REQUIRE(receipt.num_nodes == 5 && receipt.num_edges == 0);
    REQUIRE(!stream.release && f.streams_released == 4 && f.schemas_released == 4);
    REQUIRE(f.arrays_released == count + 3);
    f.schema.release(&f.schema);
    puts("C++20 space client passed");
    return 0;
} catch (const std::exception& error) {
    fprintf(stderr, "space client failed: %s\n", error.what());
    return 1;
}
