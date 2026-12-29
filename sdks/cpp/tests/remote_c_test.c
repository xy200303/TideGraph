/* Exercise the public C99 contract against a real HTTP/2 server. */
#include "remote_input.h"

int main(int argc, char** argv) {
    REQUIRE(argc == 2);
    TgSpaceClient* client = NULL;
    TgSpaceReceipt info;
    TgEditInfo version;
    TgEditSnapshot* parent = NULL;
    struct RemoteInput f;
    remote_init(&f);
    struct ArrowArray input = remote_batch(&f, 0, 3);
    if (!strcmp(argv[1], "--disabled")) {
        REQUIRE(tg_space_client_connect("127.0.0.1:1", NULL, 1000, &client)
                == TG_STATUS_BACKEND_UNAVAILABLE && !client);
        REQUIRE(tg_space_import_arrow_batch(NULL, "demo", &input, &f.schema, 10, NULL, &info)
                == TG_STATUS_BACKEND_UNAVAILABLE && !info.num_edges && input.release);
        struct ArrowArrayStream reader = remote_stream(&f, 0, 1);
        REQUIRE(tg_space_remove_edges_by_id_stream(NULL, NULL, &reader, 1, 11, NULL, &info)
                == TG_STATUS_BACKEND_UNAVAILABLE && reader.release);
        reader.release(&reader);
        input.release(&input);
        f.schema.release(&f.schema);
        return 0;
    }
    const char* token = getenv("TIDEGRAPH_TOKEN");
    REQUIRE(token && *token);
    REQUIRE(tg_space_client_connect("https://user:pass@localhost", token, 10, &client)
            == TG_STATUS_INVALID_ARGUMENT && !client);
    REQUIRE(!strstr(tg_last_error_message(), "pass") && !strstr(tg_last_error_message(), token));
    REQUIRE(tg_space_client_connect(argv[1], token, 0, &client) == TG_STATUS_INVALID_ARGUMENT);
    REQUIRE(tg_space_client_connect(argv[1], token, 5000, &client) == TG_STATUS_OK);
    TgArrowEdgeOptions opts = TG_ARROW_EDGE_OPTIONS_INIT;
    opts.directed = false;
    opts.mode = "full";
    opts.edge_seq_id_col = "edge_seq_id";
    opts.cache_dir = "must-not-be-sent";
    REQUIRE(tg_space_import_arrow_batch(client, "demo", &input, &f.schema, 10, &opts, &info)
            == TG_STATUS_INVALID_ARGUMENT && input.release && !f.arrays_released);
    opts.cache_dir = NULL;
    opts.version = 99;
    REQUIRE(tg_space_import_arrow_batch(client, "demo", &input, &f.schema, 10, &opts, &info)
            == TG_STATUS_INVALID_ARGUMENT && input.release);
    opts.version = TG_IMPORT_OPTIONS_VERSION;
    REQUIRE(tg_space_import_arrow_batch(client, "demo", &input, &f.schema, 10, &opts, &info)
            == TG_STATUS_OK);
    REQUIRE(!input.release && f.arrays_released == 1 && f.schema.release && !f.schemas_released);
    REQUIRE(info.applied_seq == 10 && !info.directed && !info.disk_scanned && info.num_nodes == 2);
    REQUIRE(info.num_edges == 5 && info.logical_num_edges == 3 && info.num_self_loops == 1);
    REQUIRE(tg_space_edit_snapshot(client, "demo", &parent, &version) == TG_STATUS_OK);
    REQUIRE(parent && version.applied_seq == 10 && !version.directed && version.num_nodes == 2);

    /* A reader failure after the declared last row cannot replace the graph. */
    f.failure = 5;
    f.reenter = client;
    struct ArrowArrayStream reader = remote_stream(&f, 0, 3);
    REQUIRE(tg_space_import_arrow_stream(client, "demo", &reader, 3, 20, &opts, &info)
            == TG_STATUS_IO_ERROR);
    REQUIRE(strstr(tg_last_error_message(), "producer failed at EOF") && !info.num_nodes);
    REQUIRE(f.nested == TG_STATUS_INVALID_ARGUMENT && !reader.release);
    REQUIRE(f.streams_released == 1 && f.schemas_released == 1 && f.arrays_released == 4);
    f.failure = 0;
    reader = remote_stream(&f, 0, 2);
    REQUIRE(tg_space_remove_edges_by_id_stream(client, parent, &reader, 2, 10, NULL, &info)
            == TG_STATUS_INVALID_ARGUMENT && reader.release);
    REQUIRE(tg_space_remove_edges_by_id_stream(client, parent, &reader, 2, 11, NULL, &info)
            == TG_STATUS_OK);
    REQUIRE(!reader.release && f.streams_released == 2 && f.schemas_released == 2 && f.arrays_released == 6);
    REQUIRE(info.num_edges == 1 && info.logical_num_edges == 1 && info.num_self_loops == 1);
    input = remote_batch(&f, 2, 1);
    REQUIRE(tg_space_remove_edges_by_id(client, parent, &input, &f.schema, 12, NULL, &info)
            != TG_STATUS_OK && !input.release && f.arrays_released == 7 && !info.num_edges);
    tg_edit_snapshot_free(parent);
    REQUIRE(tg_space_edit_snapshot(client, "demo", &parent, &version) == TG_STATUS_OK);
    REQUIRE(version.applied_seq == 11);
    tg_space_client_free(client);
    REQUIRE(tg_space_client_connect(argv[1], token, 5000, &client) == TG_STATUS_OK);
    input = remote_batch(&f, 2, 1);
    REQUIRE(tg_space_remove_edges_by_id(client, parent, &input, &f.schema, 12, NULL, &info)
            == TG_STATUS_OK && info.num_edges == 0 && info.applied_seq == 12);
    tg_edit_snapshot_free(parent);
    tg_space_client_free(client);
    f.schema.release(&f.schema);
    REQUIRE(f.arrays_released == 8 && f.schemas_released == 3);
    puts("C99 space client passed");
    return 0;
}
