/* Compiles tidegraph.h as C99 and calls a few functions through the C ABI. */

#include <tidegraph.h>

#include <stdio.h>
#include <string.h>

static int fail(const char* what) {
    fprintf(stderr, "%s failed: %s\n", what, tg_last_error_message());
    return 1;
}

static void release_sbm_labels(struct ArrowArray* array) {
    ++*(int*)array->private_data;
    array->release = NULL;
}
static void release_sbm_schema(struct ArrowSchema* schema) {
    schema->release = NULL;
}

struct stream_fixture {
    struct ArrowSchema schema;
    struct ArrowArray batch;
    int pages;
    int failure;
    int released;
};

static int reader_schema(struct ArrowArrayStream* stream, struct ArrowSchema* out) {
    *out = ((struct stream_fixture*)stream->private_data)->schema;
    return 0;
}
static int reader_next(struct ArrowArrayStream* stream, struct ArrowArray* out) {
    struct stream_fixture* f = (struct stream_fixture*)stream->private_data;
    if (f->pages > 0) {
        --f->pages;
        *out = f->batch;
        return 0;
    }
    out->release = NULL;
    return f->failure;
}
static const char* reader_message(struct ArrowArrayStream* stream) {
    (void)stream;
    return NULL; /* Error codes must also work without a detailed message. */
}
static void reader_release(struct ArrowArrayStream* stream) {
    ++((struct stream_fixture*)stream->private_data)->released;
    stream->release = NULL;
}

static int test_arrow_import(void) {
    /* Both child buffers remain caller-owned until the struct is released. */
    const uint32_t src[] = {0, 2}, dst[] = {1, 3};
    const void* left[] = {NULL, src};
    const void* right[] = {NULL, dst};
    const void* parent[] = {NULL};
    struct ArrowArray a = {0}, b = {0}, input = {0};
    struct ArrowSchema sa = {0}, sb = {0}, schema = {0};
    struct ArrowArray* children[] = {&a, &b};
    struct ArrowSchema* fields[] = {&sa, &sb};
    int released = 0;
    a.length = b.length = input.length = 2;
    a.n_buffers = b.n_buffers = 2;
    a.buffers = left;
    b.buffers = right;
    input.n_buffers = 1;
    input.buffers = parent;
    input.n_children = schema.n_children = 2;
    input.children = children;
    schema.children = fields;
    schema.format = "+s";
    sa.format = sb.format = "I";
    sa.name = "src";
    sb.name = "dst";
    schema.release = sa.release = sb.release = release_sbm_schema;
    input.private_data = &released;
    input.release = release_sbm_labels;
    const struct ArrowArray exported = input;
    TgArrowEdgeOptions opts = TG_ARROW_EDGE_OPTIONS_INIT;
    TgGraph* graph = NULL;
    opts.flags = 0x4000;
    if (tg_import_arrow_batch(&input, &schema, &opts, &graph) != TG_STATUS_INVALID_ARGUMENT
        || !input.release || released || graph) return fail("unrecognized Arrow flags");
    opts.flags = 0;
    char* report = NULL;
    if (tg_preflight_arrow_json(&input, &schema, &opts, &report) != TG_STATUS_OK
        || !report || !strstr(report, "recommendation") || input.release || released != 1)
        return fail("Arrow preflight");
    tg_string_free(report);
    if (tg_import_arrow_batch(&input, &schema, &opts, &graph) != TG_STATUS_INVALID_ARGUMENT
        || released != 1 || graph) return fail("consumed Arrow array");
    opts.flags = TG_IMPORT_HOST_LIMIT;
    input = exported;
    if (tg_import_arrow_batch(&input, &schema, &opts, &graph) != TG_STATUS_BUDGET_EXCEEDED
        || released != 2 || input.release || graph) return fail("Arrow budget refusal");
    opts.flags = 0;
    opts.mode = "lazy";
    opts.chunk_nodes = 1;
    input = exported;
    if (tg_import_arrow_batch(&input, &schema, &opts, &graph) != TG_STATUS_OK
        || released != 3 || input.release || !graph || !schema.release)
        return fail("Arrow lazy import");
    bool disk = false;
    if (tg_graph_is_disk_scanned(graph, &disk) != TG_STATUS_OK || !disk)
        return fail("Arrow storage mode");
    tg_graph_free(graph);
    graph = NULL;
    struct stream_fixture f = {schema, exported, 2, 0, 0};
    const struct ArrowArrayStream original = {
        reader_schema, reader_next, reader_message, reader_release, &f
    };
    struct ArrowArrayStream stream = original;
    opts.version = 0;
    if (tg_import_arrow_stream(&stream, &opts, &graph) != TG_STATUS_INVALID_ARGUMENT
        || graph || !stream.release || f.released || released != 3)
        return fail("invalid options consumed stream");
    opts.version = TG_IMPORT_OPTIONS_VERSION;
    size_t entries, logical, loops;
    if (tg_import_arrow_stream(&stream, &opts, &graph) != TG_STATUS_OK
        || !graph || stream.release || f.released != 1 || released != 5
        || tg_graph_is_disk_scanned(graph, &disk) != TG_STATUS_OK || !disk
        || tg_graph_edge_counts(graph, &entries, &logical, &loops) != TG_STATUS_OK
        || logical != 4 || loops != 0) return fail("Arrow stream import");
    tg_graph_free(graph);
    graph = NULL;
    if (tg_import_arrow_stream(&stream, &opts, &graph) != TG_STATUS_INVALID_ARGUMENT
        || graph || f.released != 1) return fail("repeated stream transfer");
    stream = original;
    f.pages = 1;
    f.failure = 5;
    if (tg_import_arrow_stream(&stream, &opts, &graph) != TG_STATUS_IO_ERROR
        || graph || stream.release || f.released != 2 || released != 6)
        return fail("late producer failure");
    stream = original;
    f.failure = 0;
    opts.mode = "full";
    if (tg_import_arrow_stream(&stream, &opts, &graph) != TG_STATUS_OK
        || !graph || stream.release || f.released != 3 || released != 6
        || tg_graph_edge_counts(graph, &entries, &logical, &loops) != TG_STATUS_OK
        || logical != 0) return fail("schema-only input");
    tg_graph_free(graph);
    schema.release(&schema);
    return 0;
}

static int test_sbm(void) {
    const uint32_t src[] = {0, 1}, dst[] = {1, 2}, labels[] = {0, 0, 1, 2};
    const void* buffers[] = {NULL, labels};
    TgGraph* graph = NULL;
    if (tg_import_edges(4, src, dst, NULL, 2, false, &graph) != TG_STATUS_OK)
        return fail("sbm input graph");
    int released = 0;
    struct ArrowArray input = {0}, sizes = {0}, pairs = {0};
    struct ArrowSchema schema = {0}, ss = {0}, ps = {0};
    uint64_t possible = 99, observed = 99;
    char* execution = NULL;
    schema.format = "I";
    schema.release = release_sbm_schema;
    for (uint32_t groups = 2; groups <= 3; ++groups) {
        input.length = 4;
        input.n_buffers = 2;
        input.buffers = buffers;
        input.private_data = &released;
        input.release = release_sbm_labels;
        TgStatus st = tg_graph_sbm_fit(graph, &input, &schema, groups, "analytic_mle", TG_ENGINE_CPU,
            &sizes, &ss, &pairs, &ps, &possible, &observed, &execution);
        if (input.release || !schema.release || released != (int)groups - 1)
            return fail("sbm input ownership");
        if (groups == 2 && (st != TG_STATUS_INVALID_ARGUMENT || sizes.release || ss.release ||
            pairs.release || ps.release || execution || possible != 99 || observed != 99))
            return fail("invalid sbm group");
        if (groups == 3 && st != TG_STATUS_OK) return fail("sbm_fit");
    }
    schema.release(&schema);
    tg_graph_free(graph);
    if (!execution || !strstr(execution, "sbm_analytic_cpu") || possible != 6 || observed != 2 ||
        sizes.length != 3 || ((const uint64_t*)sizes.buffers[1])[0] != 2 ||
        pairs.length != 6 || pairs.n_children != 5 || strcmp(ps.children[4]->format, "g"))
        return fail("sbm result");
    sizes.release(&sizes);
    ss.release(&ss);
    tg_string_free(execution);
    ps.release(&ps);
    const struct ArrowArray* p = pairs.children[4];
    /* (1,1) and (2,2) have no dyads. (0,2) has two dyads and no edges. */
    if (p->null_count != 2 || (((const uint8_t*)p->buffers[0])[0] & 63) != 27 ||
        ((const double*)p->buffers[1])[1] != 0.5 || ((const double*)p->buffers[1])[3] != 0.0)
        return fail("sbm nullable probability");
    pairs.release(&pairs);
    return 0;
}

static int test_bfs_batches(void) {
    const uint32_t src[] = {0, 1024};
    const uint32_t dst[] = {1024, 2048};
    TgGraph* graph = NULL;
    TgBatchOptions opts = TG_BATCH_OPTIONS_INIT;
    TgBatchCursor* cursor = NULL;
    char* json = NULL;
    if (tg_import_edges(2049, src, dst, NULL, 2, true, &graph) != TG_STATUS_OK)
        return fail("BFS input");
    opts.version++;
    if (tg_graph_bfs_open(graph, 0, TG_ENGINE_CPU, &opts, &cursor) != TG_STATUS_INVALID_ARGUMENT ||
        cursor != NULL) return fail("BFS accepted wrong options version");
    opts.version--;
    opts.struct_size--;
    if (tg_graph_bfs_open(graph, 0, TG_ENGINE_CPU, &opts, &cursor) != TG_STATUS_INVALID_ARGUMENT ||
        cursor != NULL) return fail("BFS accepted truncated options");
    opts.struct_size++;
    opts.flags = 8;
    if (tg_graph_bfs_open(graph, 0, TG_ENGINE_CPU, &opts, &cursor) != TG_STATUS_INVALID_ARGUMENT ||
        cursor != NULL) return fail("BFS accepted unknown option");
    opts.flags = TG_BATCH_HOST_LIMIT;
    if (tg_graph_bfs_open(graph, 0, TG_ENGINE_CPU, &opts, &cursor) != TG_STATUS_BUDGET_EXCEEDED ||
        cursor != NULL) return fail("BFS zero host limit status");
    opts.flags = TG_BATCH_CACHE_LIMIT;
    if (tg_graph_explain_bfs_batches_json(graph, 0, TG_ENGINE_CPU, &opts, &json) != TG_STATUS_OK ||
        !json || !strstr(json, "\"storage\":\"resident\"")) return fail("BFS plan");
    tg_string_free(json);
    json = NULL;
    if (tg_graph_bfs_open(graph, 0, TG_ENGINE_CPU, NULL, &cursor) != TG_STATUS_OK || !cursor)
        return fail("BFS open");
    TgBatchCursor* early = NULL;
    if (tg_graph_bfs_open(graph, 0, TG_ENGINE_CPU, NULL, &early) != TG_STATUS_OK)
        return fail("early BFS open");
    TgBatchCursor* rank = NULL;
    if (tg_graph_pagerank_open(graph, 0.5f, 0, 0.0f, TG_ENGINE_CPU, NULL, &rank)
        != TG_STATUS_INVALID_ARGUMENT || rank) return fail("invalid PageRank parameters");
    if (tg_graph_pagerank_open(graph, 0.5f, 1, 0.0f, TG_ENGINE_CPU, NULL, &rank) || !rank)
        return fail("PageRank open");
    TgBatchCursor* components = NULL;
    if (tg_graph_explain_wcc_batches_json(graph, TG_ENGINE_CPU, NULL, &json) != TG_STATUS_OK ||
        !json || !strstr(json, "\"kernel\":\"wcc_cpu_rayon\"")) return fail("WCC plan");
    tg_string_free(json);
    json = NULL;
    if (tg_graph_wcc_open(graph, TG_ENGINE_CPU, NULL, &components) || !components)
        return fail("WCC open");
    tg_graph_free(graph);
    if (tg_batch_report_json(cursor, &json) == TG_STATUS_OK || json)
        return fail("BFS premature completion");
    size_t first = 0;
    struct ArrowArray array = {0};
    struct ArrowSchema schema = {0};
    for (size_t page = 0; page < 3; page++) {
        if (tg_batch_next(components, &first, &array, &schema) || !array.release ||
            !schema.release || strcmp(schema.format, "I") || first != page * 1024 ||
            array.length != (page == 2 ? 1 : 1024) ||
            ((const uint32_t*)array.buffers[1])[0] != 0) return fail("WCC batch");
        array.release(&array);
        schema.release(&schema);
    }
    if (tg_batch_next(components, &first, &array, &schema) || array.release || schema.release ||
        tg_batch_report_json(components, &json) || !json || !strstr(json, "\"components\":2047"))
        return fail("WCC report");
    tg_string_free(json);
    tg_batch_free(components);
    json = NULL;
    for (size_t page = 0; page < 3; page++) {
        if (tg_batch_next(cursor, &first, &array, &schema) != TG_STATUS_OK || !array.release ||
            !schema.release || strcmp(schema.format, "I") || first != page * 1024 ||
            array.length != (page == 2 ? 1 : 1024) || array.null_count || array.offset ||
            ((const uint32_t*)array.buffers[1])[0] != page) return fail("BFS batch");
        if (page == 0) {
            struct ArrowArray other = {0};
            struct ArrowSchema other_schema = {0};
            size_t unchanged = 99;
            if (tg_batch_next(cursor, &unchanged, &other, &other_schema) != TG_STATUS_INVALID_ARGUMENT ||
                unchanged != 99 || other.release || other_schema.release ||
                ((const uint32_t*)array.buffers[1])[1] != UINT32_MAX) return fail("BFS live lease");
        }
        schema.release(&schema);
        array.release(&array);
        if (array.release || schema.release) return fail("BFS release");
    }
    for (int i = 0; i < 2; i++) {
        if (tg_batch_next(cursor, &first, &array, &schema) || array.release || schema.release)
            return fail("BFS end");
    }
    if (tg_batch_report_json(cursor, &json) || !json || !strstr(json, "\"output_batches\":3"))
        return fail("BFS report");
    tg_string_free(json);
    tg_batch_free(cursor);
    if (tg_batch_next(early, &first, &array, &schema) || !array.release || !schema.release)
        return fail("BFS early batch");
    tg_batch_free(early);
    if (((const uint32_t*)array.buffers[1])[1] != UINT32_MAX) return fail("BFS early release");
    array.release(&array);
    schema.release(&schema);
    tg_batch_free(NULL);
    if (tg_batch_next(rank, &first, &array, &schema) || !array.release ||
        !schema.release || strcmp(schema.format, "f") || array.length != 1024 || first != 0)
        return fail("PageRank float32");
    tg_batch_free(rank);
    const float* scores = (const float*)array.buffers[1];
    if (!scores || !(scores[0] > 0.0f && scores[0] < 1.0f)) return fail("PageRank lease");
    schema.release(&schema);
    array.release(&array);
    return 0;
}

static int test_numeric_columns(void) {
    TgGraph* graph = NULL;
    const uint32_t src[] = {0, 0};
    const uint32_t dst[] = {1, 2};
    const float weights[] = {2.5f, 3.5f};
    struct ArrowArray ids = {0}, values = {0};
    struct ArrowSchema is = {0}, vs = {0};
    if (tg_import_edges(3, src, dst, weights, 2, true, &graph) != TG_STATUS_OK)
        return fail("neighbor input");
    if (tg_graph_neighbors(graph, 0, &ids, &is, &values, NULL) != TG_STATUS_INVALID_ARGUMENT ||
        ids.release || values.release || is.release)
        return fail("partial Arrow publication");
    if (tg_graph_neighbors(graph, 2, &ids, &is, &values, &vs) != TG_STATUS_OK ||
        !ids.release || !values.release || !is.release || !vs.release || ids.length || values.length)
        return fail("empty Arrow columns");
    ids.release(&ids);
    values.release(&values);
    is.release(&is);
    vs.release(&vs);
    if (tg_graph_neighbors(graph, 0, &ids, &is, &values, &vs) != TG_STATUS_OK)
        return fail("neighbor columns");
    tg_graph_free(graph);
    if (ids.length != 2 || values.length != 2 || strcmp(is.format, "I") || strcmp(vs.format, "f"))
        return fail("neighbor Arrow types");
    is.release(&is);
    vs.release(&vs);
    if (((const uint32_t*)ids.buffers[1])[1] != 2) return fail("neighbor ID");
    ids.release(&ids);
    if (((const float*)values.buffers[1])[1] != 3.5f) return fail("neighbor weight");
    values.release(&values);
    return (ids.release || values.release || is.release || vs.release) ? fail("neighbor release") : 0;
}

static int test_import_options(void) {
    TgCsvEdgeOptions edges = TG_CSV_EDGE_OPTIONS_INIT;
    TgFeatureLoadOptions features = TG_FEATURE_LOAD_OPTIONS_INIT;
    TgCatalogOptions catalog = TG_CATALOG_OPTIONS_INIT;
    TgPgEdgeOptions pg = TG_PG_EDGE_OPTIONS_INIT;
    TgFeatureSet* result = NULL;
    char* report = NULL;
    /* No call with invalid options may open a path or contact a server. */
    edges.version++;
    if (tg_preflight_csv_json("absent", &edges, &report) != TG_STATUS_INVALID_ARGUMENT ||
        report) return fail("CSV option revision");
    features.struct_size = 2 * sizeof(uint32_t);
    if (tg_load_features_csv("absent", &features, &result) != TG_STATUS_INVALID_ARGUMENT ||
        result) return fail("truncated feature options");
    catalog.flags = TG_IMPORT_SCRATCH_LIMIT;
    if (tg_preflight_catalog_json("absent", "ipc", &catalog, &report) != TG_STATUS_INVALID_ARGUMENT ||
        report) return fail("unsupported catalog option");
    pg.flags = 8;
    if (tg_preflight_pg_json("", "select 1", &pg, 0, &report) != TG_STATUS_INVALID_ARGUMENT ||
        report) return fail("unsupported PG option");
    return 0;
}

static int test_build_options(void) {
    const float data[] = {1,1,1,1};
    TgVectorSet* v = NULL;
    TgGraph* g = NULL;
    TgBuildOptions o = TG_BUILD_OPTIONS_INIT(1,0.5f);
    if (tg_load_vectors(data,4,1,&v) != TG_STATUS_OK) return fail("load vectors");
    o.struct_size = 8;
    if (tg_build_cosine_knn(v,&o,TG_ENGINE_CPU,&g) != TG_STATUS_INVALID_ARGUMENT || g) return fail("short build options");
    o.struct_size = sizeof(o);
    o.flags = 2;
    if (tg_build_cosine_knn(v,&o,TG_ENGINE_CPU,&g) != TG_STATUS_INVALID_ARGUMENT || g) return fail("unknown build flags");
    o.flags = TG_BUILD_DISK_OUTPUT;
    if (tg_build_cosine_knn(v,&o,TG_ENGINE_CPU,&g) != TG_STATUS_INVALID_ARGUMENT || g) return fail("missing build path");
    o.flags = 0;
    o.tile_nodes = 2;
    o.neighbors = "mutual";
    if (tg_build_cosine_knn(v,&o,TG_ENGINE_CPU,&g) != TG_STATUS_OK) return fail("mutual neighbors");
    tg_vectors_free(v);
    size_t entries,logical,loops;
    if (tg_graph_edge_counts(g,&entries,&logical,&loops) != TG_STATUS_OK ||
        entries != 2 || logical != 1 || loops != 0) return fail("paired counts");
    tg_graph_free(g);
    return 0;
}

int main(void) {
    if (test_build_options()) return 1;
    if (tg_abi_version() != TG_ABI_VERSION || TG_STATUS_BUDGET_EXCEEDED != 7)
        return fail("ABI revision or status code");
    if (test_arrow_import() || test_sbm() || test_import_options() || test_bfs_batches() || test_numeric_columns()) return 1;
    const uint32_t src[] = {0, 1, 0};
    const uint32_t dst[] = {1, 2, 2};
    TgGraph* g = NULL;
    size_t num_nodes = 0;
    size_t num_edges = 0;
    bool directed = true;
    double density = 0.0;
    struct ArrowArray scores = {0};
    struct ArrowSchema score_schema = {0};

    if (tg_version_string() == NULL) {
        fputs("tg_version_string returned NULL\n", stderr);
        return 1;
    }
    if (strcmp(tg_version_string(), TG_VERSION_STRING) != 0) {
        fprintf(stderr, "header says TG_VERSION_STRING=%s, library reports %s\n", TG_VERSION_STRING,
                tg_version_string());
        return 1;
    }
    if (tg_import_edges(0, src, dst, NULL, 3, false, &g) != TG_STATUS_OK) {
        return fail("tg_import_edges");
    }
    if (tg_graph_stats(g, &num_nodes, &num_edges, &directed, &density) != TG_STATUS_OK) {
        tg_graph_free(g);
        return fail("tg_graph_stats");
    }
    size_t logical_edges = 0;
    size_t loops = 0;
    if (tg_graph_edge_counts(g, NULL, &logical_edges, &loops) != TG_STATUS_OK ||
        logical_edges != 3 || loops != 0) {
        tg_graph_free(g);
        return fail("tg_graph_edge_counts");
    }
    if (num_nodes != 3 || directed) {
        fprintf(stderr, "unexpected stats: nodes=%zu directed=%d\n", num_nodes, (int)directed);
        tg_graph_free(g);
        return 1;
    }
    if (tg_graph_pagerank(g, 0.85f, 50, 1e-6f, TG_ENGINE_CPU, &scores, NULL) == TG_STATUS_OK ||
        scores.release) return fail("PageRank invalid output slots");
    if (tg_graph_pagerank(g, 0.85f, 50, 1e-6f, TG_ENGINE_CPU, &scores, &score_schema) != TG_STATUS_OK) {
        tg_graph_free(g);
        return fail("tg_graph_pagerank");
    }
    if (!score_schema.release || !scores.release || scores.length != 3 ||
        scores.n_buffers != 2 || scores.null_count || strcmp(score_schema.format,"f") != 0)
        return fail("invalid PageRank column");
    score_schema.release(&score_schema);
    struct ArrowArray array = {0};
    struct ArrowSchema schema = {0};
    char* execution = NULL;
    if (tg_graph_mst_run(g, TG_ENGINE_CPU, "auto", &array, &schema, &execution) == TG_STATUS_OK ||
        execution || array.release || schema.release) return fail("invalid algorithm accepted");
    if (tg_graph_mst_run(g, TG_ENGINE_CPU, "kruskal", &array, &schema, &execution) != TG_STATUS_OK) {
        tg_graph_free(g);
        return fail("tg_graph_mst_run");
    }
    tg_graph_free(g);
    if (!execution || !strstr(execution, "\"actual_kernel\":\"mst_kruskal_cpu_rayon\"") ||
        !strstr(execution, "\"cpu_kernel_calls\":1")) return fail("MST execution");
    tg_string_free(execution);
    const float* pr = (const float*)scores.buffers[1];
    if (!pr || !(pr[0] > 0.0f && pr[0] < 1.0f)) return fail("PageRank after graph release");
    scores.release(&scores);
    if (scores.release || score_schema.release) return fail("PageRank Arrow release");
    if (array.length != 2 || array.n_children != 3 || schema.n_children != 3 ||
        strcmp(schema.children[2]->name, "weight") != 0 ||
        ((const uint32_t*)array.children[1]->buffers[1])[1] != 2 ||
        ((const float*)array.children[2]->buffers[1])[0] != 1.0f) return fail("MST columns");
    schema.release(&schema);
    array.release(&array);
    if (array.release || schema.release) return fail("MST Arrow release");
    puts("tidegraph C smoke test passed");
    return 0;
}
