// Smoke test for the C++ wrapper: import, algorithms, CSR views, errors and handle moves.

#include <tidegraph/tidegraph.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <utility>
#include <vector>

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

// Two triangles joined by one bridge edge: 0-1-2 and 3-4-5, bridge 2-3.
tidegraph::Graph two_triangles() {
    const std::vector<uint32_t> src{0, 1, 0, 3, 4, 3, 2};
    const std::vector<uint32_t> dst{1, 2, 2, 4, 5, 5, 3};
    return tidegraph::import_edges(src, dst);
}

void test_sbm() {
    std::vector<uint32_t> groups{0, 0, 0, 1, 1, 1};
    const auto fit = two_triangles().sbm_fit(groups, 4, "analytic_mle", TG_ENGINE_CPU);
    CHECK(fit.group_sizes == std::vector<uint64_t>({3, 3, 0, 0}));
    CHECK(fit.possible_dyads == 15 && fit.observed_edges == 7 && fit.pairs.size() == 10);
    CHECK(fit.pairs[1].left == 0 && fit.pairs[1].right == 1);
    CHECK(fit.pairs[1].possible_dyads == 9 && fit.pairs[1].observed_edges == 1);
    CHECK(fit.pairs[1].probability == 1.0 / 9.0 && fit.pairs[2].probability == 1.0);
    CHECK(!fit.pairs[3].probability && !fit.pairs[9].probability);
    CHECK(fit.execution_json.find("sbm_analytic_cpu") != std::string::npos);
    bool rejected = false;
    try {
        (void)two_triangles().sbm_fit(groups, 2, "unsupported", TG_ENGINE_CPU);
    } catch (const tidegraph::Error& e) {
        rejected = e.status() == TG_STATUS_INVALID_ARGUMENT;
    }
    CHECK(rejected);
}

void test_versioned_rule_pipeline() {
    auto graph = tidegraph::build_from_kernel_json(
        R"({"num_nodes":3})",
        R"({"ir_version":1,"weight_expr":{"op":"const","val":1},"top_k":1,"tile_nodes":2})",
        TG_ENGINE_CPU);
    auto mapped = graph.map_edges_kernel_json(
        R"({"ir_version":1,"weight_expr":{"op":"binary","func":"mul","lhs":{"op":"edge_weight"},"rhs":{"op":"const","val":2}}})");
    const auto result = mapped.propagate_json(
        R"({"ir_version":1,"message_expr":{"op":"binary","func":"mul","lhs":{"op":"current_state","side":"u"},"rhs":{"op":"edge_weight"}},"init_state":[1,2,3],"max_iters":1})",
        TG_ENGINE_CPU);
    const std::vector<float> expected{10, 2, 0};
    CHECK(result.states == expected);
}

void test_structure() {
    auto g = two_triangles();
    CHECK(g.num_nodes() == 6);
    CHECK(!g.is_directed());
    CHECK(g.has_edge(2, 3));
    CHECK(g.has_edge(3, 2));
    CHECK(!g.has_edge(0, 5));

    const auto indptr = g.as_indptr();
    const auto indices = g.as_indices();
    CHECK(indptr.size() == g.num_nodes() + 1);
    CHECK(static_cast<size_t>(indptr.back()) == indices.size());
}

void test_algorithms() {
    auto g = two_triangles();

    const auto pr = g.pagerank(0.85f, 100, 1e-6f, TG_ENGINE_CPU);
    const double sum = std::accumulate(pr.begin(), pr.end(), 0.0);
    CHECK(pr.size() == 6);
    CHECK(std::abs(sum - 1.0) < 1e-4);

    const auto [hubs, auth] = g.hits(1, 0.0f, TG_ENGINE_CPU);
    const auto ev = g.eigenvector_centrality(1, 0.0f, TG_ENGINE_CPU);
    const auto katz = g.katz_centrality(0.1f, 1.0f, 1, 0.0f, TG_ENGINE_CPU);
    const std::array<uint32_t, 1> anchor{0};
    const auto ppr = g.ppr(anchor, 0.5f, 1, 0.0f, TG_ENGINE_CPU);
    CHECK(hubs.size() == 6 && auth.size() == 6 && ev.size() == 6 && katz.size() == 6);
    CHECK(ppr.size() == 6 && ppr[0] == 0.5f && ppr[1] == 0.25f && ppr[2] == 0.25f);
    // One step from uniform hubs produces degrees, followed by neighbor degree sums.
    CHECK(std::abs(auth[2] - 3.0 / std::sqrt(34.0)) < 1e-6);
    CHECK(std::abs(hubs[2] - 7.0 / std::sqrt(198.0)) < 1e-6);
    CHECK(std::abs(ev[2] - auth[2]) < 1e-6);
    CHECK(std::abs(katz[2] - 1.0 / std::sqrt(6.0)) < 1e-6);

    const auto [labels, q] = g.leiden(1.0f, TG_ENGINE_CPU);
    CHECK(labels.size() == 6);
    CHECK(labels[0] == labels[1] && labels[1] == labels[2]);
    CHECK(labels[3] == labels[4] && labels[4] == labels[5]);
    CHECK(labels[0] != labels[3]);
    CHECK(q > 0.0);

    // Same canonical graph and numbers as the Python and Go parity suites.
    CHECK(g.triangles(TG_ENGINE_CPU).total_triangles == 2);
    CHECK(g.num_nodes() == 6);
    CHECK(g.num_edges() == 14);
    CHECK(g.logical_num_edges() == 7);
    CHECK(g.num_self_loops() == 0);

    const std::array<uint32_t, 1> seed{0};
    const auto sub = g.subgraph(seed, 1);
    CHECK(sub.num_nodes() == 3);
}

// Operators and topology queries that C++ gained together with the C ABI extensions.
void test_topology_and_structural_operators() {
    auto g = two_triangles();

    const auto [ids, weights] = g.neighbors(0);
    CHECK(ids.size() == 2 && weights.size() == 2);
    CHECK((ids[0] == 1 || ids[0] == 2));

    const auto histogram = g.degree_histogram();
    CHECK(!histogram.empty());
    CHECK(std::accumulate(histogram.begin(), histogram.end(), uint64_t{0}) == 6);

    const auto transposed = g.transpose();
    CHECK(transposed.num_nodes() == 6);
    CHECK(transposed.has_edge(1, 0));
    CHECK(transposed.has_edge(0, 1));

    const std::array<uint32_t, 2> keep{0, 1};
    const auto induced = g.induced_subgraph(keep);
    CHECK(induced.num_nodes() == 2);
    CHECK(induced.has_edge(0, 1));

    const std::vector<uint32_t> filter_src{0, 1, 2};
    const std::vector<uint32_t> filter_dst{1, 2, 0};
    const std::vector<float> filter_weights{1.0f, 0.9f, 0.2f};
    const auto weighted = tidegraph::import_edges(filter_src, filter_dst, filter_weights, false);
    CHECK(weighted.num_edges() == 6);
    const auto filtered = weighted.filter_edges(0.5f);
    CHECK(filtered.num_edges() == 4);

    const auto forest = g.mst(TG_ENGINE_CPU);
    CHECK(forest.size() == 5);
    std::string execution;
    CHECK(g.mst(TG_ENGINE_CPU, "kruskal", &execution) == forest);
    CHECK(execution.find("\"actual_kernel\":\"mst_kruskal_cpu_rayon\"") != std::string::npos);
    CHECK(execution.find("\"full_materializations\":0") != std::string::npos);
    CHECK(g.mst(TG_ENGINE_CPU, "boruvka") == forest);
    CHECK(g.explain_mst_json(TG_ENGINE_CPU).find("mst_boruvka_cpu") != std::string::npos);
    for (const auto& [src, dst, weight] : forest) {
        CHECK(src < 6 && dst < 6 && weight >= 0.0f);
    }

    const auto path = g.astar(0, 5, TG_ENGINE_CPU);
    CHECK(path.found);
    CHECK(path.path.size() == 4);  // 0 -> 2 -> 3 -> 5, three unit edges
    CHECK(std::abs(path.distance - 3.0f) < 1e-6f);
    CHECK(path.path.front() == 0);
    CHECK(path.path.back() == 5);

    // Node 6 exists but is isolated, so A* reports "not found" instead of failing the call.
    const std::vector<uint32_t> iso_src{0, 1};
    const std::vector<uint32_t> iso_dst{1, 2};
    const auto with_isolated = tidegraph::import_edges(iso_src, iso_dst, {}, false, 7);
    const auto no_path = with_isolated.astar(0, 6, TG_ENGINE_CPU);
    CHECK(!no_path.found);
    CHECK(no_path.path.empty());

    const auto cut = g.articulation_points(TG_ENGINE_CPU);
    CHECK(cut.size() == 2);

    const auto bridges = g.bridges(TG_ENGINE_CPU);
    CHECK(bridges.size() == 1);
    const auto [bridge_src, bridge_dst] = bridges.front();
    CHECK((bridge_src == 2 && bridge_dst == 3) || (bridge_src == 3 && bridge_dst == 2));

    const auto harmonic = g.harmonic_centrality(0, TG_ENGINE_CPU);
    CHECK(harmonic.size() == 6);
    for (float value : harmonic) {
        CHECK(value >= 0.0f);
    }

    const auto clustering = g.clustering_coefficient(TG_ENGINE_CPU);
    CHECK(clustering.size() == 6);
    CHECK(std::abs(clustering[0] - 1.0f) < 1e-6f);

    const auto [labels, modularity] = g.louvain(1.0f, TG_ENGINE_CPU);
    CHECK(labels.size() == 6);
    CHECK(modularity > 0.0);

    // The graph came from an in-memory edge list, so it carries no vertex names.
    CHECK(g.node_names().empty());
}

void test_move_only_handle() {
    auto a = two_triangles();
    auto b = std::move(a);
    CHECK(b.num_nodes() == 6);
}

// Without the gpu feature an explicit GPU request must fail, never fall back to the CPU.
void test_explicit_gpu_fails_on_cpu_build() {
#ifndef TIDEGRAPH_TEST_GPU_BUILD
    auto g = two_triangles();
    bool threw = false;
    try {
        (void)g.pagerank(0.85f, 10, 1e-6f, TG_ENGINE_GPU);
    } catch (const tidegraph::Error& e) {
        threw = true;
        CHECK(e.status() == TG_STATUS_BACKEND_UNAVAILABLE || e.status() == TG_STATUS_BACKEND_UNSUPPORTED);
    }
    CHECK(threw);
#endif
}

void test_disk_removal() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path() / ("tg_cpp_edits_" + std::to_string(stamp));
    CHECK(fs::create_directory(root));
    {
        const std::array<uint32_t, 2> src{0,0}, dst{1,1};
        const std::array<int64_t, 2> seq{41,42};
        const std::array<uint16_t, 2> types{1,2};
        const std::array<float, 2> weights{2,3};
        auto base = tidegraph::import_typed_edges(src, dst, weights, types, seq, {}, false, 3);
        const auto prefix = (root / "base").string();
        const auto next = (root / "next").string();
        base.export_ipc(prefix);
        auto disk = tidegraph::import_ipc(prefix, {"lazy", 1});
        const void* data[][2] = {{nullptr, src.data()}, {nullptr, dst.data()}, {nullptr, seq.data()}};
        const void* parent[] = {nullptr};
        ArrowSchema fields[3]{}, schema{};
        ArrowArray columns[3]{}, input{};
        ArrowSchema* children[] = {&fields[0], &fields[1], &fields[2]};
        ArrowArray* arrays[] = {&columns[0], &columns[1], &columns[2]};
        int releases = 0;
        for (int i=0; i<3; ++i) {
            fields[i].format = i==2 ? "l" : "I";
            fields[i].release = [](ArrowSchema* column) { column->release = nullptr; };
            columns[i].length = 1;
            columns[i].buffers = data[i];
            columns[i].n_buffers = 2;
        }
        fields[0].name = "src";
        fields[1].name = "dst";
        fields[2].name = "wrong";
        schema.format = "+s";
        schema.n_children = input.n_children = 3;
        schema.children = children;
        schema.release = fields[0].release;
        input.children = arrays;
        input.buffers = parent;
        input.length = input.n_buffers = 1;
        input.private_data = &releases;
        input.release = [](ArrowArray* a) {
            ++*static_cast<int*>(a->private_data);
            a->release = nullptr;
        };
        const auto exported = input;
        bool rejected = false;
        try { disk.remove_edges_by_id(&input, &schema); }
        catch (const tidegraph::Error&) { rejected = true; }
        CHECK(rejected && !input.release && schema.release && releases == 1 && disk.num_edges() == 4);
        fields[2].name = "edge_seq_id";
        input = exported;
        disk.remove_edges_by_id(&input, &schema);
        CHECK(!input.release && schema.release && releases == 2);
        schema.release(&schema);
        CHECK(disk.logical_num_edges() == 1 && disk.num_edges() == 2);
        CHECK(disk.edge_weight(1,0) == 3.0f && disk.pending_delta_edges() == 2);
        TgCancellation* token = nullptr;
        CHECK(tg_cancellation_new(&token) == TG_STATUS_OK);
        CHECK(tg_cancel(token) == TG_STATUS_OK);
        rejected = false;
        try { disk.compact_disk(next, token); }
        catch (const tidegraph::Error&) { rejected = true; }
        tg_cancellation_free(token);
        CHECK(rejected && !fs::exists(next + ".indptr.arrow"));
        disk.compact_disk(next);
        CHECK(disk.pending_delta_edges() == 0 && disk.is_disk_scanned());
        CHECK(tidegraph::import_ipc(prefix, {"lazy", 2}).num_edges() == 4);
        CHECK(tidegraph::import_ipc(next, {"lazy", 2}).num_edges() == 2);
    }
    fs::remove_all(root);
}

void test_arrow_stream() {
    ArrowSchema src{}, dst{};
    src.format = dst.format = "I";
    src.name = "src";
    dst.name = "dst";
    src.release = dst.release = [](ArrowSchema* col) { col->release = nullptr; };
    ArrowSchema* fields[]{&src, &dst};
    ArrowArrayStream reader{};
    reader.private_data = fields;
    reader.get_schema = [](ArrowArrayStream* input, ArrowSchema* schema) {
        schema->format = "+s";
        schema->n_children = 2;
        schema->children = static_cast<ArrowSchema**>(input->private_data);
        schema->release = [](ArrowSchema* root) { root->release = nullptr; };
        return 0;
    };
    reader.get_next = [](ArrowArrayStream*, ArrowArray* page) {
        page->release = nullptr;
        return 0;
    };
    reader.get_last_error = [](ArrowArrayStream*) -> const char* { return nullptr; };
    reader.release = [](ArrowArrayStream* stream) { stream->release = nullptr; };
    tidegraph::ArrowEdgeOpts options;
    options.num_nodes_hint = 3;
    auto graph = tidegraph::import_arrow_stream(&reader, options);
    CHECK(graph.num_nodes() == 3 && graph.num_edges() == 0 && !reader.release);
    bool threw = false;
    try {
        (void)tidegraph::import_arrow_stream(&reader, options);
    } catch (const tidegraph::Error&) {
        threw = true;
    }
    CHECK(threw);
}

void test_missing_file_throws() {
    bool threw = false;
    try {
        (void)tidegraph::import_csv("does/not/exist.csv");
    } catch (const tidegraph::Error&) {
        threw = true;
    }
    CHECK(threw);
}

void test_backend_registry_introspection() {
    tidegraph::set_engine_name("cpu");
    CHECK(tidegraph::current_engine_name() == "cpu");
    const std::string json = tidegraph::list_backends_json();
    CHECK(json.find("\"cpu\"") != std::string::npos);
    CHECK(json.find("\"graphscope\"") != std::string::npos);
    tidegraph::reset_engine();
}

void test_dynamic_temporal_and_f16_knn() {
    auto tied = tidegraph::load_vectors(std::array<float, 4>{1, 1, 1, 1}, 1);
    auto symmetric = tied.build_cosine_knn({.top_k=1, .tile_nodes=2, .neighbors="union", .engine=TG_ENGINE_CPU});
    CHECK(!symmetric.is_directed() && symmetric.logical_num_edges() == 3 && symmetric.num_edges() == 6);
    auto mutual = tied.build_cosine_knn({.top_k=1, .tile_nodes=2, .neighbors="mutual", .engine=TG_ENGINE_CPU});
    CHECK(!mutual.is_directed() && mutual.logical_num_edges() == 1 && mutual.has_edge(1, 0));
    std::vector<uint32_t> s{0, 1, 2};
    std::vector<uint32_t> d{1, 2, 0};
    std::vector<float> w{1.0f, 2.0f, 1.5f};
    std::vector<int64_t> ts{1000, 2000, 3000};
    auto g = tidegraph::import_temporal_edges(s, d, ts, w, true, 4);
    CHECK(g.num_nodes() == 4);
    CHECK(g.pending_delta_edges() == 0);

    std::vector<uint32_t> as{2}, ad{3};
    std::vector<float> aw{0.8f};
    std::vector<int64_t> ats{4000};
    g.add_temporal_edges(as, ad, ats, aw);
    CHECK(g.pending_delta_edges() > 0);
    CHECK(g.has_edge(2, 3));

    std::vector<uint32_t> rs{0}, rd{1};
    g.remove_edges(rs, rd);
    CHECK(!g.has_edge(0, 1));

    // Zero-compaction subgraph & streaming compact_to_ipc before in-place compact():
    std::vector<uint32_t> sub_seeds{2};
    auto sub_before = g.subgraph(sub_seeds, 1);
    CHECK(sub_before.num_nodes() >= 2);
    CHECK(!g.is_empty());
    CHECK(g.average_degree() > 0.0);
    CHECK(g.pending_delta_edges() > 0);
    tidegraph::compact_to_ipc(g, "tg_cpp_compact_smoke");
    const auto report_ipc = tidegraph::preflight_catalog_json("tg_cpp_compact_smoke", "ipc");
    CHECK(report_ipc.find("peak_host_bytes") != std::string::npos);
    auto g_reloaded = tidegraph::import_ipc("tg_cpp_compact_smoke", {.mode="full"});
    CHECK(g_reloaded.num_nodes() == 4);
    CHECK(g_reloaded.has_edge(2, 3));
    CHECK(!g_reloaded.has_edge(0, 1));
    std::remove("tg_cpp_compact_smoke.indptr.arrow");
    std::remove("tg_cpp_compact_smoke.edges.arrow");
    std::remove("tg_cpp_compact_smoke.timestamps.arrow");

    const auto pg_probe = tidegraph::preflight_pg_json("invalid_dsn", "SELECT 1,2");
    CHECK(pg_probe.find("PostgreSQL probe disabled") != std::string::npos);
    CHECK(pg_probe.find("invalid_dsn") == std::string::npos);

    // Empty PostgreSQL query throws InvalidArgument (pre-connection SQL validation)
    // or BackendUnavailable when compiled without postgres:
    bool caught_pg_expected = false;
    try {
        (void)tidegraph::import_pg("host=127.0.0.1", " ; ");
    } catch (const tidegraph::Error& e) {
        caught_pg_expected =
            (e.status() == TG_STATUS_INVALID_ARGUMENT || e.status() == TG_STATUS_BACKEND_UNAVAILABLE);
    }
    CHECK(caught_pg_expected);

    g.compact();
    CHECK(g.pending_delta_edges() == 0);

    auto sliced = g.filter_time_window(1500, 3500);
    CHECK(sliced.num_edges() == 2);

    std::vector<float> vecs{
        1.0f, 0.0f, 0.0f,
        0.95f, 0.05f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.95f, 0.05f,
    };
    auto vs = tidegraph::load_vectors(vecs, 3);
    auto knn = vs.build_cosine_knn_f16({.top_k=1, .threshold_tau=0.5f, .engine=TG_ENGINE_CPU});
    CHECK(knn.has_edge(0, 1));
    auto [xs, ys] = knn.layout_forceatlas2(25);
    CHECK(xs.size() == 4);
    CHECK(ys.size() == 4);
    knn.export_html("tg_cpp_smoke_viz.html", 100, 400);
    std::remove("tg_cpp_smoke_viz.html");

    const std::vector<float> qf{0.6f, 0.2f, 0.3f, 0.7f, 0.5f, 0.5f, 0.2f, 0.8f};
    auto ig = tidegraph::ImplicitGraph::create(4, 2, qf);
    const auto ig_pr = ig.pagerank(0.85f, 40, 1e-6f);
    CHECK(ig_pr.size() == 4);

    // Portable RoaringBitmap node-mask analytics & MetaStore contract:
    auto rg = two_triangles();
    const std::vector<uint32_t> mask_nodes{0, 1, 2};
    const auto mask_bytes = tidegraph::encode_roaring(mask_nodes);
    CHECK(!mask_bytes.empty());
    CHECK(tidegraph::decode_roaring(mask_bytes) == mask_nodes);
    auto r_sub = rg.filter_nodes_roaring(mask_bytes);
    CHECK(r_sub.num_nodes() == 3);
    const std::vector<uint32_t> r_seed{2};
    auto r_khop = rg.subgraph_roaring(r_seed, 2, mask_bytes);
    CHECK(r_khop.num_nodes() == 3);  // bridge 2->3 blocked by mask!
    const auto r_bfs = rg.bfs_roaring(0, mask_bytes);
    CHECK(r_bfs[3] == UINT32_MAX);
    const auto r_pr = rg.pagerank_roaring(mask_bytes);
    CHECK(r_pr[3] == 0.0f && r_pr[0] > 0.0f);
    const auto r_ppr = rg.ppr_roaring(r_seed, mask_bytes);
    CHECK(r_ppr[3] == 0.0f && r_ppr[2] > 0.0f);
    const auto [r_labels, r_mod] = rg.leiden_roaring(mask_bytes);
    (void)r_mod;
    CHECK(r_labels[3] == UINT32_MAX);

    if (tidegraph::has_redb_backend()) {
        auto ms = tidegraph::MetaStore::open("tg_cpp_smoke.redb");
        const std::vector<std::string> keys{"node_a", "node_b"};
        const auto ids = ms.intern_nodes(keys);
        CHECK(ids.size() == 2 && ids[0] == 0 && ids[1] == 1);
        const auto sp_ids = ms.intern_space_nodes("tenant1:space", keys);
        CHECK(sp_ids.size() == 2 && sp_ids[0] == 0 && sp_ids[1] == 1);
        const std::vector<uint32_t> q_ids{1, 99, 0};
        const auto resolved = ms.resolve_space_nodes("tenant1:space", q_ids);
        CHECK(resolved.size() == 3 && resolved[0] == "node_b" && resolved[1].empty() && resolved[2] == "node_a");
    } else {
        bool caught_redb = false;
        try {
            (void)tidegraph::MetaStore::open("tg_cpp_smoke.redb");
        } catch (const tidegraph::Error& e) {
            caught_redb = (e.status() == TG_STATUS_BACKEND_UNAVAILABLE);
        }
        CHECK(caught_redb);
    }
    std::remove("tg_cpp_smoke.redb");

    // Typed provenance edges, ContextSubgraph & CausalSubgraph C++20 wrappers:
    (void)tidegraph::has_object_store_backend();
    const std::vector<uint32_t> t_src{0, 1}, t_dst{1, 2};
    const std::vector<float> t_w{1.5f, 2.0f};
    const std::vector<uint16_t> t_et{1, 2}, t_nt{1, 2, 3};
    const std::vector<int64_t> t_seq{501, 502};
    auto tg_typed = tidegraph::import_typed_edges(t_src, t_dst, t_w, t_et, t_seq, t_nt, true, 3);
    const std::vector<uint32_t> add_ts{2}, add_td{0}, upd_id{2};
    const std::vector<float> add_tw{1.0f};
    const std::vector<uint16_t> add_tet{3}, upd_nt{4};
    const std::vector<int64_t> add_tseq{503};
    tg_typed.add_typed_edges(add_ts, add_td, add_tw, add_tet, add_tseq);
    tg_typed.set_node_types(upd_id, upd_nt);
    auto [ctx_json, ctx_sub] = tg_typed.context_subgraph_json(R"({"anchors":[[0,1.0]],"max_nodes":8})");
    CHECK(ctx_json.find("501") != std::string::npos);
    CHECK(ctx_sub.num_nodes() >= 2);

    const std::vector<int64_t> c_ts{1000, 2000};
    auto tg_causal = tidegraph::import_temporal_edges(t_src, t_dst, c_ts, t_w, true, 3);
    auto [causal_json, causal_sub] = tg_causal.causal_subgraph_json(R"({"seeds":[[0,null]],"order":"strictly_increasing"})");
    CHECK(causal_json.find("\"node_id\":2") != std::string::npos);
    CHECK(causal_sub.num_nodes() == 3);
    const auto replay = causal_sub.causal_subgraph_json(R"({"seeds":[[0,null]],"engine":"cpu"})");
    CHECK(replay.second.num_nodes() == 3);
    CHECK(replay.first.find("\"timestamp_ms\":2000") != std::string::npos);
    try {
        (void)tg_typed.context_subgraph_json(R"({"anchors":[[0,1.0]],"engine":"gpu"})");
        CHECK(false);
    } catch (const tidegraph::Error& e) {
        CHECK(e.status() == TG_STATUS_BACKEND_UNAVAILABLE || e.status() == TG_STATUS_BACKEND_UNSUPPORTED);
    }

    // 9 new native CSR operators in C++20:
    const std::vector<uint32_t> a_src{0, 1, 2, 0, 1}, a_dst{1, 2, 3, 2, 3};
    const std::vector<float> a_w{1.0f, 2.0f, 1.5f, 2.5f, 3.0f};
    auto ag = tidegraph::import_edges(a_src, a_dst, a_w, false, 4);
    const auto bf = ag.bellman_ford(0, TG_ENGINE_CPU);
    CHECK(!bf.has_negative_cycle && bf.distances.size() == 4);
    const auto ksp = ag.k_shortest_paths(0, 3, 3, TG_ENGINE_CPU);
    CHECK(ksp.size() >= 2 && ksp[0].nodes.front() == 0 && ksp[0].nodes.back() == 3);
    const auto cyc = ag.find_cycle(std::nullopt, TG_ENGINE_CPU);
    CHECK(cyc.has_value() && cyc->size() >= 3);
    const auto mf = ag.max_flow(0, 3, TG_ENGINE_CPU);
    CHECK(mf.max_flow > 3.4 && mf.max_flow < 3.6 && mf.source_partition.size() == 4);
    const auto kt = ag.k_truss(TG_ENGINE_CPU);
    CHECK(kt.max_truss == 3 && kt.edges.size() == 5);
    const auto col = ag.greedy_coloring(TG_ENGINE_CPU);
    CHECK(col.num_colors == 3 && col.colors.size() == 4);
    const std::vector<uint32_t> lp_u{0}, lp_v{3};
    const auto lp = ag.link_prediction(lp_u, lp_v, TG_LINK_PRED_COMMON_NEIGHBORS, TG_ENGINE_CPU);
    CHECK(lp.size() == 1 && lp[0] == 2.0f);
    const auto mwm = ag.max_weight_matching(true, TG_ENGINE_CPU);
    CHECK(mwm.pairs.size() == 2 && mwm.total_weight > 5.4);
    const std::vector<uint32_t> terms{0, 2, 3};
    const auto st = ag.steiner_tree(terms, TG_ENGINE_CPU);
    CHECK(st.size() == 2);
}

}  // namespace

void test_csv_modes() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path() / ("tg_cpp_csv_" + std::to_string(stamp));
    CHECK(fs::create_directory(root));
    const auto path = root / "edges.csv";
    std::ofstream(path) << "source,target,w,t\na,b,0.25,7\na,a,1,-8\n";
    tidegraph::CsvEdgeOpts opts;
    opts.cache_dir = (root / "cache").string();
    opts.timestamp_col = "t";
    const auto report = tidegraph::preflight_csv_json(path.string(), opts, "mst","kruskal");
    CHECK(report.find("kruskal") != std::string::npos);
    CHECK(report.find("peak_host_bytes") != std::string::npos);
    CHECK(!fs::exists(opts.cache_dir));
    for (const auto* mode : {"auto","full","lazy"}) {
        opts.mode = mode;
        auto graph = tidegraph::import_csv(path.string(), opts);
        CHECK(graph.num_edges() == 3);
        CHECK(graph.is_disk_scanned() == (opts.mode == "lazy"));
    }
    const auto labels = root / "labels.csv";
    std::ofstream(labels) << "id,tags\na,x|y|x\nb,\nc,y\n";
    tidegraph::FeatureLoadOpts features;
    features.cache_dir = opts.cache_dir;
    features.tile_nodes = 2;
    for (const auto* mode : {"auto", "full", "lazy"}) {
        features.mode = mode;
        auto table = tidegraph::load_features_csv(labels.string(), features);
        const auto [nodes, terms] = table.dimensions();
        CHECK(nodes == 3 && terms == 2);
        CHECK(table.is_disk_scanned() == (features.mode == "lazy"));
    }
    int calls = 0;
    auto next = tidegraph::build_from_rule(R"({"num_nodes":3,"i64_cols":[["tick",[1,2,4]]]})",
        [&](auto u, auto v) {
            ++calls;
            auto gap = v.attr("tick") - u.attr("tick");
            return tidegraph::EdgeRule{tidegraph::RuleExpr(0.5f) / gap, gap > tidegraph::RuleExpr(0.f), 1};
        }, TG_ENGINE_CPU);
    CHECK(calls == 1 && next.num_edges() == 2);
    CHECK(next.edge_weight(0, 1) == 0.5f && next.edge_weight(1, 2) == 0.25f);
    const auto propagate = tidegraph::propagation_rule_json(
        [&](auto u, auto, auto e) { ++calls; return u.state() * e.weight(); },
        [&](auto v, auto agg) { ++calls; return v.state().max(agg); },
        {1, 0, 0}, "max", 2);
    const auto state = next.propagate_json(propagate, TG_ENGINE_CPU);
    CHECK(calls == 3 && state.states == std::vector<float>({1.f, 0.5f, 0.125f}));
    for (const auto* name : {"rule-a", "rule-b"}) {
        auto rule = tidegraph::build_from_kernel_json(
            R"({"num_nodes":3})",
            R"({"ir_version":1,"weight_expr":{"op":"const","val":1},"top_k":1,"tile_nodes":2})",
            TG_ENGINE_CPU, (root / name).string(), (root / "rule-work").string());
        CHECK(rule.is_disk_scanned());
        CHECK(rule.num_nodes() == 3 && rule.num_edges() == 3);
        CHECK(rule.has_edge(0, 1) && rule.has_edge(1, 0) && rule.has_edge(2, 0));
    }
    fs::remove_all(root);
}

void test_bfs_batches() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path() / ("tg_cpp_bfs_" + std::to_string(stamp));
    CHECK(fs::create_directory(root));
    const auto scratch = root / "scratch";
    CHECK(fs::create_directory(scratch));
    {
        const std::array<uint32_t, 2> src{0, 2048};
        const std::array<uint32_t, 2> dst{2048, 8192};
        const auto mem = tidegraph::import_edges(src, dst, {}, true, 8193);
        const auto prefix = (root / "graph").string();
        mem.export_ipc(prefix);
        const auto disk = tidegraph::import_ipc(prefix, {"lazy", 128});
        tidegraph::BatchOptions options;
        options.engine = TG_ENGINE_CPU;
        options.scratch_dir = scratch.string();
        options.host_limit_bytes = 23000;
        CHECK(disk.explain_wcc_batches_json(options).find("\"kernel\":\"wcc_ooc_paged\"") != std::string::npos);
        size_t seen = 0;
        const auto labels = disk.wcc_batches([&](size_t first, std::span<const uint32_t> values) {
            CHECK(first == seen);
            for (const auto value : values) {
                CHECK(value == (seen == 2048 || seen == 8192 ? 0 : seen - (seen > 2048)));
                ++seen;
            }
        }, options);
        CHECK(seen == 8193 && labels.find("\"components\":8191") != std::string::npos);
        CHECK(fs::is_empty(scratch));
        options.host_limit_bytes = 20000;
        options.chunk_cache_limit_bytes = 0;
        CHECK(disk.explain_bfs_batches_json(0, options).find("\"storage\":\"paged\"") != std::string::npos);
        size_t count = 0;
        const auto report = disk.bfs_batches(0, [&](size_t first, std::span<const uint32_t> hops) {
            CHECK(first == count);
            CHECK(!hops.empty() && hops.size() <= 1024);
            for (auto distance : hops) {
                const auto expected = count == 0 ? 0U : count == 2048 ? 1U : count == 8192 ? 2U : UINT32_MAX;
                CHECK(distance == expected);
                ++count;
            }
        }, options);
        CHECK(count == 8193 && report.find("\"output_batches\":9") != std::string::npos);
        CHECK(fs::is_empty(scratch));
        struct Stop {};
        try {
            (void)disk.bfs_batches(0, [](size_t, auto) { throw Stop{}; }, options);
            CHECK(false);
        } catch (const Stop&) {
            CHECK(fs::is_empty(scratch));
        }
        std::stop_source stop;
        options.cancellation = stop.get_token();
        size_t visits = 0;
        for (int attempt = 0; attempt < 2; ++attempt) {
            try {
                (void)disk.bfs_batches(0, [&](size_t, auto) {
                    ++visits;
                    stop.request_stop();
                }, options);
                CHECK(false);
            } catch (const tidegraph::Error& error) {
                CHECK(error.status() == TG_STATUS_CANCELLED);
            }
            CHECK(visits == 1 && fs::is_empty(scratch));
        }
        options.cancellation = {};
        options.host_limit_bytes = 50000;
        const tidegraph::PageRankParams params{0.85F, 4, 0.0F};
        const auto rank_plan = disk.explain_pagerank_batches_json(params, options);
        CHECK(rank_plan.find("\"storage\":\"paged\"") != std::string::npos);
        const auto expected = disk.pagerank(0.85F, 4, 0.0F, TG_ENGINE_CPU);
        size_t delivered = 0;
        const auto rank_report = disk.pagerank_batches([&](size_t first, std::span<const float> scores) {
            CHECK(first == delivered && !scores.empty() && scores.size() <= 1024);
            for (auto score : scores) {
                CHECK(score == expected[delivered]);
                ++delivered;
            }
        }, params, options);
        CHECK(delivered == 8193 && fs::is_empty(scratch));
        CHECK(rank_report.find("\"output_batches\":9") != std::string::npos);
        try {
            (void)disk.pagerank_batches([](size_t, auto) { throw Stop{}; }, params, options);
            CHECK(false);
        } catch (const Stop&) {
            CHECK(fs::is_empty(scratch));
        }
        options.host_limit_bytes = 20000;
        options.scratch_limit_bytes = 0;
        try {
            (void)disk.bfs_batches(0, [](size_t, auto) { CHECK(false); }, options);
            CHECK(false);
        } catch (const tidegraph::Error& error) {
            CHECK(error.status() == TG_STATUS_BUDGET_EXCEEDED);
        }
        CHECK(fs::is_empty(scratch));
    }
    fs::remove_all(root);
}

int main() {
    test_disk_removal();
    test_arrow_stream();
    test_sbm();
    test_bfs_batches();
    test_csv_modes();
    CHECK(!tidegraph::version().empty());
    test_structure();
    test_versioned_rule_pipeline();
    test_algorithms();
    test_topology_and_structural_operators();
    test_move_only_handle();
    test_explicit_gpu_fails_on_cpu_build();
    test_missing_file_throws();
    test_backend_registry_introspection();
    test_dynamic_temporal_and_f16_knn();
    std::puts("tidegraph C++ smoke test passed");
    return 0;
}
