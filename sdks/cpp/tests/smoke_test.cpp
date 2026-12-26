// Smoke test for the C++ wrapper: import, algorithms, CSR views, errors and handle moves.

#include <tidegraph/tidegraph.hpp>

#include <array>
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
    auto g_reloaded = tidegraph::import_ipc_mmap("tg_cpp_compact_smoke");
    CHECK(g_reloaded.num_nodes() == 4);
    CHECK(g_reloaded.has_edge(2, 3));
    CHECK(!g_reloaded.has_edge(0, 1));
    std::remove("tg_cpp_compact_smoke.indptr.arrow");
    std::remove("tg_cpp_compact_smoke.edges.arrow");
    std::remove("tg_cpp_compact_smoke.timestamps.arrow");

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
    auto knn = vs.build_cosine_knn_f16(1, 0.5f, "", TG_ENGINE_CPU);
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

int main() {
    CHECK(!tidegraph::version().empty());
    test_structure();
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
