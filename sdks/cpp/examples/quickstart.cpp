// Loads an edge list and prints the five nodes with the highest PageRank and the community count.
//
//   tidegraph_quickstart edges.csv [src_col dst_col]
//
// Without column names the first two columns are used as source and target.

#include <tidegraph/tidegraph.hpp>

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <set>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 4) {
        std::fprintf(stderr, "usage: %s edges.csv [src_col dst_col]\n", argv[0]);
        return 2;
    }

    try {
        tidegraph::CsvEdgeOpts opts{};
        if (argc == 4) {
            opts.src_col = argv[2];
            opts.dst_col = argv[3];
        }
        const auto g = tidegraph::import_csv(argv[1], opts);
        std::printf("%zu nodes, %zu edges\n", g.num_nodes(), g.num_edges());

        const auto pr = g.pagerank();
        std::vector<size_t> order(pr.size());
        std::iota(order.begin(), order.end(), size_t{0});
        const size_t top = std::min<size_t>(5, order.size());
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top), order.end(),
                          [&](size_t a, size_t b) { return pr[a] > pr[b]; });
        for (size_t i = 0; i < top; ++i) {
            std::printf("  node %zu  pagerank %.5f\n", order[i], pr[order[i]]);
        }

        const auto [labels, q] = g.leiden();
        const std::set<uint32_t> communities(labels.begin(), labels.end());
        std::printf("%zu communities, modularity %.3f\n", communities.size(), q);
    } catch (const tidegraph::Error& e) {
        std::fprintf(stderr, "error (%d): %s\n", static_cast<int>(e.status()), e.what());
        return 1;
    }
    return 0;
}
