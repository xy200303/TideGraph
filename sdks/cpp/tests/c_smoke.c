/* Compiles tidegraph.h as C99 and calls a few functions through the C ABI. */

#include <tidegraph.h>

#include <stdio.h>
#include <string.h>

static int fail(const char* what) {
    fprintf(stderr, "%s failed: %s\n", what, tg_last_error_message());
    return 1;
}

int main(void) {
    const uint32_t src[] = {0, 1, 0};
    const uint32_t dst[] = {1, 2, 2};
    TgGraph* g = NULL;
    size_t num_nodes = 0;
    size_t num_edges = 0;
    bool directed = true;
    double density = 0.0;
    TgF32Buffer scores = {0};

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
    if (num_nodes != 3 || directed) {
        fprintf(stderr, "unexpected stats: nodes=%zu directed=%d\n", num_nodes, (int)directed);
        tg_graph_free(g);
        return 1;
    }
    if (tg_graph_pagerank(g, 0.85f, 50, 1e-6f, TG_ENGINE_CPU, &scores) != TG_STATUS_OK) {
        tg_graph_free(g);
        return fail("tg_graph_pagerank");
    }
    if (scores.len != 3) {
        fprintf(stderr, "pagerank returned %zu scores, want 3\n", scores.len);
        tg_f32_buffer_free(scores);
        tg_graph_free(g);
        return 1;
    }

    tg_f32_buffer_free(scores);
    tg_graph_free(g);
    puts("tidegraph C smoke test passed");
    return 0;
}
