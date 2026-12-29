/* A three-row multigraph, also usable as three independent Arrow pages.
 * All storage is fixture-owned. Counters detect leaks and repeated releases. */
#ifndef TG_TEST_REMOTE_INPUT_H
#define TG_TEST_REMOTE_INPUT_H

#include <tidegraph.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(expr) do { if (!(expr)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); return 1; \
} } while (0)

struct RemotePage {
    struct ArrowArray array, columns[3];
    struct ArrowArray* children[3];
    const void* buffers[3][2];
    const void* validity;
};

struct RemoteInput {
    uint32_t src[3], dst[3];
    int64_t ids[3];
    struct RemotePage pages[3];
    struct ArrowSchema schema, fields[3];
    struct ArrowSchema* field_ptrs[3];
    int arrays_released, streams_released, schemas_released;
    int first_row, remaining, failure;
    const TgSpaceClient* reenter;
    TgStatus nested;
};

static void remote_schema_release(struct ArrowSchema* schema) {
    if (schema->private_data) ++((struct RemoteInput*)schema->private_data)->schemas_released;
    schema->release = NULL;
}

static void remote_array_release(struct ArrowArray* array) {
    if (array->private_data) ++((struct RemoteInput*)array->private_data)->arrays_released;
    array->release = NULL;
}

static void remote_init(struct RemoteInput* f) {
    memset(f, 0, sizeof(*f));
    f->dst[0] = f->dst[1] = 1;
    f->ids[0] = 41;
    f->ids[1] = 42;
    f->ids[2] = 41; /* same ID as the first edge, but on the self loop */
    const char* names[] = {"src", "dst", "edge_seq_id"};
    f->schema.format = "+s";
    f->schema.n_children = 3;
    f->schema.children = f->field_ptrs;
    f->schema.release = remote_schema_release;
    f->schema.private_data = f;
    for (int j = 0; j < 3; ++j) {
        f->field_ptrs[j] = &f->fields[j];
        f->fields[j].name = names[j];
        f->fields[j].format = j == 2 ? "l" : "I";
        f->fields[j].release = remote_schema_release;
    }
}

static struct ArrowArray remote_batch(struct RemoteInput* f, int first, int count) {
    struct RemotePage* p = &f->pages[first];
    p->buffers[0][1] = f->src + first;
    p->buffers[1][1] = f->dst + first;
    p->buffers[2][1] = f->ids + first;
    for (int j = 0; j < 3; ++j) {
        p->children[j] = &p->columns[j];
        p->columns[j].length = count;
        p->columns[j].n_buffers = 2;
        p->columns[j].buffers = p->buffers[j];
        p->columns[j].release = remote_array_release;
    }
    p->array.length = count;
    p->array.n_buffers = 1;
    p->array.buffers = &p->validity;
    p->array.n_children = 3;
    p->array.children = p->children;
    p->array.release = remote_array_release;
    p->array.private_data = f;
    return p->array;
}

static int remote_schema(struct ArrowArrayStream* input, struct ArrowSchema* out) {
    *out = ((struct RemoteInput*)input->private_data)->schema;
    return 0;
}

static int remote_next(struct ArrowArrayStream* stream, struct ArrowArray* out) {
    struct RemoteInput* f = (struct RemoteInput*)stream->private_data;
    if (f->reenter) {
        TgEditInfo info;
        TgEditSnapshot* nested = NULL;
        f->nested = tg_space_edit_snapshot(f->reenter, "demo", &nested, &info);
        tg_edit_snapshot_free(nested);
        f->reenter = NULL;
    }
    if (f->remaining) {
        --f->remaining;
        *out = remote_batch(f, f->first_row++, 1);
        return 0;
    }
    out->release = NULL;
    return f->failure;
}

static const char* remote_message(struct ArrowArrayStream* stream) {
    (void)stream;
    return "producer failed at EOF";
}

static void remote_release(struct ArrowArrayStream* stream) {
    ++((struct RemoteInput*)stream->private_data)->streams_released;
    stream->release = NULL;
}

static struct ArrowArrayStream remote_stream(struct RemoteInput* f, int first, int count) {
    f->first_row = first;
    f->remaining = count;
    struct ArrowArrayStream stream = {remote_schema, remote_next, remote_message, remote_release, f};
    return stream;
}
#endif
