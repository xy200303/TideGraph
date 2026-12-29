#ifndef TG_GO_ARROW_BATCH_H
#define TG_GO_ARROW_BATCH_H
#include "tidegraph.h"
static inline void tg_release_batch(struct ArrowArray* array, struct ArrowSchema* schema) {
    if (array->release) array->release(array);
    if (schema->release) schema->release(schema);
}

static inline int tg_go_valid_column(char format, const struct ArrowArray* array, const struct ArrowSchema* schema) {
    return schema->release && schema->format && schema->format[0] == format && !schema->format[1] &&
        !schema->n_children && !schema->dictionary && !array->n_children && !array->dictionary &&
        array->length >= 0 && !array->offset && !array->null_count && array->n_buffers == 2 &&
        array->buffers && (!array->length || array->buffers[1]);
}

static inline const void* tg_go_batch_values(char format, const struct ArrowArray* array, const struct ArrowSchema* schema) {
    if (!array->length || !tg_go_valid_column(format, array, schema)) return NULL;
    return array->buffers[1];
}
#endif
