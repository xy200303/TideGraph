#ifndef TG_GO_ARROW_BATCH_H
#define TG_GO_ARROW_BATCH_H
#include "tidegraph.h"
static inline void tg_release_batch(struct ArrowArray* array, struct ArrowSchema* schema) {
    if (array->release) array->release(array);
    if (schema->release) schema->release(schema);
}
#endif
