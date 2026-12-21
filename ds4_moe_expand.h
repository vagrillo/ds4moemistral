/* ds4_moe_expand.h — the --moe-expand options shared by ds4, ds4-server
 * and ds4-agent. Every option also turns the expansion on; the engine
 * validates the result against the model (see ds4_engine_open). */
#ifndef DS4_MOE_EXPAND_H
#define DS4_MOE_EXPAND_H

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4.h"

/* A zeroed ds4_moe_expand is off. The first option fills these in. */
#define DS4_MOE_EXPAND_DEFAULTS { 0.80f, 0.99f, 0.50f, 20u, 0u, true }

/* One number in [lo, 1] that ends the argument, or ends before `tail`. */
static float ds4_moe_expand_float(const char *s, const char *tail, float lo,
                                  const char *arg, const char *prog) {
    char *end = NULL;
    errno = 0;
    const float v = strtof(s, &end);
    if (errno || end == s || strcmp(end, tail) != 0 || !isfinite(v) || v < lo || v > 1.0f) {
        fprintf(stderr, "%s: %s must be between %g and 1\n", prog, arg, lo);
        exit(2);
    }
    return v;
}

static uint32_t ds4_moe_expand_count(const char *s, int lo, const char *arg, const char *prog) {
    char *end = NULL;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno || end == s || *end != '\0' || v < lo || v > INT32_MAX) {
        fprintf(stderr, "%s: %s must be an integer of at least %d\n", prog, arg, lo);
        exit(2);
    }
    return (uint32_t)v;
}

/* Consumes argv[*i] when it is one of the --moe-expand options. */
static bool ds4_moe_expand_option(int argc, char **argv, int *i, ds4_moe_expand *x, const char *prog) {
    const char *arg = argv[*i];
    const bool bare = strcmp(arg, "--moe-expand") == 0;
    if (!bare && strncmp(arg, "--moe-expand-", 13) != 0) return false;
    const char *val = NULL;
    if (!bare) {
        if (*i + 1 >= argc) {
            fprintf(stderr, "%s: missing value for %s\n", prog, arg);
            exit(2);
        }
        val = argv[++(*i)];
    }
    if (!x->enabled) {
        const ds4_moe_expand defaults = DS4_MOE_EXPAND_DEFAULTS;
        *x = defaults;
    }
    if (bare) return true;
    if (strcmp(arg, "--moe-expand-threshold") == 0) {
        x->threshold = ds4_moe_expand_float(val, "", 0.0f, arg, prog);
    } else if (strcmp(arg, "--moe-expand-budget") == 0) {
        x->budget = ds4_moe_expand_count(val, 1, arg, prog);
    } else if (strcmp(arg, "--moe-expand-layers") == 0) {
        x->layers = ds4_moe_expand_count(val, 0, arg, prog);
    } else if (strcmp(arg, "--moe-expand-decay") == 0) {
        const char *comma = strchr(val, ',');
        if (!comma) {
            fprintf(stderr, "%s: %s must be START,END, for example 0.99,0.5\n", prog, arg);
            exit(2);
        }
        x->decay_start = ds4_moe_expand_float(val, ",", 0.0f, arg, prog);
        x->decay_end = ds4_moe_expand_float(comma + 1, "", 0.0f, arg, prog);
    } else {
        fprintf(stderr, "%s: unknown option %s\n", prog, arg);
        exit(2);
    }
    return true;
}

#endif
