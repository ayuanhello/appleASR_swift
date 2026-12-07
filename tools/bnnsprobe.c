// Compile and run the asset's MIL program with Apple's BNNS Graph engine --
// the same `kaldi::quasar::BNNSGraphNetworkPlan` path the simulator's
// localspeechrecognition service uses for the acoustic model.
//
//   bnnsprobe MODEL.mil PREFIX [FEATURES.f32 [START]]
//
// Without FEATURES the probe compiles the graph, prints its arguments and
// runs once with zero inputs (useful to validate the compilation).  With
// FEATURES it feeds a 29-frame chunk like AppleASR/MILEvaluatorProbe.

#include <Accelerate/Accelerate.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *read_f32(const char *path, size_t *count) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *data = malloc(size);
    if (fread(data, 1, size, f) != (size_t)size) { fclose(f); free(data); return NULL; }
    fclose(f);
    *count = size / 4;
    return data;
}

static void write_f32(const char *prefix, const char *name,
                      const float *data, size_t count) {
    char path[1024];
    snprintf(path, sizeof(path), "%s-%s.f32", prefix, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(data, 4, count, f);
    fclose(f);
}

int main(int argc, char **argv) {
    if (getenv("BNNS_SHOWLIB")) {
        Dl_info info;
        if (dladdr((void *)BNNSGraphContextExecute, &info) && info.dli_fname)
            fprintf(stderr, "BNNSGraphContextExecute in %s\n", info.dli_fname);
        Dl_info ginfo;
        if (dladdr((void *)BNNSGraphCompileFromFile, &ginfo) && ginfo.dli_fname)
            fprintf(stderr, "BNNSGraphCompileFromFile in %s\n", ginfo.dli_fname);
    }
    if (getenv("BNNS_QOS")) {
        int q = atoi(getenv("BNNS_QOS"));
        qos_class_t classes[] = {QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INITIATED,
                                 QOS_CLASS_DEFAULT, QOS_CLASS_UTILITY, QOS_CLASS_BACKGROUND};
        if (q >= 0 && q < 5) pthread_set_qos_class_self_np(classes[q], 0);
    }
    if (argc < 3) {
        fprintf(stderr, "usage: bnnsprobe MODEL.mil PREFIX [FEATURES.f32 [START]]\n");
        return 2;
    }
    const char *mil = argv[1];
    const char *prefix = argv[2];
    bnns_graph_compile_options_t options = BNNSGraphCompileOptionsMakeDefault();
    if (getenv("BNNS_PERF")) {
        BNNSGraphCompileOptionsSetOptimizationPreference(options,
            BNNSGraphOptimizationPreferencePerformance);
    }
    if (getenv("BNNS_SINGLETHREAD")) {
        BNNSGraphCompileOptionsSetTargetSingleThread(options, true);
    }
    const char *fn = getenv("BNNS_FUNC");
    bnns_graph_t graph = BNNSGraphCompileFromFile(mil, fn, options);
    if (!graph.data) {
        fprintf(stderr, "compile failed: %s\n", mil);
        return 1;
    }
    size_t count = BNNSGraphGetArgumentCount(graph, NULL);
    fprintf(stderr, "arguments=%zu\n", count);
    char const **names = calloc(count, sizeof(char *));
    BNNSGraphGetArgumentNames(graph, NULL, count, names);
    size_t intent_count = count;
    BNNSGraphArgumentIntent *intents = calloc(intent_count, sizeof(*intents));
    BNNSGraphGetArgumentIntents(graph, NULL, intent_count, intents);
    for (size_t i = 0; i < count; i++) {
        fprintf(stderr, "  arg %zu %s intent=%u\n", i,
                names[i] ? names[i] : "?", intents ? intents[i] : 0);
    }

    // Shapes are static in this program; query output shapes by refreshing
    // after a dry run is not needed because the MIL text declares them.
    bnns_graph_context_t ctx = BNNSGraphContextMake(graph);
    if (!ctx.data) { fprintf(stderr, "context failed\n"); return 1; }
    if (getenv("BNNS_BATCH1")) BNNSGraphContextSetBatchSize(ctx, NULL, 1);

    int nargs = (int)count;
    int use_tensors = getenv("BNNS_TENSOR") != NULL;
    BNNSGraphContextSetArgumentType(ctx, use_tensors
        ? BNNSGraphArgumentTypeTensor : BNNSGraphArgumentTypePointer);
    bnns_graph_argument_t *args = calloc(nargs, sizeof(*args));
    size_t workspace_size = BNNSGraphContextGetWorkspaceSize(ctx, NULL);
    char *workspace = workspace_size ? malloc(workspace_size) : NULL;

    float *features = NULL;
    size_t feature_count = 0;
    int start = 0;
    int run_all = 0;
    if (argc >= 4) {
        features = read_f32(argv[3], &feature_count);
        if (argc >= 5) {
            if (strcmp(argv[4], "all") == 0) run_all = 1;
            else start = atoi(argv[4]);
        }
    }
    size_t columns = 80;
    // Append the 20 silence frames like the recognizer does.
    float *silence = NULL;
    size_t silence_count = 0;
    if (run_all && argc >= 6) silence = read_f32(argv[5], &silence_count);
    size_t padded_frames = feature_count / columns;
    float *padded = NULL;
    if (run_all) {
        size_t extra = (silence && silence_count >= columns) ? 20 : 0;
        padded_frames += extra;
        padded = calloc(padded_frames * columns, sizeof(float));
        memcpy(padded, features, feature_count * sizeof(float));
        for (size_t f = 0; f < extra; f++) {
            memcpy(padded + (feature_count / columns + f) * columns,
                   silence, columns * sizeof(float));
        }
    }

    // Allocate one buffer per argument (persistent across chunks so the
    // streaming caches can be fed back).
    if (getenv("BNNS_PAD")) {
        size_t pad = (size_t)atoi(getenv("BNNS_PAD"));
        volatile char *dummy = malloc(pad ? pad : 1);
        if (dummy) dummy[0] = 0;
    }
    void **arg_ptr = calloc(nargs, sizeof(void *));
    size_t *arg_size = calloc(nargs, sizeof(size_t));
    for (int i = 0; i < nargs; i++) {
        const char *name = names[i];
        size_t size = 0;
        if (name && strcmp(name, "feat") == 0) {
            size = 29 * columns;
        } else if (name && strstr(name, "att_key_cache_in")) {
            size = strstr(name, "ph_") ? 2 * 128 * 8 * 64 : 2 * 128 * 8 * 64;
        } else if (name && strstr(name, "att_value_cache_in")) {
            size = strstr(name, "ph_") ? 2 * 64 * 8 * 128 : 12 * 64 * 8 * 128;
        } else if (name && strstr(name, "cnn_cache_in")) {
            size = strstr(name, "ph_") ? 2 * 512 * 1 * 7 : 12 * 512 * 1 * 7;
        } else if (name && strstr(name, "masks_in")) {
            size = 128;
        } else if (name && strstr(name, "offset_in")) {
            size = 128;
        } else if (name && strcmp(name, "wp_ctx_emb") == 0) {
            size = 1000 * 64;
        } else if (name && strcmp(name, "wp_ctx_emb_mask") == 0) {
            size = 1000;
        } else if (name && strstr(name, "att_key_cache_out")) {
            size = strstr(name, "ph_") ? 2 * 128 * 8 * 64 : 2 * 128 * 8 * 64;
        } else if (name && strstr(name, "att_value_cache_out")) {
            size = strstr(name, "ph_") ? 2 * 64 * 8 * 128 : 12 * 64 * 8 * 128;
        } else if (name && strstr(name, "cnn_cache_out")) {
            size = strstr(name, "ph_") ? 2 * 512 * 1 * 7 : 12 * 512 * 1 * 7;
        } else if (name && strstr(name, "masks_out")) {
            size = 128;
        } else if (name && strstr(name, "offset_out")) {
            size = 128;
        } else if (name && strcmp(name, "wordpiece_act") == 0) {
            size = 4 * 8143;
        } else if (name && strcmp(name, "phone_act") == 0) {
            size = 8 * 158;
        } else if (name && strcmp(name, "encoder_out") == 0) {
            size = 4 * 512;
        } else {
            fprintf(stderr, "unknown argument %s\n", name);
            return 1;
        }
        arg_size[i] = size;
        arg_ptr[i] = calloc(size ? size : 1, sizeof(float));
        args[i].data_ptr = arg_ptr[i];
        args[i].data_ptr_size = (size ? size : 1) * sizeof(float);
    }
    BNNSTensor *tensors = NULL;
    if (use_tensors) {
        static const struct { const char *name; int rank; ssize_t shape[4]; }
        shapes[] = {
            {"feat",3,{1,29,80}},
            {"ph_att_key_cache_in",4,{2,128,8,64}},
            {"ph_att_value_cache_in",4,{2,64,8,128}},
            {"ph_cnn_cache_in",4,{2,512,1,7}},
            {"ph_masks_in",3,{1,1,128}},
            {"ph_offset_in",1,{128}},
            {"wp_att_key_cache_in",4,{2,128,8,64}},
            {"wp_att_value_cache_in",4,{12,64,8,128}},
            {"wp_cnn_cache_in",4,{12,512,1,7}},
            {"wp_ctx_emb",3,{1,1000,64}},
            {"wp_ctx_emb_mask",3,{1,1,1000}},
            {"wp_masks_in",3,{1,1,128}},
            {"wp_offset_in",1,{128}},
            {"wp_att_key_cache_out",4,{2,128,8,64}},
            {"wp_att_value_cache_out",4,{12,64,8,128}},
            {"wp_cnn_cache_out",4,{12,512,1,7}},
            {"wp_masks_out",3,{1,1,128}},
            {"wp_offset_out",1,{128}},
            {"ph_att_key_cache_out",4,{2,128,8,64}},
            {"ph_att_value_cache_out",4,{2,64,8,128}},
            {"ph_cnn_cache_out",4,{2,512,1,7}},
            {"ph_masks_out",3,{1,1,128}},
            {"ph_offset_out",1,{128}},
            {"wordpiece_act",3,{1,4,8143}},
            {"encoder_out",3,{1,4,512}},
            {"phone_act",3,{1,8,158}},
        };
        tensors = calloc(nargs, sizeof(BNNSTensor));
        for (int i = 0; i < nargs; i++) {
            BNNSTensor *t = &tensors[i];
            t->data_type = BNNSDataTypeFloat32;
            t->data = arg_ptr[i];
            t->data_size_in_bytes = arg_size[i] * sizeof(float);
            for (size_t k = 0; k < sizeof(shapes)/sizeof(shapes[0]); k++) {
                if (names[i] && strcmp(names[i], shapes[k].name) == 0) {
                    t->rank = (uint8_t)shapes[k].rank;
                    ssize_t stride = 1;
                    for (int d = shapes[k].rank - 1; d >= 0; d--) {
                        t->shape[d] = shapes[k].shape[d];
                        t->stride[d] = stride;
                        stride *= shapes[k].shape[d];
                    }
                    break;
                }
            }
            args[i].tensor = t;
        }
    }
    if (getenv("BNNS_EXACT")) {
        for (int i = 0; i < nargs; i++) {
            if (names[i] && strcmp(names[i], "wp_ctx_emb_mask") == 0) {
                ((float *)arg_ptr[i])[0] = 1;
            }
        }
    }

    int chunks = 1;
    size_t chunk_starts[4096];
    size_t chunk_count = 0;
    if (run_all) {
        for (size_t pos = 0; pos + 29 <= padded_frames; pos += 24) {
            chunk_starts[chunk_count++] = pos;
        }
        chunks = (int)chunk_count;
        if (getenv("BNNS_CHUNKS")) {
            int limit = atoi(getenv("BNNS_CHUNKS"));
            if (limit > 0 && limit < chunks) chunks = limit;
        }
    } else {
        chunk_starts[0] = (size_t)start;
        chunk_count = 1;
    }
    size_t rows_total = 0;
    float *logits = calloc((size_t)chunks * 4 * 8143, sizeof(float));
    float *wordpiece_out = NULL;
    int wordpiece_index = -1;
    for (int i = 0; i < nargs; i++) {
        if (names[i] && strcmp(names[i], "wordpiece_act") == 0) {
            wordpiece_index = i;
            wordpiece_out = arg_ptr[i];
        }
    }
    if (getenv("BNNS_ZERO_WS") && workspace && workspace_size)
        memset(workspace, 0, workspace_size);
    for (int chunk = 0; chunk < chunks; chunk++) {
        size_t cstart = chunk_starts[chunk];
        for (int i = 0; i < nargs; i++) {
            const char *name = names[i];
            if (!name) continue;
            if (strcmp(name, "feat") == 0) {
                float *dst = arg_ptr[i];
                for (size_t frame = 0; frame < 29; frame++) {
                    size_t source = (cstart + frame) * columns;
                    if (run_all && source + columns <= padded_frames * columns) {
                        memcpy(dst + frame * columns, padded + source,
                               columns * sizeof(float));
                    } else if (features && source + columns <= feature_count) {
                        memcpy(dst + frame * columns, features + source,
                               columns * sizeof(float));
                    }
                }
            } else if (strcmp(name, "ph_offset_in") == 0) {
                float *dst = arg_ptr[i];
                for (size_t k = 0; k < 128; k++) dst[k] = (float)(8 * chunk + k);
            } else if (strcmp(name, "wp_offset_in") == 0) {
                float *dst = arg_ptr[i];
                for (size_t k = 0; k < 128; k++) dst[k] = (float)(4 * chunk + k);
            } else if (strcmp(name, "ph_masks_in") == 0) {
                float *dst = arg_ptr[i];
                memset(dst, 0, 128 * sizeof(float));
                size_t valid = 8 * (size_t)(chunk + 1);
                if (valid > 128) valid = 128;
                for (size_t k = 128 - valid; k < 128; k++) dst[k] = 1;
            } else if (strcmp(name, "wp_masks_in") == 0) {
                float *dst = arg_ptr[i];
                memset(dst, 0, 128 * sizeof(float));
                size_t valid = 4 * (size_t)(chunk + 1);
                if (valid > 128) valid = 128;
                for (size_t k = 128 - valid; k < 128; k++) dst[k] = 1;
            }
            const char *dir = getenv("BNNS_INPUT_DIR");
            if (dir) {
                char path[1024];
                snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
                FILE *cf = fopen(path, "rb");
                if (cf) {
                    if (fread(arg_ptr[i], sizeof(float), arg_size[i], cf)
                        != arg_size[i]) { }
                    fclose(cf);
                }
            }
        }
        int status = BNNSGraphContextExecute(ctx, NULL, nargs, args,
                                             workspace_size, workspace);
        if (status != 0) {
            fprintf(stderr, "chunk %d execute status=%d\n", chunk, status);
            return 1;
        }
        if (wordpiece_out) {
            memcpy(logits + rows_total * 8143, wordpiece_out,
                   4 * 8143 * sizeof(float));
            rows_total += 4;
        }
        if (getenv("BNNS_DUMP_CACHES") && chunk < 3) {
            for (int i = 0; i < nargs; i++) {
                const char *name = names[i];
                if (!name || !strstr(name, "_cache_out")) continue;
                char path[1024];
                snprintf(path, sizeof(path), "%s-c%d-%s.f32", prefix, chunk,
                         name);
                FILE *cf = fopen(path, "wb");
                if (cf) {
                    fwrite(arg_ptr[i], sizeof(float), arg_size[i], cf);
                    fclose(cf);
                }
            }
        }
        // Feed the streaming caches back into the inputs.
        for (int i = 0; i < nargs; i++) {
            const char *name = names[i];
            if (!name || !strstr(name, "_cache_out")) continue;
            char input_name[256];
            snprintf(input_name, sizeof(input_name), "%.*s_in",
                     (int)(strlen(name) - 4), name);
            for (int j = 0; j < nargs; j++) {
                if (names[j] && strcmp(names[j], input_name) == 0) {
                    memcpy(arg_ptr[j], arg_ptr[i],
                           arg_size[i] * sizeof(float));
                }
            }
        }
    }
    if (logits) {
        char path[1024];
        snprintf(path, sizeof(path), "%s-logits.f32", prefix);
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(logits, sizeof(float), rows_total * 8143, f); fclose(f); }
        fprintf(stderr, "wrote %zu rows to %s\n", rows_total, path);
    }
    if (!run_all) {
        for (int i = 0; i < nargs; i++) {
            const char *name = names[i];
            if (name && strstr(name, "_out")
                && strcmp(name, "wordpiece_act") != 0) {
                write_f32(prefix, name, arg_ptr[i], arg_size[i]);
            }
        }
    }
    return 0;
}
