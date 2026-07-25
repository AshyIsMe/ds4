#include "ds4_gpu.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum {
    HEAD_DIM = 128,
    MODEL_BYTES = 4096,
};

typedef enum {
    MODE_REFERENCE,
    MODE_COMPARE,
} test_mode;

typedef struct {
    test_mode mode;
    const char *reference_dir;
    const char *output_dir;
    int passed;
    int failed;
} test_context;

typedef struct {
    char magic[8];
    uint64_t count;
} artifact_header;

static void die(const char *what) {
    fprintf(stderr, "FAIL: %s: %s\n", what, strerror(errno));
    exit(1);
}

static void require_gpu(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "FAIL: GPU operation failed: %s\n", what);
        exit(1);
    }
}

static float seeded_value(uint64_t i, uint32_t salt) {
    const int v = (int)((i * 37u + (uint64_t)salt * 17u) % 127u) - 63;
    return (float)v / 48.0f;
}

static void fill_seeded(float *dst, uint64_t count, uint32_t salt) {
    for (uint64_t i = 0; i < count; i++) dst[i] = seeded_value(i, salt);
}

static void make_dir(const char *path) {
    if (mkdir(path, 0775) != 0 && errno != EEXIST) die("mkdir");
}

static void path_join(char *dst, size_t cap,
                      const char *dir, const char *name) {
    const int n = snprintf(dst, cap, "%s/%s.bin", dir, name);
    if (n < 0 || (size_t)n >= cap) {
        fprintf(stderr, "FAIL: artifact path is too long\n");
        exit(1);
    }
}

static int validate_reference_manifest(const char *dir) {
    char path[1024];
    const int n = snprintf(path, sizeof(path), "%s/manifest.json", dir);
    if (n < 0 || (size_t)n >= sizeof(path)) return 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    char text[4097];
    const size_t bytes = fread(text, 1, sizeof(text) - 1u, fp);
    const int complete = feof(fp);
    fclose(fp);
    text[bytes] = '\0';
    return complete &&
        strstr(text, "\"ds4-laguna-metal-reference-v1\"") != NULL &&
        strstr(text, "\"head_dim\": 128") != NULL;
}

static int write_artifact(const char *path, const float *values,
                          uint64_t count) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    artifact_header h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "DS4LAG1", 7);
    h.count = count;
    int ok =
        fwrite(&h, sizeof(h), 1, fp) == 1 &&
        fwrite(values, sizeof(float), (size_t)count, fp) == (size_t)count;
    if (fclose(fp) != 0) ok = 0;
    return ok;
}

static float *read_artifact(const char *path, uint64_t expected_count) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    artifact_header h;
    if (fread(&h, sizeof(h), 1, fp) != 1 ||
        memcmp(h.magic, "DS4LAG1", 7) != 0 ||
        h.count != expected_count ||
        h.count > SIZE_MAX / sizeof(float)) {
        fclose(fp);
        return NULL;
    }
    float *values = malloc((size_t)h.count * sizeof(float));
    if (!values) die("allocating reference values");
    if (fread(values, sizeof(float), (size_t)h.count, fp) !=
            (size_t)h.count ||
        fgetc(fp) != EOF) {
        free(values);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    return values;
}

static void record_case(test_context *ctx,
                        const char *name,
                        const float *actual,
                        uint64_t count,
                        float abs_tol,
                        float rel_tol) {
    char path[1024];
    if (ctx->mode == MODE_REFERENCE) {
        path_join(path, sizeof(path), ctx->output_dir, name);
        if (!write_artifact(path, actual, count)) {
            fprintf(stderr, "FAIL: could not write %s\n", path);
            exit(1);
        }
        printf("%-32s  REFERENCE  values=%llu\n",
               name, (unsigned long long)count);
        ctx->passed++;
        return;
    }

    path_join(path, sizeof(path), ctx->reference_dir, name);
    float *expected = read_artifact(path, count);
    if (!expected) {
        fprintf(stderr, "%-32s  FAIL missing/invalid reference %s\n",
                name, path);
        ctx->failed++;
        return;
    }

    float max_abs = 0.0f;
    float max_rel = 0.0f;
    double sum_sq = 0.0;
    uint64_t first_bad = UINT64_MAX;
    for (uint64_t i = 0; i < count; i++) {
        const float a = actual[i];
        const float e = expected[i];
        const float ae = fabsf(a - e);
        const float re = ae / fmaxf(fabsf(e), 1.0e-6f);
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
        sum_sq += (double)ae * (double)ae;
        if ((!isfinite(a) || !isfinite(e) ||
             ae > abs_tol + rel_tol * fabsf(e)) &&
            first_bad == UINT64_MAX) {
            first_bad = i;
        }
    }
    const float rms = count != 0 ?
        (float)sqrt(sum_sq / (double)count) : 0.0f;
    if (first_bad == UINT64_MAX) {
        printf("%-32s  PASS  max_abs=%g max_rel=%g rms=%g\n",
               name, max_abs, max_rel, rms);
        ctx->passed++;
    } else {
        fprintf(stderr,
                "%-32s  FAIL  index=%llu expected=%g actual=%g "
                "max_abs=%g max_rel=%g rms=%g\n",
                name,
                (unsigned long long)first_bad,
                expected[first_bad],
                actual[first_bad],
                max_abs,
                max_rel,
                rms);
        ctx->failed++;
    }
    if (ctx->output_dir) {
        path_join(path, sizeof(path), ctx->output_dir, name);
        if (!write_artifact(path, actual, count)) {
            fprintf(stderr, "FAIL: could not write candidate %s\n", path);
            exit(1);
        }
    }
    free(expected);
}

static ds4_gpu_tensor *tensor_from_f32(const float *values, uint64_t count) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(count * sizeof(float));
    require_gpu(t != NULL, "tensor allocation");
    require_gpu(ds4_gpu_tensor_write(t, 0, values,
                                     count * sizeof(float)),
                "tensor write");
    return t;
}

static void test_norm_rope(test_context *ctx,
                           const void *model_map,
                           uint64_t model_size,
                           const char *name,
                           uint32_t n_head,
                           uint32_t pos0,
                           uint32_t n_ctx_orig,
                           float freq_base,
                           float freq_scale,
                           float ext_factor,
                           float attn_factor,
                           float beta_fast,
                           float beta_slow) {
    const uint32_t n_tokens = 2;
    const uint64_t count = (uint64_t)n_tokens * n_head * HEAD_DIM;
    float *host = malloc((size_t)count * sizeof(float));
    if (!host) die("allocating norm input");
    fill_seeded(host, count, pos0 + n_head);
    ds4_gpu_tensor *x = tensor_from_f32(host, count);
    require_gpu(ds4_gpu_laguna_head_rms_norm_rope_tensor(
                    x, model_map, model_size, 0, n_tokens, n_head,
                    HEAD_DIM, HEAD_DIM, pos0, n_ctx_orig, freq_base,
                    freq_scale, ext_factor, attn_factor, beta_fast,
                    beta_slow, 1.0e-6f),
                name);
    require_gpu(ds4_gpu_tensor_read(x, 0, host, count * sizeof(float)),
                "norm result read");
    record_case(ctx, name, host, count, 8.0e-4f, 8.0e-4f);
    ds4_gpu_tensor_free(x);
    free(host);
}

static void test_qk_norm_rope(test_context *ctx,
                              const void *model_map,
                              uint64_t model_size) {
    const uint32_t q_head = 48;
    const uint32_t k_head = 8;
    const uint64_t q_count = (uint64_t)q_head * HEAD_DIM;
    const uint64_t k_count = (uint64_t)k_head * HEAD_DIM;
    float *q_host = malloc((size_t)q_count * sizeof(float));
    float *k_host = malloc((size_t)k_count * sizeof(float));
    float *joined = malloc((size_t)(q_count + k_count) * sizeof(float));
    if (!q_host || !k_host || !joined) die("allocating QK input");
    fill_seeded(q_host, q_count, 71);
    fill_seeded(k_host, k_count, 73);
    ds4_gpu_tensor *q = tensor_from_f32(q_host, q_count);
    ds4_gpu_tensor *k = tensor_from_f32(k_host, k_count);
    require_gpu(ds4_gpu_laguna_qk_head_rms_norm_rope_tensor(
                    q, k, model_map, model_size, 0, 0, 1, q_head, k_head,
                    HEAD_DIM, HEAD_DIM, 32760, 4096, 10000000.0f,
                    0.25f, 1.0f, 1.0f, 32.0f, 1.0f, 1.0e-6f),
                "combined QK norm/RoPE");
    require_gpu(ds4_gpu_tensor_read(q, 0, joined,
                                    q_count * sizeof(float)),
                "Q result read");
    require_gpu(ds4_gpu_tensor_read(k, 0, joined + q_count,
                                    k_count * sizeof(float)),
                "K result read");
    record_case(ctx, "qk_norm_rope_combined", joined, q_count + k_count,
                8.0e-4f, 8.0e-4f);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(k);
    free(q_host);
    free(k_host);
    free(joined);
}

static void zero_tensor_bytes(ds4_gpu_tensor *tensor, uint64_t bytes) {
    void *zero = calloc(1, (size_t)bytes);
    if (!zero) die("allocating zero buffer");
    require_gpu(ds4_gpu_tensor_write(tensor, 0, zero, bytes),
                "zero tensor write");
    free(zero);
}

static void test_decode_attention(test_context *ctx,
                                  const char *name,
                                  uint32_t n_head,
                                  uint32_t n_head_kv) {
    const uint32_t steps = 6;
    const uint32_t cap = 4;
    const uint64_t q_count = (uint64_t)n_head * HEAD_DIM;
    const uint64_t kv_count = (uint64_t)n_head_kv * HEAD_DIM;
    const uint64_t cache_count = (uint64_t)cap * kv_count;
    const uint64_t output_count = (uint64_t)steps * q_count;
    float *q_host = malloc((size_t)q_count * sizeof(float));
    float *k_host = malloc((size_t)kv_count * sizeof(float));
    float *v_host = malloc((size_t)kv_count * sizeof(float));
    float *gate_host = malloc((size_t)n_head * sizeof(float));
    float *output = malloc((size_t)output_count * sizeof(float));
    if (!q_host || !k_host || !v_host || !gate_host || !output) {
        die("allocating decode fixture");
    }
    ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *k = ds4_gpu_tensor_alloc(kv_count * sizeof(float));
    ds4_gpu_tensor *v = ds4_gpu_tensor_alloc(kv_count * sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(n_head * sizeof(float));
    ds4_gpu_tensor *key_cache =
        ds4_gpu_tensor_alloc(cache_count * sizeof(uint16_t));
    ds4_gpu_tensor *value_cache =
        ds4_gpu_tensor_alloc(cache_count * sizeof(uint16_t));
    require_gpu(heads && q && k && v && gate && key_cache && value_cache,
                "decode tensors");
    zero_tensor_bytes(key_cache, cache_count * sizeof(uint16_t));
    zero_tensor_bytes(value_cache, cache_count * sizeof(uint16_t));

    for (uint32_t pos = 0; pos < steps; pos++) {
        fill_seeded(q_host, q_count, 101 + pos);
        fill_seeded(k_host, kv_count, 131 + pos);
        fill_seeded(v_host, kv_count, 151 + pos);
        fill_seeded(gate_host, n_head, 181 + pos);
        require_gpu(ds4_gpu_tensor_write(q, 0, q_host,
                                         q_count * sizeof(float)) &&
                    ds4_gpu_tensor_write(k, 0, k_host,
                                         kv_count * sizeof(float)) &&
                    ds4_gpu_tensor_write(v, 0, v_host,
                                         kv_count * sizeof(float)) &&
                    ds4_gpu_tensor_write(gate, 0, gate_host,
                                         n_head * sizeof(float)),
                    "decode input writes");
        const uint32_t key_count = pos + 1u < cap ? pos + 1u : cap;
        const uint32_t key_start = pos + 1u - key_count;
        require_gpu(ds4_gpu_laguna_store_attention_tensor(
                        heads, key_cache, value_cache, q, k, v, gate,
                        pos, cap, key_start, key_count, n_head, n_head_kv,
                        HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
                    "decode attention");
        require_gpu(ds4_gpu_tensor_read(
                        heads, 0, output + (uint64_t)pos * q_count,
                        q_count * sizeof(float)),
                    "decode result read");
    }
    record_case(ctx, name, output, output_count, 4.0e-3f, 4.0e-3f);

    ds4_gpu_tensor_free(heads);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(k);
    ds4_gpu_tensor_free(v);
    ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(key_cache);
    ds4_gpu_tensor_free(value_cache);
    free(q_host);
    free(k_host);
    free(v_host);
    free(gate_host);
    free(output);
}

static void test_prefill_attention(test_context *ctx) {
    const uint32_t n_tokens = 6;
    const uint32_t cap = 4;
    const uint32_t n_head = 72;
    const uint32_t n_head_kv = 8;
    const uint64_t q_count =
        (uint64_t)n_tokens * n_head * HEAD_DIM;
    const uint64_t kv_count =
        (uint64_t)n_tokens * n_head_kv * HEAD_DIM;
    const uint64_t gate_count = (uint64_t)n_tokens * n_head;
    const uint64_t cache_count =
        (uint64_t)cap * n_head_kv * HEAD_DIM;
    float *q_host = malloc((size_t)q_count * sizeof(float));
    float *k_host = malloc((size_t)kv_count * sizeof(float));
    float *v_host = malloc((size_t)kv_count * sizeof(float));
    float *gate_host = malloc((size_t)gate_count * sizeof(float));
    float *output = malloc((size_t)q_count * sizeof(float));
    if (!q_host || !k_host || !v_host || !gate_host || !output) {
        die("allocating prefill fixture");
    }
    fill_seeded(q_host, q_count, 211);
    fill_seeded(k_host, kv_count, 223);
    fill_seeded(v_host, kv_count, 227);
    fill_seeded(gate_host, gate_count, 229);
    ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *q = tensor_from_f32(q_host, q_count);
    ds4_gpu_tensor *k = tensor_from_f32(k_host, kv_count);
    ds4_gpu_tensor *v = tensor_from_f32(v_host, kv_count);
    ds4_gpu_tensor *gate = tensor_from_f32(gate_host, gate_count);
    ds4_gpu_tensor *key_cache =
        ds4_gpu_tensor_alloc(cache_count * sizeof(uint16_t));
    ds4_gpu_tensor *value_cache =
        ds4_gpu_tensor_alloc(cache_count * sizeof(uint16_t));
    ds4_gpu_tensor *staged_key =
        ds4_gpu_tensor_alloc(kv_count * sizeof(uint16_t));
    ds4_gpu_tensor *staged_value =
        ds4_gpu_tensor_alloc(kv_count * sizeof(uint16_t));
    require_gpu(heads && key_cache && value_cache && staged_key &&
                    staged_value,
                "prefill tensors");
    zero_tensor_bytes(key_cache, cache_count * sizeof(uint16_t));
    zero_tensor_bytes(value_cache, cache_count * sizeof(uint16_t));
    require_gpu(ds4_gpu_laguna_attention_prefill_tensor(
                    heads, key_cache, value_cache, staged_key, staged_value,
                    q, k, v, gate, 0, n_tokens, cap, n_head, n_head_kv,
                    HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
                "prefill attention");
    require_gpu(ds4_gpu_tensor_read(heads, 0, output,
                                    q_count * sizeof(float)),
                "prefill result read");
    record_case(ctx, "prefill_attention_72_8_ring", output, q_count,
                4.0e-3f, 4.0e-3f);

    ds4_gpu_tensor_free(heads);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(k);
    ds4_gpu_tensor_free(v);
    ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(key_cache);
    ds4_gpu_tensor_free(value_cache);
    ds4_gpu_tensor_free(staged_key);
    ds4_gpu_tensor_free(staged_value);
    free(q_host);
    free(k_host);
    free(v_host);
    free(gate_host);
    free(output);
}

static void test_router_top10(test_context *ctx,
                              const void *model_map,
                              uint64_t model_size) {
    const uint32_t n_expert = 256;
    const uint32_t n_used = 10;
    const uint64_t bias_offset = HEAD_DIM * sizeof(float);
    float logits_host[n_expert];
    float probs_host[n_expert];
    float weights_host[n_used];
    int32_t selected_host[n_used];
    float artifact[n_expert + 2u * n_used];
    fill_seeded(logits_host, n_expert, 241);

    ds4_gpu_tensor *logits = tensor_from_f32(logits_host, n_expert);
    ds4_gpu_tensor *probs =
        ds4_gpu_tensor_alloc((uint64_t)n_expert * sizeof(float));
    ds4_gpu_tensor *weights =
        ds4_gpu_tensor_alloc((uint64_t)n_used * sizeof(float));
    ds4_gpu_tensor *selected =
        ds4_gpu_tensor_alloc((uint64_t)n_used * sizeof(int32_t));
    require_gpu(probs && weights && selected, "router tensors");
    require_gpu(ds4_gpu_glm_router_select_tensor(
                    selected, weights, probs, model_map, model_size,
                    bias_offset, logits, n_expert, n_used, 1.0f),
                "Laguna top-10 router");
    require_gpu(ds4_gpu_tensor_read(probs, 0, probs_host,
                                    sizeof(probs_host)) &&
                ds4_gpu_tensor_read(weights, 0, weights_host,
                                    sizeof(weights_host)) &&
                ds4_gpu_tensor_read(selected, 0, selected_host,
                                    sizeof(selected_host)),
                "router result read");
    memcpy(artifact, probs_host, sizeof(probs_host));
    memcpy(artifact + n_expert, weights_host, sizeof(weights_host));
    for (uint32_t i = 0; i < n_used; i++) {
        artifact[n_expert + n_used + i] = (float)selected_host[i];
    }
    record_case(ctx, "router_top10", artifact,
                n_expert + 2u * n_used, 5.0e-5f, 5.0e-5f);
    ds4_gpu_tensor_free(logits);
    ds4_gpu_tensor_free(probs);
    ds4_gpu_tensor_free(weights);
    ds4_gpu_tensor_free(selected);
}

static void write_manifest(const test_context *ctx) {
    if (ctx->mode != MODE_REFERENCE) return;
    char path[1024];
    const int n = snprintf(path, sizeof(path), "%s/manifest.json",
                           ctx->output_dir);
    if (n < 0 || (size_t)n >= sizeof(path)) {
        fprintf(stderr, "FAIL: manifest path is too long\n");
        exit(1);
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) die("opening manifest");
    fputs("{\n"
          "  \"format\": \"ds4-laguna-metal-reference-v1\",\n"
          "  \"head_dim\": 128,\n"
          "  \"cases\": [\n"
          "    \"norm_rope_global_48\",\n"
          "    \"norm_rope_swa_72\",\n"
          "    \"qk_norm_rope_combined\",\n"
          "    \"decode_attention_48_8_ring\",\n"
          "    \"decode_attention_72_8_ring\",\n"
          "    \"prefill_attention_72_8_ring\",\n"
          "    \"router_top10\"\n"
          "  ]\n"
          "}\n", fp);
    if (fclose(fp) != 0) die("closing manifest");
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage:\n"
            "  %s --reference OUTPUT_DIR\n"
            "  %s --compare REFERENCE_DIR OUTPUT_DIR\n",
            argv0, argv0);
}

int main(int argc, char **argv) {
    test_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    if (argc == 3 && strcmp(argv[1], "--reference") == 0) {
        ctx.mode = MODE_REFERENCE;
        ctx.output_dir = argv[2];
    } else if (argc == 4 && strcmp(argv[1], "--compare") == 0) {
        ctx.mode = MODE_COMPARE;
        ctx.reference_dir = argv[2];
        ctx.output_dir = argv[3];
    } else {
        usage(argv[0]);
        return 2;
    }
    if (ctx.mode == MODE_COMPARE &&
        !validate_reference_manifest(ctx.reference_dir)) {
        fprintf(stderr,
                "FAIL: reference manifest is missing, oversized, or has an "
                "unsupported format/head dimension\n");
        return 2;
    }
    make_dir(ctx.output_dir);

    void *model_map = NULL;
    if (posix_memalign(&model_map, 4096, MODEL_BYTES) != 0 || !model_map) {
        die("allocating aligned model fixture");
    }
    memset(model_map, 0, MODEL_BYTES);
    float *norm_weight = (float *)model_map;
    for (uint32_t i = 0; i < HEAD_DIM; i++) {
        norm_weight[i] = 0.75f + (float)(i % 17u) / 32.0f;
    }
    float *router_bias =
        (float *)((char *)model_map + HEAD_DIM * sizeof(float));
    fill_seeded(router_bias, 256, 251);

    require_gpu(ds4_gpu_init(), "GPU initialization");
    ds4_gpu_set_ssd_streaming(false);
    ds4_gpu_set_ram_offload(false);
    require_gpu(ds4_gpu_set_model_map(model_map, MODEL_BYTES),
                "model map registration");
    require_gpu(ds4_gpu_set_model_map_range(model_map, MODEL_BYTES, 0,
                                            MODEL_BYTES, MODEL_BYTES),
                "model fixture device mapping");

    test_norm_rope(&ctx, model_map, MODEL_BYTES,
                   "norm_rope_global_48", 48, 32760, 4096,
                   10000000.0f, 0.25f, 1.0f, 1.0f, 32.0f, 1.0f);
    test_norm_rope(&ctx, model_map, MODEL_BYTES,
                   "norm_rope_swa_72", 72, 508, 262144,
                   1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    test_qk_norm_rope(&ctx, model_map, MODEL_BYTES);
    test_decode_attention(&ctx, "decode_attention_48_8_ring", 48, 8);
    test_decode_attention(&ctx, "decode_attention_72_8_ring", 72, 8);
    test_prefill_attention(&ctx);
    test_router_top10(&ctx, model_map, MODEL_BYTES);
    require_gpu(ds4_gpu_synchronize(), "final GPU synchronization");
    write_manifest(&ctx);
    ds4_gpu_cleanup();
    free(model_map);

    printf("\nLaguna accuracy: %d passed, %d failed\n",
           ctx.passed, ctx.failed);
    return ctx.failed == 0 ? 0 : 1;
}
