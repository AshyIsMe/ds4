// Laguna-specific ROCm primitives.
//
// The C graph owns model semantics and scheduling.  These kernels implement
// the operations that are not shared with the existing GLM ROCm path.  The
// attention kernels intentionally favor a simple, bounded-memory online
// softmax implementation; optimized grouped-GQA kernels can replace them
// without changing this API.

__device__ static float laguna_yarn_ramp(float low, float high, int i0) {
    const float y = ((float)(i0 / 2) - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

__device__ static void laguna_yarn_corr_dims(
        uint32_t n_rot,
        uint32_t n_ctx_orig,
        float freq_base,
        float beta_fast,
        float beta_slow,
        float *low,
        float *high) {
    const float denom = 2.0f * logf(freq_base);
    *low = floorf((float)n_rot *
                  logf((float)n_ctx_orig /
                       (beta_fast * 2.0f * (float)M_PI)) /
                  denom);
    *high = ceilf((float)n_rot *
                  logf((float)n_ctx_orig /
                       (beta_slow * 2.0f * (float)M_PI)) /
                  denom);
    *low = fmaxf(0.0f, *low);
    *high = fminf((float)n_rot - 1.0f, *high);
}

__device__ static void laguna_yarn_sincos(
        float theta_extrap,
        float freq_scale,
        float corr_low,
        float corr_high,
        int i0,
        float ext_factor,
        float attn_factor,
        float *cos_theta,
        float *sin_theta) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        const float ramp_mix =
            laguna_yarn_ramp(corr_low, corr_high, i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) +
                theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

__global__ static void laguna_head_rms_norm_rope_neox_kernel(
        float *x,
        const float *weight,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float eps) {
    const uint32_t row_index = blockIdx.x;
    const uint32_t rows = n_tokens * n_head;
    if (row_index >= rows) return;
    float *row = x + (uint64_t)row_index * head_dim;

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = row[i];
        ss += v * v;
    }
    __shared__ float reduction[256];
    reduction[threadIdx.x] = ss;
    __syncthreads();
    for (uint32_t step = blockDim.x >> 1u; step != 0u; step >>= 1u) {
        if (threadIdx.x < step) {
            reduction[threadIdx.x] += reduction[threadIdx.x + step];
        }
        __syncthreads();
    }

    const float inv = rsqrtf(reduction[0] / (float)head_dim + eps);
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        row[i] = row[i] * inv * weight[i];
    }
    __syncthreads();

    const uint32_t half_rot = n_rot >> 1u;
    if (threadIdx.x >= half_rot) return;

    float corr_low = 0.0f;
    float corr_high = 0.0f;
    if (ext_factor != 0.0f) {
        laguna_yarn_corr_dims(n_rot, n_ctx_orig, freq_base,
                              beta_fast, beta_slow,
                              &corr_low, &corr_high);
    }
    const uint32_t token = row_index / n_head;
    const int rel_i0 = (int)(threadIdx.x * 2u);
    const float theta =
        (float)(pos0 + token) *
        powf(freq_base, -(float)rel_i0 / (float)n_rot);
    float c = 0.0f;
    float s = 0.0f;
    laguna_yarn_sincos(theta, freq_scale, corr_low, corr_high, rel_i0,
                       ext_factor, attn_factor, &c, &s);
    const float x0 = row[threadIdx.x];
    const float x1 = row[threadIdx.x + half_rot];
    row[threadIdx.x] = x0 * c - x1 * s;
    row[threadIdx.x + half_rot] = x0 * s + x1 * c;
}

__global__ static void laguna_store_kv_f16_kernel(
        const float *k,
        const float *v,
        __half *key_cache,
        __half *value_cache,
        uint32_t cache_row,
        uint32_t cache_cap,
        uint32_t width) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width || cache_row >= cache_cap) return;
    const uint64_t dst = (uint64_t)cache_row * width + i;
    key_cache[dst] = __float2half(k[i]);
    value_cache[dst] = __float2half(v[i]);
}

__global__ static void laguna_stage_kv_f16_kernel(
        const float *k,
        const float *v,
        __half *staged_key,
        __half *staged_value,
        uint64_t values) {
    const uint64_t i =
        (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    staged_key[i] = __float2half(k[i]);
    staged_value[i] = __float2half(v[i]);
}

__device__ static float laguna_softplus(float value) {
    return value > 20.0f ? value : log1pf(expf(value));
}

// One block owns one query head.  Each thread owns one head dimension, while
// the block walks visible keys in causal order and maintains an online
// softmax.  This uses constant scratch memory regardless of context length.
__global__ static void laguna_attention_decode_f16_kernel(
        float *out,
        const float *q,
        const float *gate,
        const __half *key_cache,
        const __half *value_cache,
        uint32_t cache_cap,
        uint32_t key_start,
        uint32_t key_count,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        float scale) {
    const uint32_t head = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (head >= n_head || d >= head_dim || n_head_kv == 0u ||
        key_count == 0u) {
        return;
    }
    const uint32_t heads_per_kv = n_head / n_head_kv;
    const uint32_t kv_head = head / heads_per_kv;
    const uint32_t cache_width = n_head_kv * head_dim;
    const float qv = q[(uint64_t)head * head_dim + d];
    float acc = 0.0f;

    __shared__ float dot[128];
    __shared__ float running_max;
    __shared__ float running_sum;
    __shared__ float old_scale;
    __shared__ float value_scale;
    if (d == 0u) {
        running_max = -INFINITY;
        running_sum = 0.0f;
    }
    __syncthreads();

    for (uint32_t i = 0; i < key_count; i++) {
        const uint32_t key_pos = key_start + i;
        const uint32_t cache_row = key_pos % cache_cap;
        const uint64_t kv_index =
            (uint64_t)cache_row * cache_width +
            (uint64_t)kv_head * head_dim + d;
        dot[d] = qv * __half2float(key_cache[kv_index]);
        __syncthreads();
        for (uint32_t step = head_dim >> 1u; step != 0u; step >>= 1u) {
            if (d < step) dot[d] += dot[d + step];
            __syncthreads();
        }
        if (d == 0u) {
            const float score = dot[0] * scale;
            const float next_max = fmaxf(running_max, score);
            old_scale = isinf(running_max) ? 0.0f :
                        expf(running_max - next_max);
            value_scale = expf(score - next_max);
            running_sum = running_sum * old_scale + value_scale;
            running_max = next_max;
        }
        __syncthreads();
        acc = acc * old_scale +
              __half2float(value_cache[kv_index]) * value_scale;
        __syncthreads();
    }

    const float gate_scale = laguna_softplus(gate[head]);
    out[(uint64_t)head * head_dim + d] =
        (running_sum > 0.0f ? acc / running_sum : 0.0f) * gate_scale;
}

__global__ static void laguna_attention_prefill_f16_kernel(
        float *out,
        const float *q,
        const float *gate,
        const __half *key_cache,
        const __half *value_cache,
        const __half *staged_key,
        const __half *staged_value,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        float scale) {
    const uint32_t head = blockIdx.x;
    const uint32_t token = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (head >= n_head || token >= n_tokens || d >= head_dim ||
        n_head_kv == 0u || cache_cap == 0u) {
        return;
    }
    const uint32_t heads_per_kv = n_head / n_head_kv;
    const uint32_t kv_head = head / heads_per_kv;
    const uint32_t cache_width = n_head_kv * head_dim;
    const uint32_t query_pos = pos0 + token;
    const uint32_t key_count =
        query_pos + 1u < cache_cap ? query_pos + 1u : cache_cap;
    const uint32_t key_start = query_pos + 1u - key_count;
    const float qv =
        q[((uint64_t)token * n_head + head) * head_dim + d];
    float acc = 0.0f;

    __shared__ float dot[128];
    __shared__ float running_max;
    __shared__ float running_sum;
    __shared__ float old_scale;
    __shared__ float value_scale;
    if (d == 0u) {
        running_max = -INFINITY;
        running_sum = 0.0f;
    }
    __syncthreads();

    for (uint32_t key_pos = key_start; key_pos <= query_pos; key_pos++) {
        const bool current = key_pos >= pos0;
        const uint32_t source_row =
            current ? key_pos - pos0 : key_pos % cache_cap;
        const uint64_t kv_index =
            (uint64_t)source_row * cache_width +
            (uint64_t)kv_head * head_dim + d;
        const float key_value = current ?
            __half2float(staged_key[kv_index]) :
            __half2float(key_cache[kv_index]);
        dot[d] = qv * key_value;
        __syncthreads();
        for (uint32_t step = head_dim >> 1u; step != 0u; step >>= 1u) {
            if (d < step) dot[d] += dot[d + step];
            __syncthreads();
        }
        if (d == 0u) {
            const float score = dot[0] * scale;
            const float next_max = fmaxf(running_max, score);
            old_scale = isinf(running_max) ? 0.0f :
                        expf(running_max - next_max);
            value_scale = expf(score - next_max);
            running_sum = running_sum * old_scale + value_scale;
            running_max = next_max;
        }
        __syncthreads();
        const float value = current ?
            __half2float(staged_value[kv_index]) :
            __half2float(value_cache[kv_index]);
        acc = acc * old_scale + value * value_scale;
        __syncthreads();
    }

    const float gate_scale =
        laguna_softplus(gate[(uint64_t)token * n_head + head]);
    out[((uint64_t)token * n_head + head) * head_dim + d] =
        (running_sum > 0.0f ? acc / running_sum : 0.0f) * gate_scale;
}

// RDNA3 executes wave32 for gfx11.  These vectorized kernels mirror the Metal
// SIMD-group implementation: every lane owns four head dimensions, and K/V
// rows are visited with an online softmax.  The scalar 128-thread kernels
// above remain useful as a straightforward diagnostic implementation.
__global__ static void laguna_attention_decode_wave32_f16_kernel(
        float *out,
        const float *q,
        const float *gate,
        const __half *key_cache,
        const __half *value_cache,
        uint32_t cache_cap,
        uint32_t key_start,
        uint32_t key_count,
        uint32_t n_head,
        uint32_t n_head_kv,
        float scale) {
    const uint32_t head = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (head >= n_head || lane >= 32u || n_head_kv == 0u ||
        key_count == 0u) {
        return;
    }
    const uint32_t heads_per_kv = n_head / n_head_kv;
    const uint32_t kv_head = head / heads_per_kv;
    const uint32_t cache_width = n_head_kv * 128u;
    const float *qh = q + (uint64_t)head * 128u;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32u];
    const float q2 = qh[lane + 64u];
    const float q3 = qh[lane + 96u];
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float max_score = -INFINITY;
    float score_sum = 0.0f;

    for (uint32_t i = 0; i < key_count; i++) {
        const uint32_t cache_row = (key_start + i) % cache_cap;
        const uint64_t base =
            (uint64_t)cache_row * cache_width +
            (uint64_t)kv_head * 128u;
        float partial =
            q0 * __half2float(key_cache[base + lane]) +
            q1 * __half2float(key_cache[base + lane + 32u]) +
            q2 * __half2float(key_cache[base + lane + 64u]) +
            q3 * __half2float(key_cache[base + lane + 96u]);
        partial = warp_sum_f32(partial);
        const float score = __shfl(partial, 0, 32) * scale;
        const float next_max = fmaxf(max_score, score);
        const float previous =
            isinf(max_score) ? 0.0f : expf(max_score - next_max);
        const float current = expf(score - next_max);
        score_sum = score_sum * previous + current;
        a0 = a0 * previous +
             __half2float(value_cache[base + lane]) * current;
        a1 = a1 * previous +
             __half2float(value_cache[base + lane + 32u]) * current;
        a2 = a2 * previous +
             __half2float(value_cache[base + lane + 64u]) * current;
        a3 = a3 * previous +
             __half2float(value_cache[base + lane + 96u]) * current;
        max_score = next_max;
    }

    const float factor =
        (score_sum > 0.0f ? 1.0f / score_sum : 0.0f) *
        laguna_softplus(gate[head]);
    float *oh = out + (uint64_t)head * 128u;
    oh[lane] = a0 * factor;
    oh[lane + 32u] = a1 * factor;
    oh[lane + 64u] = a2 * factor;
    oh[lane + 96u] = a3 * factor;
}

__global__ static void laguna_attention_prefill_wave32_f16_kernel(
        float *out,
        const float *q,
        const float *gate,
        const __half *key_cache,
        const __half *value_cache,
        const __half *staged_key,
        const __half *staged_value,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t n_head,
        uint32_t n_head_kv,
        float scale) {
    const uint32_t head = blockIdx.x;
    const uint32_t token = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (head >= n_head || token >= n_tokens || lane >= 32u ||
        n_head_kv == 0u || cache_cap == 0u) {
        return;
    }
    const uint32_t heads_per_kv = n_head / n_head_kv;
    const uint32_t kv_head = head / heads_per_kv;
    const uint32_t cache_width = n_head_kv * 128u;
    const uint32_t query_pos = pos0 + token;
    const uint32_t key_count =
        query_pos + 1u < cache_cap ? query_pos + 1u : cache_cap;
    const uint32_t key_start = query_pos + 1u - key_count;
    const float *qh =
        q + ((uint64_t)token * n_head + head) * 128u;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32u];
    const float q2 = qh[lane + 64u];
    const float q3 = qh[lane + 96u];
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float max_score = -INFINITY;
    float score_sum = 0.0f;

    for (uint32_t key_pos = key_start; key_pos <= query_pos; key_pos++) {
        const bool current_chunk = key_pos >= pos0;
        const uint32_t source_row =
            current_chunk ? key_pos - pos0 : key_pos % cache_cap;
        const uint64_t base =
            (uint64_t)source_row * cache_width +
            (uint64_t)kv_head * 128u;
        const __half *keys = current_chunk ? staged_key : key_cache;
        const __half *values = current_chunk ? staged_value : value_cache;
        float partial =
            q0 * __half2float(keys[base + lane]) +
            q1 * __half2float(keys[base + lane + 32u]) +
            q2 * __half2float(keys[base + lane + 64u]) +
            q3 * __half2float(keys[base + lane + 96u]);
        partial = warp_sum_f32(partial);
        const float score = __shfl(partial, 0, 32) * scale;
        const float next_max = fmaxf(max_score, score);
        const float previous =
            isinf(max_score) ? 0.0f : expf(max_score - next_max);
        const float current = expf(score - next_max);
        score_sum = score_sum * previous + current;
        a0 = a0 * previous +
             __half2float(values[base + lane]) * current;
        a1 = a1 * previous +
             __half2float(values[base + lane + 32u]) * current;
        a2 = a2 * previous +
             __half2float(values[base + lane + 64u]) * current;
        a3 = a3 * previous +
             __half2float(values[base + lane + 96u]) * current;
        max_score = next_max;
    }

    const float factor =
        (score_sum > 0.0f ? 1.0f / score_sum : 0.0f) *
        laguna_softplus(gate[(uint64_t)token * n_head + head]);
    float *oh =
        out + ((uint64_t)token * n_head + head) * 128u;
    oh[lane] = a0 * factor;
    oh[lane + 32u] = a1 * factor;
    oh[lane + 64u] = a2 * factor;
    oh[lane + 96u] = a3 * factor;
}

__global__ static void laguna_commit_kv_f16_kernel(
        __half *key_cache,
        __half *value_cache,
        const __half *staged_key,
        const __half *staged_value,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t width) {
    const uint64_t values = (uint64_t)n_tokens * width;
    const uint64_t i =
        (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    const uint32_t token = (uint32_t)(i / width);
    const uint32_t col = (uint32_t)(i - (uint64_t)token * width);
    const uint64_t dst =
        (uint64_t)((pos0 + token) % cache_cap) * width + col;
    key_cache[dst] = staged_key[i];
    value_cache[dst] = staged_value[i];
}

extern "C" int ds4_gpu_laguna_head_rms_norm_rope_tensor(
        ds4_gpu_tensor *x,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float eps) {
    uint64_t weight_bytes = 0;
    uint64_t rows = 0;
    if (!x || !model_map || head_dim == 0u || n_rot > head_dim ||
        (n_rot & 1u) != 0u ||
        !cuda_u64_mul_checked(head_dim, sizeof(float), &weight_bytes) ||
        !cuda_u64_mul_checked(n_tokens, n_head, &rows) ||
        rows > UINT32_MAX ||
        !cuda_model_range_fits(model_size, weight_offset, weight_bytes) ||
        !cuda_tensor_has_elems3(x, n_tokens, n_head, head_dim,
                                sizeof(float))) {
        return 0;
    }
    if (rows == 0u) return 1;
    const float *weight = (const float *)cuda_model_range_ptr(
        model_map, weight_offset, weight_bytes, "Laguna head RMS weight");
    if (!weight) return 0;
    laguna_head_rms_norm_rope_neox_kernel<<<(uint32_t)rows, 256>>>(
        (float *)x->ptr, weight, n_tokens, n_head, head_dim, n_rot, pos0,
        n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor,
        beta_fast, beta_slow, eps);
    return cuda_ok(cudaGetLastError(),
                   "Laguna head RMS norm/RoPE launch");
}

extern "C" int ds4_gpu_laguna_qk_head_rms_norm_rope_tensor(
        ds4_gpu_tensor *q,
        ds4_gpu_tensor *k,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_weight_offset,
        uint64_t k_weight_offset,
        uint32_t n_tokens,
        uint32_t n_q_head,
        uint32_t n_k_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float eps) {
    return ds4_gpu_laguna_head_rms_norm_rope_tensor(
               q, model_map, model_size, q_weight_offset, n_tokens,
               n_q_head, head_dim, n_rot, pos0, n_ctx_orig, freq_base,
               freq_scale, ext_factor, attn_factor, beta_fast, beta_slow,
               eps) &&
           ds4_gpu_laguna_head_rms_norm_rope_tensor(
               k, model_map, model_size, k_weight_offset, n_tokens,
               n_k_head, head_dim, n_rot, pos0, n_ctx_orig, freq_base,
               freq_scale, ext_factor, attn_factor, beta_fast, beta_slow,
               eps);
}

extern "C" int ds4_gpu_laguna_store_attention_tensor(
        ds4_gpu_tensor *heads,
        ds4_gpu_tensor *key_cache,
        ds4_gpu_tensor *value_cache,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *gate,
        uint32_t pos,
        uint32_t cache_cap,
        uint32_t key_start,
        uint32_t key_count,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        float scale) {
    uint64_t heads_values = 0;
    uint64_t kv_width = 0;
    uint64_t cache_values = 0;
    if (!heads || !key_cache || !value_cache || !q || !k || !v || !gate ||
        cache_cap == 0u || n_head_kv == 0u || head_dim != 128u ||
        n_head % n_head_kv != 0u ||
        !cuda_u64_mul_checked(n_head, head_dim, &heads_values) ||
        !cuda_u64_mul_checked(n_head_kv, head_dim, &kv_width) ||
        !cuda_u64_mul_checked(cache_cap, kv_width, &cache_values) ||
        !cuda_tensor_has_f32(heads, heads_values) ||
        !cuda_tensor_has_f32(q, heads_values) ||
        !cuda_tensor_has_f32(gate, n_head) ||
        !cuda_tensor_has_f32(k, kv_width) ||
        !cuda_tensor_has_f32(v, kv_width) ||
        key_cache->bytes < cache_values * sizeof(__half) ||
        value_cache->bytes < cache_values * sizeof(__half)) {
        return 0;
    }
    if (key_count == 0u) return 0;
    const uint32_t width = (uint32_t)kv_width;
    laguna_store_kv_f16_kernel<<<(width + 255u) / 256u, 256>>>(
        (const float *)k->ptr, (const float *)v->ptr,
        (__half *)key_cache->ptr, (__half *)value_cache->ptr,
        pos % cache_cap, cache_cap, width);
    if (!cuda_ok(cudaGetLastError(), "Laguna KV store launch")) return 0;
    laguna_attention_decode_wave32_f16_kernel<<<n_head, 32>>>(
        (float *)heads->ptr, (const float *)q->ptr,
        (const float *)gate->ptr, (const __half *)key_cache->ptr,
        (const __half *)value_cache->ptr, cache_cap, key_start, key_count,
        n_head, n_head_kv, scale);
    return cuda_ok(cudaGetLastError(), "Laguna decode attention launch");
}

extern "C" int ds4_gpu_laguna_attention_prefill_tensor(
        ds4_gpu_tensor *heads,
        ds4_gpu_tensor *key_cache,
        ds4_gpu_tensor *value_cache,
        ds4_gpu_tensor *staged_key,
        ds4_gpu_tensor *staged_value,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *gate,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        float scale) {
    uint64_t heads_per_token = 0;
    uint64_t head_values = 0;
    uint64_t kv_width = 0;
    uint64_t staged_values = 0;
    uint64_t cache_values = 0;
    if (!heads || !key_cache || !value_cache || !staged_key ||
        !staged_value || !q || !k || !v || !gate || n_tokens == 0u ||
        cache_cap == 0u || n_head_kv == 0u || head_dim != 128u ||
        n_head % n_head_kv != 0u ||
        !cuda_u64_mul_checked(n_head, head_dim, &heads_per_token) ||
        !cuda_u64_mul_checked(n_tokens, heads_per_token, &head_values) ||
        !cuda_u64_mul_checked(n_head_kv, head_dim, &kv_width) ||
        !cuda_u64_mul_checked(n_tokens, kv_width, &staged_values) ||
        !cuda_u64_mul_checked(cache_cap, kv_width, &cache_values) ||
        !cuda_tensor_has_f32(heads, head_values) ||
        !cuda_tensor_has_f32(q, head_values) ||
        !cuda_tensor_has_f32(gate, (uint64_t)n_tokens * n_head) ||
        !cuda_tensor_has_f32(k, staged_values) ||
        !cuda_tensor_has_f32(v, staged_values) ||
        staged_key->bytes < staged_values * sizeof(__half) ||
        staged_value->bytes < staged_values * sizeof(__half) ||
        key_cache->bytes < cache_values * sizeof(__half) ||
        value_cache->bytes < cache_values * sizeof(__half)) {
        return 0;
    }

    laguna_stage_kv_f16_kernel<<<
        (uint32_t)((staged_values + 255u) / 256u), 256>>>(
        (const float *)k->ptr, (const float *)v->ptr,
        (__half *)staged_key->ptr, (__half *)staged_value->ptr,
        staged_values);
    if (!cuda_ok(cudaGetLastError(), "Laguna prefill KV stage launch")) {
        return 0;
    }
    const dim3 grid(n_head, n_tokens, 1u);
    laguna_attention_prefill_wave32_f16_kernel<<<grid, 32>>>(
        (float *)heads->ptr, (const float *)q->ptr,
        (const float *)gate->ptr, (const __half *)key_cache->ptr,
        (const __half *)value_cache->ptr,
        (const __half *)staged_key->ptr,
        (const __half *)staged_value->ptr, pos0, n_tokens, cache_cap,
        n_head, n_head_kv, scale);
    if (!cuda_ok(cudaGetLastError(), "Laguna prefill attention launch")) {
        return 0;
    }
    laguna_commit_kv_f16_kernel<<<
        (uint32_t)((staged_values + 255u) / 256u), 256>>>(
        (__half *)key_cache->ptr, (__half *)value_cache->ptr,
        (const __half *)staged_key->ptr,
        (const __half *)staged_value->ptr, pos0, n_tokens, cache_cap,
        (uint32_t)kv_width);
    return cuda_ok(cudaGetLastError(), "Laguna prefill KV commit launch");
}
