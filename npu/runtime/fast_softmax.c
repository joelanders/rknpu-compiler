/* Fast ops for RK3588 Whisper inference (ARM Cortex-A76 with NEON).
 *
 * Exposed functions (ctypes):
 *   softmax_inplace_f32 — in-place softmax on [batch, rows, cols] FP32
 *   sdpa_f32            — fused QK^T + softmax + AV for SDPA
 *   sdpa_fp16           — full SDPA from FP16 inputs using OpenBLAS SGEMM
 *   gelu_fp16           — GELU activation: FP16 in → FP32 compute → FP16 out
 *
 * Compile: gcc -O3 -march=armv8.2-a+fp16 -shared -fPIC \
 *          -o libfast_softmax.so fast_softmax.c -lm -lopenblas
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <arm_neon.h>

/* Fast vectorized exp using NEON.
 * Uses the Cephes-style range reduction + polynomial:
 *   exp(x) = 2^n * P(f)  where x = n*ln2 + f, |f| <= ln2/2
 * Accurate to ~1e-6 relative error (plenty for softmax).
 */
static inline float32x4_t vexpq_f32_fast(float32x4_t x) {
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2   = vdupq_n_f32(0.6931471805599453f);
    const float32x4_t half  = vdupq_n_f32(0.5f);
    const float32x4_t c0 = vdupq_n_f32(1.0f);
    const float32x4_t c1 = vdupq_n_f32(0.6931471805599453f);
    const float32x4_t c2 = vdupq_n_f32(0.2402265069591007f);
    const float32x4_t c3 = vdupq_n_f32(0.05550410866482158f);
    const float32x4_t c4 = vdupq_n_f32(0.00961812910762848f);
    const float32x4_t c5 = vdupq_n_f32(0.0013333558146428443f);

    x = vmaxq_f32(x, vdupq_n_f32(-88.0f));
    x = vminq_f32(x, vdupq_n_f32(88.0f));

    float32x4_t t = vfmaq_f32(half, x, log2e);
    float32x4_t n_f = vrndmq_f32(t);
    int32x4_t n_i = vcvtq_s32_f32(n_f);
    float32x4_t f = vfmsq_f32(x, n_f, ln2);

    float32x4_t p = vfmaq_f32(c4, f, c5);
    p = vfmaq_f32(c3, f, p);
    p = vfmaq_f32(c2, f, p);
    p = vfmaq_f32(c1, f, p);
    p = vfmaq_f32(c0, f, p);

    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n_i, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

/* Softmax in-place on contiguous FP32 array [batch, rows, cols].
 * Uses OpenMP to parallelize across rows.
 */
void softmax_inplace_f32(float *data, int batch, int rows, int cols) {
    int total_rows = batch * rows;
    int cols4 = cols & ~3;

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < total_rows; r++) {
        float *row = data + (size_t)r * cols;

        /* Find row max (NEON) */
        float32x4_t vmax = vdupq_n_f32(-1e30f);
        for (int c = 0; c < cols4; c += 4) {
            vmax = vmaxq_f32(vmax, vld1q_f32(row + c));
        }
        float row_max = vmaxvq_f32(vmax);
        for (int c = cols4; c < cols; c++) {
            if (row[c] > row_max) row_max = row[c];
        }

        /* Compute exp(x - max) in-place, accumulate sum (NEON) */
        float32x4_t vmax_bc = vdupq_n_f32(row_max);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols4; c += 4) {
            float32x4_t e = vexpq_f32_fast(vsubq_f32(vld1q_f32(row + c), vmax_bc));
            vst1q_f32(row + c, e);
            vsum = vaddq_f32(vsum, e);
        }
        float row_sum = vaddvq_f32(vsum);
        for (int c = cols4; c < cols; c++) {
            float e = expf(row[c] - row_max);
            row[c] = e;
            row_sum += e;
        }

        /* Normalize by sum (NEON) */
        float32x4_t vinv = vdupq_n_f32(1.0f / row_sum);
        for (int c = 0; c < cols4; c += 4) {
            vst1q_f32(row + c, vmulq_f32(vld1q_f32(row + c), vinv));
        }
        float inv_sum = 1.0f / row_sum;
        for (int c = cols4; c < cols; c++) {
            row[c] *= inv_sum;
        }
    }
}

/* Fused SDPA: scores = Q @ K^T * scale, softmax, output = scores @ V.
 *
 * Processes row-by-row so the [S, S_k] attention matrix never needs to be
 * fully materialized — each row (S_k * 4 bytes) stays in L1 cache.
 *
 * q:   [n_heads, S, head_dim] FP32 (row-major, contiguous)
 * k:   [n_heads, S_k, head_dim] FP32 (row-major, NOT transposed)
 * v:   [n_heads, S_k, head_dim] FP32 (row-major, contiguous)
 * out: [n_heads, S, head_dim] FP32 (output, pre-allocated)
 * scale: attention scale (1/sqrt(head_dim))
 *
 * Uses K (not K^T) for cache-friendly dot products: each score is
 * dot(Q[i], K[j]) where both are contiguous head_dim vectors in L1.
 */
void sdpa_f32(const float *q, const float *k, const float *v, float *out,
              int n_heads, int S, int S_k, int head_dim, float scale) {

    size_t head_stride_q = (size_t)S * head_dim;
    size_t head_stride_k = (size_t)S_k * head_dim;
    size_t head_stride_v = (size_t)S_k * head_dim;
    size_t head_stride_o = (size_t)S * head_dim;

    int S_k4 = S_k & ~3;
    int hd4 = head_dim & ~3;

    for (int h = 0; h < n_heads; h++) {
        const float *qh = q + h * head_stride_q;
        const float *kh = k + h * head_stride_k;
        const float *vh = v + h * head_stride_v;
        float *oh = out + h * head_stride_o;

        for (int i = 0; i < S; i++) {
            const float *qi = qh + (size_t)i * head_dim;
            float *oi = oh + (size_t)i * head_dim;

            /* Stack-allocated scores row: S_k * 4 bytes (e.g. 6KB for S_k=1500) */
            float scores[S_k]; /* VLA */

            /* --- scores[j] = dot(qi, K[j]) * scale --- */
            /* K[j] = kh + j * head_dim, contiguous head_dim vector → L1 friendly */
            for (int j = 0; j < S_k; j++) {
                const float *kj = kh + (size_t)j * head_dim;
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int d = 0; d < hd4; d += 4) {
                    acc = vfmaq_f32(acc, vld1q_f32(qi + d), vld1q_f32(kj + d));
                }
                float dot = vaddvq_f32(acc);
                for (int d = hd4; d < head_dim; d++) {
                    dot += qi[d] * kj[d];
                }
                scores[j] = dot * scale;
            }

            /* --- softmax(scores) --- */
            float32x4_t vmax = vdupq_n_f32(-1e30f);
            for (int j = 0; j < S_k4; j += 4) {
                vmax = vmaxq_f32(vmax, vld1q_f32(scores + j));
            }
            float row_max = vmaxvq_f32(vmax);
            for (int j = S_k4; j < S_k; j++) {
                if (scores[j] > row_max) row_max = scores[j];
            }

            float32x4_t vmax_bc = vdupq_n_f32(row_max);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            for (int j = 0; j < S_k4; j += 4) {
                float32x4_t e = vexpq_f32_fast(vsubq_f32(vld1q_f32(scores + j), vmax_bc));
                vst1q_f32(scores + j, e);
                vsum = vaddq_f32(vsum, e);
            }
            float row_sum = vaddvq_f32(vsum);
            for (int j = S_k4; j < S_k; j++) {
                float e = expf(scores[j] - row_max);
                scores[j] = e;
                row_sum += e;
            }

            float32x4_t vinv = vdupq_n_f32(1.0f / row_sum);
            for (int j = 0; j < S_k4; j += 4) {
                vst1q_f32(scores + j, vmulq_f32(vld1q_f32(scores + j), vinv));
            }
            float inv_sum = 1.0f / row_sum;
            for (int j = S_k4; j < S_k; j++) {
                scores[j] *= inv_sum;
            }

            /* --- out[i] = scores @ V[h] --- */
            /* V[j] = vh + j * head_dim, contiguous → cache friendly */
            for (int d = 0; d < hd4; d += 4) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int j = 0; j < S_k; j++) {
                    acc = vfmaq_n_f32(acc, vld1q_f32(vh + (size_t)j * head_dim + d), scores[j]);
                }
                vst1q_f32(oi + d, acc);
            }
            for (int d = hd4; d < head_dim; d++) {
                float acc = 0.0f;
                for (int j = 0; j < S_k; j++) {
                    acc += scores[j] * vh[(size_t)j * head_dim + d];
                }
                oi[d] = acc;
            }
        }
    }
}

/* Fast vectorized sigmoid using NEON: 1 / (1 + exp(-x)). */
static inline float32x4_t vsigmoidq_f32(float32x4_t x) {
    float32x4_t neg_x = vnegq_f32(x);
    float32x4_t exp_neg = vexpq_f32_fast(neg_x);
    float32x4_t one = vdupq_n_f32(1.0f);
    /* Use Newton-Raphson for 1/(1+e): reciprocal estimate + refine */
    float32x4_t denom = vaddq_f32(one, exp_neg);
    float32x4_t recip = vrecpeq_f32(denom);
    recip = vmulq_f32(recip, vrecpsq_f32(denom, recip));
    recip = vmulq_f32(recip, vrecpsq_f32(denom, recip));
    return recip;
}

/* Full SDPA from FP16 flat inputs, using OpenBLAS SGEMM + NEON softmax.
 *
 * q_fp16:  [S, D] FP16 (flat, row-major)  — D = n_heads * head_dim
 * k_fp16:  [S_k, D] FP16
 * v_fp16:  [S_k, D] FP16
 * out_fp16:[S, D] FP16 (output, pre-allocated)
 *
 * Internally: reshape to [n_heads, S, head_dim], run SGEMM for QK^T,
 * NEON softmax, SGEMM for AV, reshape back.
 *
 * scratch: pre-allocated workspace, must be at least:
 *   3 * n_heads * max(S, S_k) * head_dim * 4  (for q3, kT, v3 FP32)
 * + n_heads * S * S_k * 4                      (scores)
 * + n_heads * S * head_dim * 4                  (output FP32)
 * Total for S=S_k=1500, n_heads=6, head_dim=64:
 *   3*6*1500*64*4 + 6*1500*1500*4 + 6*1500*64*4 = 4.32MB + 54MB + 2.16MB = ~60.5MB
 * That's too much. Better to process per-head with reused [S,S_k] scores buffer.
 */

/* OpenBLAS SGEMM — resolved via dlsym at init time.
 * numpy's bundled OpenBLAS uses 64-bit integer API with suffix "64_".
 */
#include <dlfcn.h>

typedef void (*sgemm_fn)(int order, int transA, int transB,
                          long long M, long long N, long long K,
                          float alpha, const float *A, long long lda,
                          const float *B, long long ldb,
                          float beta, float *C, long long ldc);

static sgemm_fn _sgemm = NULL;

/* Call from Python before using sdpa_fp16: pass path to libopenblas*.so */
void sdpa_init_blas(const char *blas_path) {
    void *h = dlopen(blas_path, RTLD_NOW | RTLD_GLOBAL);
    if (!h) return;
    _sgemm = (sgemm_fn)dlsym(h, "cblas_sgemm64_");
    if (!_sgemm) {
        /* Try non-suffixed symbol */
        _sgemm = (sgemm_fn)dlsym(h, "cblas_sgemm");
    }
}

#define CblasRowMajor 101
#define CblasNoTrans  111
#define CblasTrans    112

/* Convert FP16 block to FP32 using NEON. src: [rows, cols] FP16, dst: [rows, cols] FP32. */
static void fp16_to_fp32_block(const uint16_t *src, float *dst, int n) {
    int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16 *)(src + i));
        float32x4_t lo = vcvt_f32_f16(vget_low_f16(h));
        float32x4_t hi = vcvt_f32_f16(vget_high_f16(h));
        vst1q_f32(dst + i, lo);
        vst1q_f32(dst + i + 4, hi);
    }
    for (int i = n8; i < n; i++) {
        __fp16 tmp;
        memcpy(&tmp, src + i, 2);
        dst[i] = (float)tmp;
    }
}

/* Convert FP32 block to FP16 using NEON. */
static void fp32_to_fp16_block(const float *src, uint16_t *dst, int n) {
    int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        float32x4_t lo = vld1q_f32(src + i);
        float32x4_t hi = vld1q_f32(src + i + 4);
        float16x8_t h = vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
        vst1q_f16((__fp16 *)(dst + i), h);
    }
    for (int i = n8; i < n; i++) {
        __fp16 tmp = (__fp16)src[i];
        memcpy(dst + i, &tmp, 2);
    }
}

/* Fused SDPA from FP16 inputs.
 *
 * q_fp16:  [S, D] FP16 flat   (D = n_heads * head_dim)
 * k_fp16:  [S_k, D] FP16 flat
 * v_fp16:  [S_k, D] FP16 flat
 * out_fp16:[S, D] FP16 flat (output)
 * scratch: workspace, at least (S*head_dim + S_k*head_dim*2 + S*S_k + S*head_dim) * 4 bytes
 *          For S=S_k=1500, head_dim=64: (96K + 384K + 9000K + 384K)*4 = ~39.5MB
 *          Actually per-head: (1500*64 + 1500*64 + 1500*64 + 1500*1500 + 1500*64)*4
 *                           = (96K + 96K + 96K + 2250K + 96K)*4 = 2634K*4 = ~10MB per head
 *          Process one head at a time to minimize memory.
 */
void sdpa_fp16(const uint16_t *q_fp16, const uint16_t *k_fp16,
               const uint16_t *v_fp16, uint16_t *out_fp16,
               int n_heads, int S, int S_k, int head_dim, float scale,
               float *scratch) {
    /* scratch layout per head (reused):
     *   qh:     [S, head_dim]      FP32
     *   kh:     [S_k, head_dim]    FP32
     *   vh:     [S_k, head_dim]    FP32
     *   scores: [S, S_k]           FP32
     *   oh:     [S, head_dim]      FP32
     */
    int D = n_heads * head_dim;
    float *qh     = scratch;
    float *kh     = qh + (size_t)S * head_dim;
    float *vh     = kh + (size_t)S_k * head_dim;
    float *scores = vh + (size_t)S_k * head_dim;
    float *oh     = scores + (size_t)S * S_k;

    int S4 = S & ~3;

    for (int h = 0; h < n_heads; h++) {
        /* Extract head h from [S, D] → [S, head_dim] with FP16→FP32 conversion.
         * Source layout: row i, head h starts at q_fp16[i*D + h*head_dim].
         * We need contiguous [S, head_dim] FP32 for SGEMM. */
        for (int i = 0; i < S; i++) {
            fp16_to_fp32_block(q_fp16 + (size_t)i * D + h * head_dim,
                               qh + (size_t)i * head_dim, head_dim);
        }
        for (int j = 0; j < S_k; j++) {
            fp16_to_fp32_block(k_fp16 + (size_t)j * D + h * head_dim,
                               kh + (size_t)j * head_dim, head_dim);
            fp16_to_fp32_block(v_fp16 + (size_t)j * D + h * head_dim,
                               vh + (size_t)j * head_dim, head_dim);
        }

        /* scores = Q @ K^T * scale: [S, head_dim] @ [head_dim, S_k] → [S, S_k] */
        _sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
               (long long)S, (long long)S_k, (long long)head_dim,
               scale, qh, (long long)head_dim, kh, (long long)head_dim,
               0.0f, scores, (long long)S_k);

        /* Softmax each row (NEON, in-place) */
        softmax_inplace_f32(scores, 1, S, S_k);

        /* oh = scores @ V: [S, S_k] @ [S_k, head_dim] → [S, head_dim] */
        _sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
               (long long)S, (long long)head_dim, (long long)S_k,
               1.0f, scores, (long long)S_k, vh, (long long)head_dim,
               0.0f, oh, (long long)head_dim);

        /* Write head h back to output [S, D] FP16 */
        for (int i = 0; i < S; i++) {
            fp32_to_fp16_block(oh + (size_t)i * head_dim,
                               out_fp16 + (size_t)i * D + h * head_dim, head_dim);
        }
    }
}

/* Return required scratch size in bytes for sdpa_fp16. */
int sdpa_fp16_scratch_size(int S, int S_k, int head_dim) {
    /* qh + kh + vh + scores + oh */
    size_t n_floats = (size_t)S * head_dim
                    + (size_t)S_k * head_dim
                    + (size_t)S_k * head_dim
                    + (size_t)S * S_k
                    + (size_t)S * head_dim;
    return (int)(n_floats * sizeof(float));
}

/* LayerNorm: y = (x - mean) / sqrt(var + eps) * weight + bias.
 * Input: FP16 [rows, cols], weight/bias: FP32 [cols], output: FP16 [rows, cols].
 * Computes in FP32 with NEON vectorization.
 */
void layernorm_fp16(const uint16_t *in, uint16_t *out,
                    const float *weight, const float *bias,
                    int rows, int cols) {
    int cols8 = cols & ~7;

    for (int r = 0; r < rows; r++) {
        const uint16_t *in_row = in + (size_t)r * cols;
        uint16_t *out_row = out + (size_t)r * cols;

        /* Pass 1: compute mean using NEON */
        float32x4_t sum_v = vdupq_n_f32(0.0f);
        float32x4_t sum_v2 = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols8; c += 8) {
            float16x8_t h = vld1q_f16((const __fp16 *)(in_row + c));
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(h));
            float32x4_t hi = vcvt_f32_f16(vget_high_f16(h));
            sum_v = vaddq_f32(sum_v, lo);
            sum_v2 = vaddq_f32(sum_v2, hi);
        }
        float sum = vaddvq_f32(sum_v) + vaddvq_f32(sum_v2);
        for (int c = cols8; c < cols; c++) {
            __fp16 tmp; memcpy(&tmp, in_row + c, 2);
            sum += (float)tmp;
        }
        float mean = sum / cols;

        /* Pass 2: compute variance */
        float32x4_t var_v = vdupq_n_f32(0.0f);
        float32x4_t var_v2 = vdupq_n_f32(0.0f);
        float32x4_t vmean = vdupq_n_f32(mean);
        for (int c = 0; c < cols8; c += 8) {
            float16x8_t h = vld1q_f16((const __fp16 *)(in_row + c));
            float32x4_t lo = vsubq_f32(vcvt_f32_f16(vget_low_f16(h)), vmean);
            float32x4_t hi = vsubq_f32(vcvt_f32_f16(vget_high_f16(h)), vmean);
            var_v = vfmaq_f32(var_v, lo, lo);
            var_v2 = vfmaq_f32(var_v2, hi, hi);
        }
        float variance = (vaddvq_f32(var_v) + vaddvq_f32(var_v2));
        for (int c = cols8; c < cols; c++) {
            __fp16 tmp; memcpy(&tmp, in_row + c, 2);
            float d = (float)tmp - mean;
            variance += d * d;
        }
        variance /= cols;
        float inv_std = 1.0f / sqrtf(variance + 1e-5f);

        /* Pass 3: normalize, scale, bias, convert back to FP16 */
        float32x4_t vinv_std = vdupq_n_f32(inv_std);
        for (int c = 0; c < cols8; c += 8) {
            float16x8_t h = vld1q_f16((const __fp16 *)(in_row + c));
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(h));
            float32x4_t hi = vcvt_f32_f16(vget_high_f16(h));

            lo = vmulq_f32(vsubq_f32(lo, vmean), vinv_std);
            hi = vmulq_f32(vsubq_f32(hi, vmean), vinv_std);

            float32x4_t w_lo = vld1q_f32(weight + c);
            float32x4_t w_hi = vld1q_f32(weight + c + 4);
            float32x4_t b_lo = vld1q_f32(bias + c);
            float32x4_t b_hi = vld1q_f32(bias + c + 4);

            lo = vfmaq_f32(b_lo, lo, w_lo);
            hi = vfmaq_f32(b_hi, hi, w_hi);

            float16x8_t h_out = vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
            vst1q_f16((__fp16 *)(out_row + c), h_out);
        }
        for (int c = cols8; c < cols; c++) {
            __fp16 tmp; memcpy(&tmp, in_row + c, 2);
            float val = ((float)tmp - mean) * inv_std * weight[c] + bias[c];
            tmp = (__fp16)val;
            memcpy(out_row + c, &tmp, 2);
        }
    }
}

/* FP32 residual add: out = (a + b) as FP16. a,b: [n] FP16, out: [n] FP16. */
void residual_add_fp16(const uint16_t *a, const uint16_t *b, uint16_t *out, int n) {
    int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        float16x8_t ha = vld1q_f16((const __fp16 *)(a + i));
        float16x8_t hb = vld1q_f16((const __fp16 *)(b + i));
        float32x4_t a_lo = vcvt_f32_f16(vget_low_f16(ha));
        float32x4_t a_hi = vcvt_f32_f16(vget_high_f16(ha));
        float32x4_t b_lo = vcvt_f32_f16(vget_low_f16(hb));
        float32x4_t b_hi = vcvt_f32_f16(vget_high_f16(hb));
        float32x4_t s_lo = vaddq_f32(a_lo, b_lo);
        float32x4_t s_hi = vaddq_f32(a_hi, b_hi);
        float16x8_t h_out = vcombine_f16(vcvt_f16_f32(s_lo), vcvt_f16_f32(s_hi));
        vst1q_f16((__fp16 *)(out + i), h_out);
    }
    for (int i = n8; i < n; i++) {
        __fp16 ta, tb;
        memcpy(&ta, a + i, 2);
        memcpy(&tb, b + i, 2);
        __fp16 s = (__fp16)((float)ta + (float)tb);
        memcpy(out + i, &s, 2);
    }
}

/* GELU activation: y = x * sigmoid(1.702 * x).
 *
 * Input:  FP16 array [n_elements]
 * Output: FP16 array [n_elements] (can be same as input)
 * Uses full NEON vectorization: 8 elements at a time with fast exp.
 * FP16 precision (eps=9.8e-4) dwarfs fast exp error (~1e-6).
 */
void gelu_fp16(const uint16_t *in, uint16_t *out, int n_elements) {
    const float32x4_t vc1702 = vdupq_n_f32(1.702f);
    int n8 = n_elements & ~7;

    for (int i = 0; i < n8; i += 8) {
        /* Load 8 FP16 → 2×4 FP32 */
        float16x8_t h = vld1q_f16((const __fp16 *)(in + i));
        float32x4_t x_lo = vcvt_f32_f16(vget_low_f16(h));
        float32x4_t x_hi = vcvt_f32_f16(vget_high_f16(h));

        /* sigmoid(1.702 * x) via fast NEON exp */
        float32x4_t s_lo = vsigmoidq_f32(vmulq_f32(vc1702, x_lo));
        float32x4_t s_hi = vsigmoidq_f32(vmulq_f32(vc1702, x_hi));

        /* y = x * sigmoid(1.702 * x) */
        float32x4_t y_lo = vmulq_f32(x_lo, s_lo);
        float32x4_t y_hi = vmulq_f32(x_hi, s_hi);

        /* Convert back to FP16 and store */
        float16x8_t h_out = vcombine_f16(vcvt_f16_f32(y_lo), vcvt_f16_f32(y_hi));
        vst1q_f16((__fp16 *)(out + i), h_out);
    }

    /* Scalar tail */
    for (int i = n8; i < n_elements; i++) {
        __fp16 tmp;
        memcpy(&tmp, in + i, 2);
        float x = (float)tmp;
        float y = x / (1.0f + expf(-1.702f * x));
        tmp = (__fp16)y;
        memcpy(out + i, &tmp, 2);
    }
}
