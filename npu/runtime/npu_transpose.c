/* SPDX-License-Identifier: GPL-3.0-or-later
 * NEON-accelerated scatter/gather for RK3588 NPU tiled layouts.
 *
 * Functions exposed via ctypes:
 *   npu_gather_spatial  — [G, H, W, 8] → [H, W, G*8]          (FP16)
 *   npu_scatter_spatial — [H, W, C] → [G, H, W, 8]            (FP16)
 *   npu_scatter_feature — [M, K] → [G, Mp, 8]                 (FP16)
 *   npu_gather_conv_output — [G, M_pad, 8] → [M, N]           (FP16)
 *   npu_pack_weights_fp16  — [K, N] → tiled [N_al/16, K_al/32, 16, 32] (FP16)
 *   npu_scatter_feature_int8 — [M, K] → [G, Mp, 16]           (INT8, C2=16)
 *   npu_gather_feature_int32 — [G, Mp, 4] → [M, N]            (INT32, C2=4)
 *   npu_sdpa_pack_k_all — fused K slice+scale+tile for all groups (FP16)
 *   npu_sdpa_pack_v_all — fused V slice+tile for all groups     (FP16)
 *   npu_sdpa_slice_q_all — fused Q slice+scatter for all groups (FP16)
 *
 * Compile:  gcc -O2 -march=armv8-a+fp16 -shared -fPIC -o libnpu_transpose.so npu_transpose.c
 */

#include <stdint.h>
#include <string.h>
#include <arm_neon.h>

/* Gather spatial: NPU [G, H, W, 8] → CPU [H, W, G*8]
 *
 * HW-outer loop for best cache behaviour (NPU data is [G, H, W, 8],
 * and output is [H, W, G*8] which we write linearly per (h,w) position).
 */
void npu_gather_spatial(const uint16_t *src, uint16_t *dst,
                        int G, int H, int W)
{
    const int HW8 = H * W * 8;
    const int G8 = G * 8;

    for (int h = 0; h < H; h++) {
        for (int w = 0; w < W; w++) {
            uint16_t *out = dst + (h * W + w) * G8;
            for (int g = 0; g < G; g++) {
                const uint16_t *in = src + g * HW8 + (h * W + w) * 8;
                vst1q_u16(out + g * 8, vld1q_u16(in));
            }
        }
    }
}

/* Scatter spatial: CPU [H, W, C] → NPU [G, H, W, 8]
 *
 * G-outer loop for sequential writes to NPU buffer.
 * Zero-pads the last group if C is not a multiple of 8.
 */
void npu_scatter_spatial(const uint16_t *src, uint16_t *dst,
                         int C, int H, int W, int G)
{
    const int HW8 = H * W * 8;
    const int full_groups = C / 8;

    for (int g = 0; g < G; g++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                uint16_t *out = dst + g * HW8 + (h * W + w) * 8;
                if (g < full_groups) {
                    const uint16_t *in = src + (h * W + w) * C + g * 8;
                    vst1q_u16(out, vld1q_u16(in));
                } else if (g == full_groups && C % 8 != 0) {
                    /* Partial last group: copy remaining, zero-pad */
                    uint16_t tmp[8] = {0};
                    int rem = C - g * 8;
                    const uint16_t *in = src + (h * W + w) * C + g * 8;
                    memcpy(tmp, in, rem * sizeof(uint16_t));
                    vst1q_u16(out, vld1q_u16(tmp));
                } else {
                    /* Pure padding group: all zeros */
                    vst1q_u16(out, vdupq_n_u16(0));
                }
            }
        }
    }
}

/* Scatter feature: CPU [M, K] → NPU [G, Mp, 8]
 *
 * Zero-pads both K→G*8 (partial last group) and M→Mp (row padding).
 * G-outer loop writes each group's slab sequentially.
 */
void npu_scatter_feature(const uint16_t *src, uint16_t *dst,
                          int M, int K, int G, int Mp)
{
    const int Mp8 = Mp * 8;
    memset(dst, 0, (size_t)G * Mp8 * sizeof(uint16_t));
    for (int m = 0; m < M; m++) {
        const uint16_t *row = src + m * K;
        int k = 0;
        for (int g = 0; g < G; g++) {
            uint16_t *out = dst + g * Mp8 + m * 8;
            int remaining = K - k;
            if (remaining >= 8) {
                vst1q_u16(out, vld1q_u16(row + k));
            } else if (remaining > 0) {
                uint16_t tmp[8] = {0};
                memcpy(tmp, row + k, remaining * sizeof(uint16_t));
                vst1q_u16(out, vld1q_u16(tmp));
            }
            /* else: padding group, already zeroed by memset */
            k += 8;
        }
    }
}

/* Scatter feature INT8: CPU [M, K] int8 → NPU [G, Mp, 16] int8
 *
 * Same structure as npu_scatter_feature but for int8 with C2=16.
 * Each NEON load/store handles 16 bytes (128 bits = 16 × int8).
 */
void npu_scatter_feature_int8(const int8_t *src, int8_t *dst,
                               int M, int K, int G, int Mp)
{
    const int Mp16 = Mp * 16;
    memset(dst, 0, (size_t)G * Mp16 * sizeof(int8_t));
    for (int m = 0; m < M; m++) {
        const int8_t *row = src + m * K;
        int k = 0;
        for (int g = 0; g < G; g++) {
            int8_t *out = dst + g * Mp16 + m * 16;
            int remaining = K - k;
            if (remaining >= 16) {
                vst1q_s8(out, vld1q_s8(row + k));
            } else if (remaining > 0) {
                int8_t tmp[16] = {0};
                memcpy(tmp, row + k, remaining * sizeof(int8_t));
                vst1q_s8(out, vld1q_s8(tmp));
            }
            /* else: padding group, already zeroed by memset */
            k += 16;
        }
    }
}

/* Gather feature INT32: NPU [G, Mp, 4] int32 → CPU [M, N] int32
 *
 * Each NEON load/store handles 4 int32 (128 bits = 4 × 32-bit).
 * G = N_al / 4.
 */
void npu_gather_feature_int32(const int32_t *src, int32_t *dst,
                               int M, int N, int N_al, int Mp)
{
    const int G = N_al / 4;
    const int Mp4 = Mp * 4;

    for (int m = 0; m < M; m++) {
        int32_t *out = dst + m * N;
        int n_remaining = N;
        for (int g = 0; g < G && n_remaining > 0; g++) {
            const int32_t *in = src + g * Mp4 + m * 4;
            if (n_remaining >= 4) {
                vst1q_s32(out + g * 4, vld1q_s32(in));
                n_remaining -= 4;
            } else {
                /* Partial last group: copy only N mod 4 elements */
                int32_t tmp[4];
                vst1q_s32(tmp, vld1q_s32(in));
                memcpy(out + g * 4, tmp, n_remaining * sizeof(int32_t));
                n_remaining = 0;
            }
        }
    }
}

/* Pack FP16 weights: [K, N] → tiled [N_al/16, K_al/32, 16, 32]
 *
 * Transposes each 32×16 source sub-tile to 16×32 output tile using
 * NEON 4×4 sub-block transposes.  K_al = align_up(K,32), N_al = align_up(N,16).
 */
void npu_pack_weights_fp16(const uint16_t *src, uint16_t *dst,
                            int K, int N, int K_al, int N_al)
{
    const int KB = K_al / 32;
    const int NB = N_al / 16;

    memset(dst, 0, (size_t)K_al * N_al * sizeof(uint16_t));

    for (int nb = 0; nb < NB; nb++) {
        for (int kb = 0; kb < KB; kb++) {
            /* Load 32×16 sub-tile from source into L1-resident local buffer */
            uint16_t buf[32 * 16];
            memset(buf, 0, sizeof(buf));

            int k_start = kb * 32;
            int k_lim = k_start + 32;
            if (k_lim > K) k_lim = K;
            int n_start = nb * 16;
            int n_lim = n_start + 16;
            if (n_lim > N) n_lim = N;
            int n_cnt = n_lim - n_start;

            for (int k = k_start; k < k_lim; k++) {
                memcpy(&buf[(k - k_start) * 16],
                       src + (size_t)k * N + n_start,
                       n_cnt * sizeof(uint16_t));
            }

            /* Transpose 32×16 → 16×32 using NEON 4×4 sub-block transposes */
            uint16_t *tile = dst + ((size_t)nb * KB + kb) * 512;

            for (int bj = 0; bj < 4; bj++) {       /* 16/4 column blocks */
                for (int bi = 0; bi < 8; bi++) {    /* 32/4 row blocks */
                    uint16x4_t r0 = vld1_u16(&buf[(bi*4+0) * 16 + bj*4]);
                    uint16x4_t r1 = vld1_u16(&buf[(bi*4+1) * 16 + bj*4]);
                    uint16x4_t r2 = vld1_u16(&buf[(bi*4+2) * 16 + bj*4]);
                    uint16x4_t r3 = vld1_u16(&buf[(bi*4+3) * 16 + bj*4]);

                    uint16x4x2_t t01 = vtrn_u16(r0, r1);
                    uint16x4x2_t t23 = vtrn_u16(r2, r3);

                    uint32x2x2_t u02 = vtrn_u32(
                        vreinterpret_u32_u16(t01.val[0]),
                        vreinterpret_u32_u16(t23.val[0]));
                    uint32x2x2_t u13 = vtrn_u32(
                        vreinterpret_u32_u16(t01.val[1]),
                        vreinterpret_u32_u16(t23.val[1]));

                    vst1_u16(&tile[(bj*4+0) * 32 + bi*4],
                             vreinterpret_u16_u32(u02.val[0]));
                    vst1_u16(&tile[(bj*4+1) * 32 + bi*4],
                             vreinterpret_u16_u32(u13.val[0]));
                    vst1_u16(&tile[(bj*4+2) * 32 + bi*4],
                             vreinterpret_u16_u32(u02.val[1]));
                    vst1_u16(&tile[(bj*4+3) * 32 + bi*4],
                             vreinterpret_u16_u32(u13.val[1]));
                }
            }
        }
    }
}

/* -------------------------------------------------------------------- *
 * Fused SDPA K weight packing for all KV head groups.                  *
 *                                                                      *
 * Source: [S_k, kv_H * D] fp16 (row-major, row stride = kv_H * D)     *
 * For each group g: slice columns [g*D, (g+1)*D], apply attention      *
 * scale, and tile as a TRANSPOSED weight [K=D, N=S_k].                 *
 *                                                                      *
 * Tile layout: [N_al/16, K_al/32, 16, 32]                             *
 *   K_al = align_up(D, 32), N_al = align_up(S_k, 16)                 *
 *                                                                      *
 * Key insight: the tile transpose is IMPLICIT.  Standard tiling reads  *
 * weight[k, n] and transposes 32x16 → 16x32.  But our weight is       *
 * K_T[d, s] = src[s, g*D + d], so reading src rows directly into the  *
 * tile rows (without the 32x16→16x32 transpose) produces the correct  *
 * tiled layout for the transposed weight.                              *
 *                                                                      *
 * tile[j][i] = src[nb*16 + j, g*D + kb*32 + i] * scale                *
 *                                                                      *
 * Each tile row is a contiguous read from one source row — excellent   *
 * cache behaviour, no intermediate buffers, no fp32 conversion.        *
 * -------------------------------------------------------------------- */
void npu_sdpa_pack_k_all(const uint16_t *src,
                          uint16_t *dst_base,
                          const int64_t *dst_byte_offsets,
                          int S_k, int D, int kv_num_heads,
                          float scale,
                          int K_al, int N_al)
{
    const int KB = K_al / 32;
    const int NB = N_al / 16;
    const int stride = kv_num_heads * D;  /* source row stride (elements) */
    const int tile_elems = 16 * 32;       /* 512 elements per tile */
    const size_t tile_bytes = (size_t)K_al * N_al * sizeof(uint16_t);

    /* Scale as fp32 for conversion path */
    const float32x4_t vscale = vdupq_n_f32(scale);

    for (int g = 0; g < kv_num_heads; g++) {
        uint16_t *gdst = (uint16_t *)((char *)dst_base + dst_byte_offsets[g]);
        const int col_base = g * D;

        memset(gdst, 0, tile_bytes);

        for (int nb = 0; nb < NB; nb++) {
            for (int kb = 0; kb < KB; kb++) {
                uint16_t *tile = gdst + ((size_t)nb * KB + kb) * tile_elems;
                const int s_start = nb * 16;
                const int d_start = col_base + kb * 32;
                const int s_lim = (s_start + 16 > S_k) ? S_k : s_start + 16;
                int d_avail = D - kb * 32;
                if (d_avail <= 0) continue;
                const int d_cnt = (d_avail > 32) ? 32 : d_avail;

                for (int j = s_start; j < s_lim; j++) {
                    const uint16_t *row = src + (size_t)j * stride + d_start;
                    uint16_t *out = tile + (j - s_start) * 32;
                    int i = 0;

                    /* NEON: load fp16, widen to fp32, multiply, narrow back */
                    for (; i + 4 <= d_cnt; i += 4) {
                        float16x4_t h4 = vld1_f16((const __fp16 *)(row + i));
                        float32x4_t f4 = vcvt_f32_f16(h4);
                        f4 = vmulq_f32(f4, vscale);
                        vst1_f16((__fp16 *)(out + i), vcvt_f16_f32(f4));
                    }
                    /* Scalar tail */
                    for (; i < d_cnt; i++) {
                        float val = (float)(*(const __fp16 *)(row + i));
                        val *= scale;
                        *((__fp16 *)(out + i)) = (__fp16)val;
                    }
                }
            }
        }
    }
}


/* -------------------------------------------------------------------- *
 * Fused SDPA V weight packing for all KV head groups.                  *
 *                                                                      *
 * Source: [S_k, kv_H * D] fp16                                         *
 * For each group g: slice columns [g*D, (g+1)*D], tile as weight       *
 * [K=S_k, N=D] using standard 32x16 → 16x32 tile transpose.           *
 *                                                                      *
 * K_al = align_up(S_k, 32), N_al = align_up(D, 16)                   *
 * -------------------------------------------------------------------- */
void npu_sdpa_pack_v_all(const uint16_t *src,
                          uint16_t *dst_base,
                          const int64_t *dst_byte_offsets,
                          int S_k, int D, int kv_num_heads,
                          int K_al, int N_al)
{
    const int KB = K_al / 32;
    const int NB = N_al / 16;
    const int stride = kv_num_heads * D;  /* source row stride (elements) */
    const int tile_elems = 16 * 32;
    const size_t tile_bytes = (size_t)K_al * N_al * sizeof(uint16_t);

    for (int g = 0; g < kv_num_heads; g++) {
        uint16_t *gdst = (uint16_t *)((char *)dst_base + dst_byte_offsets[g]);
        const int col_base = g * D;

        memset(gdst, 0, tile_bytes);

        for (int nb = 0; nb < NB; nb++) {
            for (int kb = 0; kb < KB; kb++) {
                /* Load 32×16 sub-tile from column-sliced source */
                uint16_t buf[32 * 16];
                memset(buf, 0, sizeof(buf));

                const int k_start = kb * 32;
                int k_lim = k_start + 32;
                if (k_lim > S_k) k_lim = S_k;
                const int n_start_local = nb * 16;
                int n_lim = n_start_local + 16;
                if (n_lim > D) n_lim = D;
                const int n_cnt = n_lim - n_start_local;

                for (int k = k_start; k < k_lim; k++) {
                    const uint16_t *row = src + (size_t)k * stride
                                        + col_base + n_start_local;
                    memcpy(&buf[(k - k_start) * 16], row,
                           n_cnt * sizeof(uint16_t));
                }

                /* Standard 32×16 → 16×32 NEON transpose */
                uint16_t *tile = gdst + ((size_t)nb * KB + kb) * tile_elems;

                for (int bj = 0; bj < 4; bj++) {
                    for (int bi = 0; bi < 8; bi++) {
                        uint16x4_t r0 = vld1_u16(&buf[(bi*4+0)*16 + bj*4]);
                        uint16x4_t r1 = vld1_u16(&buf[(bi*4+1)*16 + bj*4]);
                        uint16x4_t r2 = vld1_u16(&buf[(bi*4+2)*16 + bj*4]);
                        uint16x4_t r3 = vld1_u16(&buf[(bi*4+3)*16 + bj*4]);

                        uint16x4x2_t t01 = vtrn_u16(r0, r1);
                        uint16x4x2_t t23 = vtrn_u16(r2, r3);

                        uint32x2x2_t u02 = vtrn_u32(
                            vreinterpret_u32_u16(t01.val[0]),
                            vreinterpret_u32_u16(t23.val[0]));
                        uint32x2x2_t u13 = vtrn_u32(
                            vreinterpret_u32_u16(t01.val[1]),
                            vreinterpret_u32_u16(t23.val[1]));

                        vst1_u16(&tile[(bj*4+0)*32 + bi*4],
                                 vreinterpret_u16_u32(u02.val[0]));
                        vst1_u16(&tile[(bj*4+1)*32 + bi*4],
                                 vreinterpret_u16_u32(u13.val[0]));
                        vst1_u16(&tile[(bj*4+2)*32 + bi*4],
                                 vreinterpret_u16_u32(u02.val[1]));
                        vst1_u16(&tile[(bj*4+3)*32 + bi*4],
                                 vreinterpret_u16_u32(u13.val[1]));
                    }
                }
            }
        }
    }
}


/* -------------------------------------------------------------------- *
 * Fused SDPA Q slice + scatter for all KV head groups.                 *
 *                                                                      *
 * Source: [S, H * D] fp16                                              *
 * For each group g: slice columns [g*rep*D, (g+1)*rep*D],             *
 * reshape to [S*rep, D], scatter as feature [G, Mp, 8].               *
 *                                                                      *
 * G = align_up(D, 8) / 8,  Mp = pad_m(S * rep)                       *
 * -------------------------------------------------------------------- */
void npu_sdpa_slice_q_all(const uint16_t *src,
                           uint16_t *dst_base,
                           const int64_t *dst_byte_offsets,
                           int S, int D, int num_heads,
                           int kv_num_heads, int rep,
                           int G, int Mp)
{
    const int stride = num_heads * D;         /* source row stride */
    const int M = S * rep;
    const int Mp8 = Mp * 8;

    for (int g = 0; g < kv_num_heads; g++) {
        uint16_t *gdst = (uint16_t *)((char *)dst_base + dst_byte_offsets[g]);

        memset(gdst, 0, (size_t)G * Mp8 * sizeof(uint16_t));

        /* For each (s, r) pair → logical row m = s * rep + r
         * Source column: (g * rep + r) * D + d
         * Output: feature layout [G, Mp, 8] where G groups of 8 channels */
        for (int s = 0; s < S; s++) {
            for (int r = 0; r < rep; r++) {
                int m = s * rep + r;
                int col_start = (g * rep + r) * D;
                const uint16_t *row = src + (size_t)s * stride + col_start;
                int d = 0;
                for (int gg = 0; gg < G; gg++) {
                    uint16_t *out = gdst + gg * Mp8 + m * 8;
                    int remaining = D - d;
                    if (remaining >= 8) {
                        vst1q_u16(out, vld1q_u16(row + d));
                    } else if (remaining > 0) {
                        uint16_t tmp[8] = {0};
                        memcpy(tmp, row + d, remaining * sizeof(uint16_t));
                        vst1q_u16(out, vld1q_u16(tmp));
                    }
                    d += 8;
                }
            }
        }
    }
}


/* Gather conv output: NPU [G, M_pad, 8] → CPU [M, N]
 *
 * Slices M_pad→M and G*8→N.
 */
void npu_gather_conv_output(const uint16_t *src, uint16_t *dst,
                            int G, int M, int N, int M_pad)
{
    const int Mp8 = M_pad * 8;

    for (int m = 0; m < M; m++) {
        uint16_t *out = dst + m * N;
        int n_remaining = N;
        for (int g = 0; g < G && n_remaining > 0; g++) {
            const uint16_t *in = src + g * Mp8 + m * 8;
            if (n_remaining >= 8) {
                vst1q_u16(out + g * 8, vld1q_u16(in));
                n_remaining -= 8;
            } else {
                /* Partial last group: copy only N mod 8 elements */
                uint16_t tmp[8];
                vst1q_u16(tmp, vld1q_u16(in));
                memcpy(out + g * 8, tmp, n_remaining * sizeof(uint16_t));
                n_remaining = 0;
            }
        }
    }
}
