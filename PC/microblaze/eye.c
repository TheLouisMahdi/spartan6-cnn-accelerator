#include <stdint.h>
#include "mb_inputs.h"

/* The largest input and pooled output occupy 3x32x32 and 10x15x15 words. */
static int32_t bank_a[3 * 32 * 32];
static int32_t bank_b[10 * 15 * 15];

static inline int64_t product(int32_t x, int16_t w, int first_layer) {
    /* A normalized pixel times any int16 weight fits in signed 32 bits. */
    if (first_layer) return x * (int32_t)w;
    return (int64_t)x * w;
}

static inline int64_t maximum(int64_t a, int64_t b) {
    return a > b ? a : b;
}

/* Each weight is reused at four adjacent output positions. Pooled layers
   emit one value for the tile. Requantization is monotone, so max first. */
static inline void conv3(const int32_t *src, int32_t *dst, int size, int side,
                         int inputs, int outputs, const int16_t *w, const int64_t *b,
                         int pooled, int first_layer, int shift) {
    int out_size = pooled ? side / 2 : side;
    for (int oc = 0; oc < outputs; ++oc) {
        int64_t initial = b[oc] + (INT64_C(1) << (shift - 1));
        for (int y = 0; y < side; y += 2) {
            for (int x = 0; x < side; x += 2) {
                const int16_t *tap = w + oc * inputs * 9;
                int64_t s00 = initial, s01 = initial, s10 = initial, s11 = initial;
                for (int ic = 0; ic < inputs; ++ic) {
                    const int32_t *row = src + (ic * size + y) * size + x;
                    for (int ky = 0; ky < 3; ++ky, row += size) {
                        for (int kx = 0; kx < 3; ++kx) {
                            int16_t weight = *tap++;
                            s00 += product(row[kx], weight, first_layer);
                            s01 += product(row[kx + 1], weight, first_layer);
                            s10 += product(row[size + kx], weight, first_layer);
                            s11 += product(row[size + kx + 1], weight, first_layer);
                        }
                    }
                }
                if (pooled) {
                    int64_t peak = maximum(maximum(s00, s01), maximum(s10, s11));
                    dst[(y / 2) * out_size + x / 2] = (int32_t)(maximum(peak, 0) >> shift);
                } else {
                    int32_t *out = dst + y * side + x;
                    out[0] = (int32_t)(s00 >> shift);
                    out[1] = (int32_t)(s01 >> shift);
                    out[side] = (int32_t)(s10 >> shift);
                    out[side + 1] = (int32_t)(s11 >> shift);
                }
            }
        }
        dst += out_size * out_size;
    }
}

void infer_eye(const uint8_t *pixels, int32_t *scores) {
    for (int i = 0; i < 3 * 32 * 32; ++i)
        bank_a[i] = 257 * ((int32_t)pixels[i] - 127) + (pixels[i] == 255);

    conv3(bank_a, bank_b, 32, 30, 3, 10, weights, biases, 1, 1, 14);
    /* Floor pooling discards the thirteenth convolution row and column. */
    conv3(bank_b, bank_a, 15, 12, 10, 20, weights + 270, biases + 10, 1, 0, 14);
    conv3(bank_a, bank_b, 6, 4, 20, 50, weights + 2070, biases + 30, 0, 0, 15);

    for (int oc = 0; oc < 2; ++oc) {
        int64_t sums[16];
        for (int p = 0; p < 16; ++p) sums[p] = biases[80 + oc] + (INT64_C(1) << 14);
        for (int ic = 0; ic < 50; ++ic) {
            int16_t weight = weights[11070 + oc * 50 + ic];
            for (int p = 0; p < 16; ++p) sums[p] += (int64_t)bank_b[ic * 16 + p] * weight;
        }
        int64_t peak = sums[0];
        for (int p = 1; p < 16; ++p) peak = maximum(peak, sums[p]);
        scores[1 - oc] = (int32_t)(peak >> 15);  /* Native CLOSED, OPEN to public OPEN, CLOSED. */
    }
}
