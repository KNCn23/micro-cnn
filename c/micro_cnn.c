/* micro-cnn — INT8 CNN inference engine (implementation).
 *
 * The integer recipe (centred int8 inputs, int32 accumulation, gemmlowp
 * fixed-point requantisation with round-to-nearest) is identical to the
 * NumPy reference in microcnn/reference.py, so the two agree bit-for-bit.
 */
#include "micro_cnn.h"
#include "model_data.h"

#include <math.h>   /* roundf, only used by micro_cnn_quantize_input */

#define QMIN (-128)
#define QMAX (127)

/* ----------------------------------------------------------------------- */
/* Fixed-point requantisation (mirrors gemmlowp / TFLite reference)        */
/* ----------------------------------------------------------------------- */
static int32_t sat_round_doubling_high_mul(int32_t a, int32_t b)
{
    /* round(a * b / 2^31), saturating the single INT32_MIN^2 overflow. */
    if (a == INT32_MIN && b == INT32_MIN) {
        return INT32_MAX;
    }
    int64_t ab = (int64_t)a * (int64_t)b;
    int64_t nudge = ab >= 0 ? (1ll << 30) : (1ll - (1ll << 30));
    int64_t result = (ab + nudge) / (1ll << 31);   /* truncates toward zero */
    if (result > INT32_MAX) return INT32_MAX;
    if (result < INT32_MIN) return INT32_MIN;
    return (int32_t)result;
}

static int32_t rounding_divide_by_pot(int32_t x, int exponent)
{
    if (exponent == 0) {
        return x;
    }
    int32_t mask = (1 << exponent) - 1;
    int32_t remainder = x & mask;
    int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

int32_t micro_cnn_requantize(int32_t acc, int32_t m0, int shift, int32_t out_zp)
{
    int left = shift > 0 ? shift : 0;
    int right = shift > 0 ? 0 : -shift;
    int32_t x = left ? (int32_t)((int64_t)acc << left) : acc;
    int32_t high = sat_round_doubling_high_mul(x, m0);
    int32_t out = rounding_divide_by_pot(high, right) + out_zp;
    if (out < QMIN) out = QMIN;
    if (out > QMAX) out = QMAX;
    return out;
}

/* ----------------------------------------------------------------------- */
/* Quantised layers                                                        */
/* ----------------------------------------------------------------------- */

/* Valid (no-pad) conv. in: (ic,h,w), w: (oc,ic,k,k), out: (oc,oh,ow). */
static void conv2d(const int8_t *in, int ic, int h, int w,
                   const int8_t *weights, const int32_t *bias,
                   int oc, int k, int32_t m0, int shift,
                   int in_zp, int out_zp, int8_t *out)
{
    int oh = h - k + 1;
    int ow = w - k + 1;
    for (int o = 0; o < oc; ++o) {
        for (int i = 0; i < oh; ++i) {
            for (int j = 0; j < ow; ++j) {
                int32_t acc = bias[o];
                for (int c = 0; c < ic; ++c) {
                    for (int kh = 0; kh < k; ++kh) {
                        for (int kw = 0; kw < k; ++kw) {
                            int8_t wv = weights[((o * ic + c) * k + kh) * k + kw];
                            int8_t iv = in[(c * h + (i + kh)) * w + (j + kw)];
                            acc += (int32_t)wv * ((int32_t)iv - in_zp);
                        }
                    }
                }
                out[(o * oh + i) * ow + j] =
                    (int8_t)micro_cnn_requantize(acc, m0, shift, out_zp);
            }
        }
    }
}

/* 2x2 stride-2 max pool. in: (c,h,w), out: (c,h/2,w/2). */
static void maxpool2x2(const int8_t *in, int c, int h, int w, int8_t *out)
{
    int oh = h / 2, ow = w / 2;
    for (int ch = 0; ch < c; ++ch) {
        for (int i = 0; i < oh; ++i) {
            for (int j = 0; j < ow; ++j) {
                int hs = i * 2, ws = j * 2;
                int8_t m = in[(ch * h + hs) * w + ws];
                int8_t a = in[(ch * h + hs) * w + (ws + 1)];
                int8_t b = in[(ch * h + (hs + 1)) * w + ws];
                int8_t d = in[(ch * h + (hs + 1)) * w + (ws + 1)];
                if (a > m) m = a;
                if (b > m) m = b;
                if (d > m) m = d;
                out[(ch * oh + i) * ow + j] = m;
            }
        }
    }
}

/* Fully connected. in: (in_f), w: (in_f, out_f), out: (out_f). */
static void dense(const int8_t *in, int in_f,
                  const int8_t *weights, const int32_t *bias,
                  int out_f, int32_t m0, int shift,
                  int in_zp, int out_zp, int8_t *out)
{
    for (int o = 0; o < out_f; ++o) {
        int32_t acc = bias[o];
        for (int i = 0; i < in_f; ++i) {
            acc += (int32_t)weights[i * out_f + o] * ((int32_t)in[i] - in_zp);
        }
        out[o] = (int8_t)micro_cnn_requantize(acc, m0, shift, out_zp);
    }
}

/* ----------------------------------------------------------------------- */
/* Public API                                                              */
/* ----------------------------------------------------------------------- */
void micro_cnn_quantize_input(const float *pixels, int n, int8_t *out)
{
    for (int i = 0; i < n; ++i) {
        int32_t q = (int32_t)lroundf(pixels[i] / IN_SCALE) + IN_ZP;
        if (q < QMIN) q = QMIN;
        if (q > QMAX) q = QMAX;
        out[i] = (int8_t)q;
    }
}

int micro_cnn_predict(const int8_t *image, int8_t *logits_out)
{
    /* Static scratch buffers — sized for the largest tensor at each stage.
     * Total well under 16 KB, comfortable for a Cortex-M. */
    static int8_t buf1[C1_OC * 26 * 26];   /* conv1 out: 8 x 26 x 26 */
    static int8_t buf2[C1_OC * 13 * 13];   /* pool1 out: 8 x 13 x 13 */
    static int8_t buf3[C2_OC * 11 * 11];   /* conv2 out: 16 x 11 x 11 */
    static int8_t buf4[C2_OC * 5 * 5];     /* pool2 out: 16 x 5 x 5 = 400 */

    conv2d(image, IN_C, IN_H, IN_W, conv1_w, conv1_b,
           C1_OC, C1_K, CONV1_M0, CONV1_SHIFT, CONV1_IN_ZP, CONV1_OUT_ZP, buf1);
    maxpool2x2(buf1, C1_OC, 26, 26, buf2);
    conv2d(buf2, C1_OC, 13, 13, conv2_w, conv2_b,
           C2_OC, C2_K, CONV2_M0, CONV2_SHIFT, CONV2_IN_ZP, CONV2_OUT_ZP, buf3);
    maxpool2x2(buf3, C2_OC, 11, 11, buf4);
    dense(buf4, FC_IN, fc_w, fc_b, FC_OUT, FC_M0, FC_SHIFT, FC_IN_ZP, FC_OUT_ZP,
          logits_out);

    int best = 0;
    for (int i = 1; i < FC_OUT; ++i) {
        if (logits_out[i] > logits_out[best]) best = i;
    }
    return best;
}
