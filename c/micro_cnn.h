/* micro-cnn — a tiny INT8 CNN inference engine in portable C99.
 *
 * No dynamic allocation, no libm, no dependencies beyond <stdint.h>.
 * All scratch buffers are caller-provided or static, so the same code
 * runs on a desktop and on a Cortex-M microcontroller unchanged.
 */
#ifndef MICRO_CNN_H
#define MICRO_CNN_H

#include <stdint.h>

/* Run the quantised MNIST network on one pre-quantised int8 image
 * (layout C×H×W = 1×28×28, row-major) and write FC_OUT int8 logits.
 * Returns the argmax class (0-9). */
int micro_cnn_predict(const int8_t *image, int8_t *logits_out);

/* Quantise a float image (pixels in [0,1]) into the int8 input tensor
 * using the model's input scale / zero-point. */
void micro_cnn_quantize_input(const float *pixels, int n, int8_t *out);

/* Fixed-point requantisation primitive, exposed for unit tests. */
int32_t micro_cnn_requantize(int32_t acc, int32_t m0, int shift, int32_t out_zp);

#endif /* MICRO_CNN_H */
