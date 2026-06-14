/* micro-cnn demo + self-check.
 *
 * Runs the pre-quantised MNIST test images baked into test_data.h through
 * the C engine, prints predictions vs. true labels, and verifies that the
 * int8 logits match the NumPy reference exactly. A single mismatched value
 * fails the build's `make check`.
 */
#include "micro_cnn.h"
#include "model_data.h"
#include "test_data.h"

#include <stdio.h>

int main(void)
{
    int correct = 0, mismatches = 0;
    int8_t logits[FC_OUT];

    printf("micro-cnn — INT8 MNIST inference (%d samples)\n", N_TESTS);
    printf("---------------------------------------------\n");

    for (int t = 0; t < N_TESTS; ++t) {
        const int8_t *img = &test_images[t * (IN_C * IN_H * IN_W)];
        int pred = micro_cnn_predict(img, logits);
        int label = test_labels[t];
        correct += (pred == label);

        /* bit-exact check against the NumPy reference logits */
        int local_mismatch = 0;
        for (int i = 0; i < FC_OUT; ++i) {
            if (logits[i] != ref_logits[t * FC_OUT + i]) local_mismatch = 1;
        }
        mismatches += local_mismatch;

        printf("  sample %2d: pred %d  label %d  %s%s\n",
               t, pred, label,
               pred == label ? "OK " : "x  ",
               local_mismatch ? " [LOGITS MISMATCH]" : "");
    }

    printf("---------------------------------------------\n");
    printf("accuracy on samples : %d/%d\n", correct, N_TESTS);
    printf("bit-exact vs NumPy  : %s (%d mismatch%s)\n",
           mismatches == 0 ? "PASS" : "FAIL",
           mismatches, mismatches == 1 ? "" : "es");

    return mismatches == 0 ? 0 : 1;
}
