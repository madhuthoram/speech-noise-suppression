/* Fixed-point NLMS acoustic echo canceller.
 *
 * Samples are Q15 (int16). Filter taps are Q30 (int32) so small adaptation steps are
 * not rounded away. Products and sums use int64. The output saturates to int16.
 *
 *   y[n] = sum_k w[k] * x[n-k]                    echo estimate
 *   e[n] = d[n] - y[n]                            echo-cancelled output
 *   w[k] += mu * e[n] * x[n-k] / (eps + |x|^2)    normalized LMS update
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int16_t sat16(int64_t v) {
    return (int16_t)(v > INT16_MAX ? INT16_MAX : v < INT16_MIN ? INT16_MIN : v);
}

/* far: loudspeaker signal, mic: microphone signal, out: cleaned signal.
 * mu_q15: step size in Q15 (e.g. 0.5 -> 16384). eps_q30: regularization in Q30.
 * Returns 0 on success, -1 if memory allocation fails. */
int nlms_q15(const int16_t *far, const int16_t *mic, int16_t *out, int n,
             int taps, int32_t mu_q15, int64_t eps_q30) {
    int32_t *w = calloc((size_t)taps, sizeof *w);
    int16_t *hist = calloc((size_t)taps, sizeof *hist);   /* hist[k] = x[n-k] */
    if (!w || !hist) { free(w); free(hist); return -1; }
    int64_t energy = 0;                                   /* sum of x^2 over the window, Q30 */

    for (int i = 0; i < n; i++) {
        energy -= (int64_t)hist[taps - 1] * hist[taps - 1];
        memmove(hist + 1, hist, (size_t)(taps - 1) * sizeof *hist);
        hist[0] = far[i];
        energy += (int64_t)hist[0] * hist[0];

        int64_t acc = 0;                                  /* Q45 */
        for (int k = 0; k < taps; k++) acc += (int64_t)w[k] * hist[k];
        int64_t y = (acc + ((int64_t)1 << 29)) >> 30;     /* Q15, rounded */
        int64_t e = (int64_t)mic[i] - y;
        out[i] = sat16(e);

        /* f = mu * e / (eps + energy), in Q30 */
        int64_t f = (((int64_t)mu_q15 * e) << 30) / (eps_q30 + energy);
        for (int k = 0; k < taps; k++) {
            int64_t nw = (int64_t)w[k] + ((f * hist[k]) >> 15);
            w[k] = (int32_t)(nw > INT32_MAX ? INT32_MAX : nw < INT32_MIN ? INT32_MIN : nw);
        }
    }
    free(w);
    free(hist);
    return 0;
}
