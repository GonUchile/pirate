/* Per-burst grouping of grouper v2, in C (T21, 2026-11-17; before it was a Python loop).

   Rule (identical to grouper v1/v2): within each beam, from highest to lowest S/N, a candidate is discarded if there
   is already an accepted one of the same beam with |t_top - t_top'| <= tol and S/N >= its own, from this chunk or
   the previous one. The accepted ones with S/N > threshold are events ("everything"); the first k of each beam go to
   the sifter ("accepted").

   Input: candidates SORTED by ascending beam and descending S/N (the caller sorts); accepted ones of the previous
   chunk sorted by beam. Since within a beam the accepted ones of this chunk were processed before, all of them have
   S/N >= that of the current candidate: it is enough to check whether one is within tol. They are kept sorted by
   t_top and the window is found by binary search, instead of scanning the whole list.
   Output: acc (accepted, carried to the next chunk), everything (event) and accepted (to the sifter), one byte per
   candidate.
   Build: gcc -O3 -shared -fPIC group_bursts.c -o group_bursts.so -lm  (group_bursts.py does it when needed) */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double t, s; } ts_t;

static int cmp_t(const void *a, const void *b) {
    double x = ((const ts_t *)a)->t, y = ((const ts_t *)b)->t;
    return (x > y) - (x < y);
}

static long first_greater_equal(const double *v, long n, double x) {   /* first index with v[i] >= x */
    long lo = 0, hi = n;
    while (lo < hi) { long m = (lo + hi) / 2; if (v[m] < x) lo = m + 1; else hi = m; }
    return lo;
}

long group_bursts(long n, const int64_t *beam, const double *t, const double *snr, const uint8_t *remove,
                  long np, const int64_t *pbeam, const double *pt, const double *psnr,
                  double tol, double threshold, long k,
                  uint8_t *acc, uint8_t *everything, uint8_t *accepted) {
    const double eps = 1e-9;                     /* slightly wider window; the exact condition is checked with fabs */
    memset(acc, 0, n); memset(everything, 0, n); memset(accepted, 0, n);
    ts_t *prev = malloc((np > 0 ? np : 1) * sizeof(ts_t));
    double *fresh = malloc((n > 0 ? n : 1) * sizeof(double));
    if (!prev || !fresh) { free(prev); free(fresh); return -1; }
    long i = 0, p = 0, total = 0;
    while (i < n) {
        int64_t b = beam[i];
        long j = i;
        while (j < n && beam[j] == b) j++;                       /* candidates of this beam: [i, j) */
        while (p < np && pbeam[p] < b) p++;
        long q = p;
        while (q < np && pbeam[q] == b) q++;                     /* accepted ones of the previous chunk: [p, q) */
        long npb = q - p;
        for (long r = 0; r < npb; r++) { prev[r].t = pt[p + r]; prev[r].s = psnr[p + r]; }
        qsort(prev, npb, sizeof(ts_t), cmp_t);
        long nn = 0, nb = 0;
        for (long c = i; c < j; c++) {
            if (remove && remove[c]) continue;
            double tc = t[c], sc = snr[c];
            int discard = 0;
            /* accepted ones of this chunk and beam: all have S/N >= sc */
            for (long m = first_greater_equal(fresh, nn, tc - tol - eps); m < nn && fresh[m] <= tc + tol + eps; m++)
                if (fabs(tc - fresh[m]) <= tol) { discard = 1; break; }
            /* accepted ones of the previous chunk: the S/N has to be checked too */
            if (!discard) {
                long lo = 0, hi = npb;
                while (lo < hi) { long m = (lo + hi) / 2; if (prev[m].t < tc - tol - eps) lo = m + 1; else hi = m; }
                for (long m = lo; m < npb && prev[m].t <= tc + tol + eps; m++)
                    if (fabs(tc - prev[m].t) <= tol && prev[m].s >= sc) { discard = 1; break; }
            }
            if (discard) continue;
            long pos = first_greater_equal(fresh, nn, tc);           /* insert keeping the order by t_top */
            memmove(fresh + pos + 1, fresh + pos, (size_t)(nn - pos) * sizeof(double));
            fresh[pos] = tc; nn++;
            acc[c] = 1; total++;
            if (sc > threshold) {
                everything[c] = 1;
                if (nb < k) { accepted[c] = 1; nb++; }
            }
        }
        p = q; i = j;
    }
    free(prev); free(fresh);
    return total;
}
