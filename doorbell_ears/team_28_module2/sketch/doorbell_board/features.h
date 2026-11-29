// features.h -- Team 28's board feature pipeline (Module 2, Mission 3: the fast version)
//
// Same definition as the starter, and the same output numbers (checked on the laptop by
// host_test/compare_host.py to stay within 0.05 dB of NumPy):
//   frame -> Hann (symmetric, numpy.hanning) -> zero-pad to nfft -> |FFT|^2 / nfft
//   -> HTK mel triangles, 20 Hz .. fs/2 -> 10*log10(max(m,1e-10)) -> optional DCT-II (ortho)
//
// What changed, and why it is faster:
//  1. The starter's dft() evaluates the formula directly: for each of nb = nfft/2+1 outputs
//     it loops over all win samples and calls cosf() AND sinf() each time.
//     For nfft=512, win=480 that is 257*480 = 123,360 cosf + 123,360 sinf per frame.
//  2. Here an iterative radix-2 FFT does the same job in (nfft/2)*log2(nfft) = 2,304
//     butterflies, each a complex multiply-add, with NO trig calls at run time.
//  3. The "twiddle factors" cos(2*pi*k/N), sin(2*pi*k/N) are worked out once in begin()
//     (in double precision, so they are more accurate than the starter's float angles),
//     and so is the bit-reversal order of the inputs.
//  4. Each mel triangle is zero outside a few bins. We store the first and last non-zero
//     bin of each band, so the mel sum touches ~2*nb weights instead of mels*nb.
// Pure C++, no Arduino calls, so it still compiles on a laptop (host_test/feat_host.cpp).
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct FeatCfg {
  int fs = 16000, win = 480, hop = 320, nfft = 512, mels = 40, mfcc = 0;
};

class FeaturePipeline {
 public:
  FeatCfg c;
  bool ok = false;

  bool begin(const FeatCfg &cfg) {
    end();
    c = cfg;
    if (c.nfft < 16 || c.nfft > 2048 || (c.nfft & (c.nfft - 1)) || c.win > c.nfft || c.win < 2 ||
        c.hop < 1 || c.mels < 1 || c.mels > 128 || c.mfcc < 0 || c.mfcc > c.mels) return false;
    nb = c.nfft / 2 + 1;
    window = alloc(c.win); re = alloc(c.nfft); im = alloc(c.nfft); pw = alloc(nb);
    melw = alloc((size_t)c.mels * nb); melv = alloc(c.mels);
    twc = alloc(c.nfft / 2); tws = alloc(c.nfft / 2);
    rev = (uint16_t *)malloc(sizeof(uint16_t) * c.nfft);
    mlo = (uint16_t *)malloc(sizeof(uint16_t) * c.mels);
    mhi = (uint16_t *)malloc(sizeof(uint16_t) * c.mels);
    if (c.mfcc) dct = alloc((size_t)c.mfcc * c.mels);
    if (!window || !re || !im || !pw || !melw || !melv || !twc || !tws || !rev || !mlo || !mhi ||
        (c.mfcc && !dct)) { end(); return false; }

    for (int n = 0; n < c.win; n++) window[n] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * n / (c.win - 1)));

    // twiddle table: W_N^k = cos(2*pi*k/N) - j*sin(2*pi*k/N), k = 0 .. N/2-1
    for (int k = 0; k < c.nfft / 2; k++) {
      twc[k] = (float)cos(2.0 * M_PI * k / c.nfft);
      tws[k] = (float)sin(2.0 * M_PI * k / c.nfft);
    }
    // bit-reversal permutation: input n goes to position reverse_bits(n)
    int bits = 0; while ((1 << bits) < c.nfft) bits++;
    for (int n = 0; n < c.nfft; n++) {
      int r = 0; for (int b = 0; b < bits; b++) if (n & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[n] = (uint16_t)r;
    }

    // HTK mel filterbank (identical maths to the starter) + the non-zero range of each band
    auto hz2mel = [](double f) { return 2595.0 * log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); };
    double m0 = hz2mel(20.0), m1 = hz2mel(c.fs / 2.0);
    double *edge = (double *)malloc(sizeof(double) * (c.mels + 2));
    if (!edge) { end(); return false; }
    for (int i = 0; i < c.mels + 2; i++) edge[i] = mel2hz(m0 + (m1 - m0) * i / (c.mels + 1));
    for (int m = 0; m < c.mels; m++) {
      int lo = nb, hi = -1;
      for (int k = 0; k < nb; k++) {
        double f = (double)k * c.fs / c.nfft, e0 = edge[m], ce = edge[m + 1], e1 = edge[m + 2], w = 0;
        if (f > e0 && f <= ce) w = (f - e0) / (ce - e0);
        else if (f > ce && f < e1) w = (e1 - f) / (e1 - ce);
        melw[(size_t)m * nb + k] = (float)w;
        if (w != 0) { if (k < lo) lo = k; hi = k; }
      }
      // a band so narrow that no FFT bin falls inside it sums to 0 -> floor (-100 dB), as before
      mlo[m] = (uint16_t)(hi < 0 ? 0 : lo); mhi[m] = (uint16_t)(hi < 0 ? 0 : hi + 1);
    }
    free(edge);
    for (int q = 0; q < c.mfcc; q++)
      for (int m = 0; m < c.mels; m++)
        dct[(size_t)q * c.mels + m] = (float)((q == 0 ? sqrt(1.0 / c.mels) : sqrt(2.0 / c.mels)) *
                                              cos(M_PI * q * (2 * m + 1) / (2.0 * c.mels)));
    ok = true;
    return true;
  }

  int outSize() const { return c.mfcc ? c.mfcc : c.mels; }

  // frame: c.win float samples (already dequantised). out: outSize() floats.
  void compute(const float *frame, float *out) {
    // window + zero-pad, written straight into bit-reversed order (saves a separate swap pass)
    for (int n = 0; n < c.nfft; n++) { re[n] = 0; im[n] = 0; }
    for (int n = 0; n < c.win; n++) re[rev[n]] = frame[n] * window[n];
    fft();
    const float invN = 1.0f / c.nfft;
    for (int k = 0; k < nb; k++) pw[k] = (re[k] * re[k] + im[k] * im[k]) * invN;
    for (int m = 0; m < c.mels; m++) {
      const float *w = melw + (size_t)m * nb; float s = 0;
      for (int k = mlo[m]; k < mhi[m]; k++) s += w[k] * pw[k];
      melv[m] = 10.0f * log10f(s > 1e-10f ? s : 1e-10f);
    }
    if (!c.mfcc) { memcpy(out, melv, sizeof(float) * c.mels); return; }
    for (int q = 0; q < c.mfcc; q++) {
      const float *d = dct + (size_t)q * c.mels; float s = 0;
      for (int m = 0; m < c.mels; m++) s += d[m] * melv[m];
      out[q] = s;
    }
  }

  void end() {
    float **ps[] = {&window, &re, &im, &pw, &melw, &melv, &dct, &twc, &tws};
    for (auto p : ps) { free(*p); *p = nullptr; }
    free(rev); rev = nullptr; free(mlo); mlo = nullptr; free(mhi); mhi = nullptr;
    ok = false;
  }
  ~FeaturePipeline() { end(); }

 private:
  int nb = 0;
  float *window = nullptr, *re = nullptr, *im = nullptr, *pw = nullptr, *melw = nullptr,
        *melv = nullptr, *dct = nullptr, *twc = nullptr, *tws = nullptr;
  uint16_t *rev = nullptr, *mlo = nullptr, *mhi = nullptr;

  static float *alloc(size_t n) { return (float *)malloc(sizeof(float) * n); }

  // In-place iterative radix-2 decimation-in-time FFT (inputs already in bit-reversed order).
  // Stage with butterfly span `half` combines pairs of half-size DFTs:
  //   t = W * X[b];  X[b] = X[a] - t;  X[a] = X[a] + t,   W = W_N^(j*N/len)
  void fft() {
    const int N = c.nfft;
    for (int len = 2; len <= N; len <<= 1) {
      const int half = len >> 1, step = N / len;
      for (int i = 0; i < N; i += len) {
        for (int j = 0; j < half; j++) {
          const float wr = twc[j * step], wi = -tws[j * step];     // e^{-j 2 pi j/len}
          const int a = i + j, b = a + half;
          const float tr = re[b] * wr - im[b] * wi;
          const float ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr;        im[a] += ti;
        }
      }
    }
  }
};
