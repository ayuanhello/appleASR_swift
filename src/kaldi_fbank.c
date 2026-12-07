/* Bit-faithful C implementation of the Kaldi frontend used by the embedded
 * dictation asset (matrix/srfft.cc, feat/feature-window.cc,
 * feat/feature-fbank.cc, feat/mel-computations.cc), compiled with clang like
 * the runtime's Kaldi so floating-point contraction and rounding match.
 *
 * Compile: clang -O2 (default -ffp-contract=on).
 *
 * ACCELERATE_NEW_LAPACK selects the non-deprecated Accelerate BLAS/LAPACK
 * headers introduced in iOS 16.4.  This only changes the declarations (the
 * cblas_sdot entry point is unchanged and still LP64 here), so the numeric
 * result stays bit-identical to the runtime's VecVec->cblas_sdot while
 * silencing the cblas_sdot deprecation warning.  Defining it before any
 * Accelerate include is required.
 */
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif

#include "kaldi_fbank.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <Accelerate/Accelerate.h>

/* The runtime's Kaldi calls libm's __sincosf_stret, which computes sin and
 * cos together (shared range reduction); using it is required for bit-level
 * agreement with the FFT twiddle tables. */
extern struct __float2 __sincosf_stret(float);

#define M_2PI 6.283185307179586476925286766559005
#define M_SQRT1_2f 0.70710678118654752440f

/* ---------- split radix FFT (matrix/srfft.cc) ---------- */

typedef struct {
  int n;      /* real length (512) */
  int logn;   /* log2(n/2) */
  int *brseed;
  float **tab;
} Srfft;

static void srfft_compute_tables(Srfft *st) {
  int logn = st->logn;
  int i, j, lg2, n, imax;
  lg2 = logn >> 1;
  if (logn & 1) lg2++;
  st->brseed = (int *)calloc((size_t)1 << lg2, sizeof(int));
  st->brseed[0] = 0;
  st->brseed[1] = 1;
  for (j = 2; j <= lg2; j++) {
    imax = 1 << (j - 1);
    for (i = 0; i < imax; i++) {
      st->brseed[i] <<= 1;
      st->brseed[i + imax] = st->brseed[i] + 1;
    }
  }
  if (logn < 4) {
    st->tab = NULL;
    return;
  }
  st->tab = (float **)calloc((size_t)(logn - 3), sizeof(float *));
  for (i = logn; i >= 4; i--) {
    int m = 1 << i, m2 = m / 2, m4 = m2 / 2, m8 = m4 / 2;
    int nel = m4 - 2;
    float *cn, *spcn, *smcn, *c3n, *spc3n, *smc3n;
    int n;
    float ang, c, s;
    st->tab[i - 4] = (float *)calloc((size_t)(6 * nel), sizeof(float));
    cn = st->tab[i - 4];
    spcn = cn + nel;
    smcn = spcn + nel;
    c3n = smcn + nel;
    spc3n = c3n + nel;
    smc3n = spc3n + nel;
    for (n = 1; n < m4; n++) {
      if (n == m8) continue;
      ang = n * M_2PI / m;
      {
        struct __float2 sc = __sincosf_stret(ang);
        s = sc.__sinval;
        c = sc.__cosval;
      }
      *cn++ = c;
      *spcn++ = -(s + c);
      *smcn++ = s - c;
      ang = 3 * n * M_2PI / m;
      {
        struct __float2 sc = __sincosf_stret(ang);
        s = sc.__sinval;
        c = sc.__cosval;
      }
      *c3n++ = c;
      *spc3n++ = -(s + c);
      *smc3n++ = s - c;
    }
  }
}

/* Kaldi keeps `ang` as Real (float) after a double computation; cosf/sinf of
 * that float & conversion of the double product to float is what the C++
 * source does too (Real ang = n * M_2PI / m). */

static void srfft_bit_reverse(Srfft *s, float *x, int logn) {
  int i, j, lg2, n, off, fj, gno, *brp;
  float tmp, *xp, *xq;
  lg2 = logn >> 1;
  n = 1 << lg2;
  if (logn & 1) lg2++;
  for (off = 1; off < n; off++) {
    fj = n * s->brseed[off];
    i = off;
    j = fj;
    tmp = x[i];
    x[i] = x[j];
    x[j] = tmp;
    xp = &x[i];
    brp = &s->brseed[1];
    for (gno = 1; gno < s->brseed[off]; gno++) {
      xp += n;
      j = fj + *brp++;
      xq = x + j;
      tmp = *xp;
      *xp = *xq;
      *xq = tmp;
    }
  }
}

static void srfft_recursive(Srfft *s, float *xr, float *xi, int logn) {
  int m, m2, m4, m8, nel, n;
  float *xr1, *xr2, *xi1, *xi2;
  float *cn = NULL, *spcn = NULL, *smcn = NULL, *c3n = NULL, *spc3n = NULL,
        *smc3n = NULL;
  float tmp1, tmp2;
  float sqhalf = M_SQRT1_2f;
  if (logn < 3) {
    if (logn == 2) {
      xr2 = xr + 2;
      xi2 = xi + 2;
      tmp1 = *xr + *xr2;
      *xr2 = *xr - *xr2;
      *xr = tmp1;
      tmp1 = *xi + *xi2;
      *xi2 = *xi - *xi2;
      *xi = tmp1;
      xr1 = xr + 1;
      xi1 = xi + 1;
      xr2++;
      xi2++;
      tmp1 = *xr1 + *xr2;
      *xr2 = *xr1 - *xr2;
      *xr1 = tmp1;
      tmp1 = *xi1 + *xi2;
      *xi2 = *xi1 - *xi2;
      *xi1 = tmp1;
      xr2 = xr + 1;
      xi2 = xi + 1;
      tmp1 = *xr + *xr2;
      *xr2 = *xr - *xr2;
      *xr = tmp1;
      tmp1 = *xi + *xi2;
      *xi2 = *xi - *xi2;
      *xi = tmp1;
      xr1 = xr + 2;
      xi1 = xi + 2;
      xr2 = xr + 3;
      xi2 = xi + 3;
      tmp1 = *xr1 + *xi2;
      tmp2 = *xi1 + *xr2;
      *xi1 = *xi1 - *xr2;
      *xr2 = *xr1 - *xi2;
      *xr1 = tmp1;
      *xi2 = tmp2;
      return;
    } else if (logn == 1) {
      xr2 = xr + 1;
      xi2 = xi + 1;
      tmp1 = *xr + *xr2;
      *xr2 = *xr - *xr2;
      *xr = tmp1;
      tmp1 = *xi + *xi2;
      *xi2 = *xi - *xi2;
      *xi = tmp1;
      return;
    } else {
      return;
    }
  }
  m = 1 << logn;
  m2 = m / 2;
  m4 = m2 / 2;
  m8 = m4 / 2;

  xr1 = xr;
  xr2 = xr1 + m2;
  xi1 = xi;
  xi2 = xi1 + m2;
  for (n = 0; n < m2; n++) {
    tmp1 = *xr1 + *xr2;
    *xr2 = *xr1 - *xr2;
    xr2++;
    *xr1++ = tmp1;
    tmp2 = *xi1 + *xi2;
    *xi2 = *xi1 - *xi2;
    xi2++;
    *xi1++ = tmp2;
  }

  xr1 = xr + m2;
  xr2 = xr1 + m4;
  xi1 = xi + m2;
  xi2 = xi1 + m4;
  for (n = 0; n < m4; n++) {
    tmp1 = *xr1 + *xi2;
    tmp2 = *xi1 + *xr2;
    *xi1 = *xi1 - *xr2;
    xi1++;
    *xr2++ = *xr1 - *xi2;
    *xr1++ = tmp1;
    *xi2++ = tmp2;
  }

  xr1 = xr + m2;
  xr2 = xr1 + m4;
  xi1 = xi + m2;
  xi2 = xi1 + m4;
  if (logn >= 4) {
    nel = m4 - 2;
    cn = s->tab[logn - 4];
    spcn = cn + nel;
    smcn = spcn + nel;
    c3n = smcn + nel;
    spc3n = c3n + nel;
    smc3n = spc3n + nel;
  }
  xr1++;
  xr2++;
  xi1++;
  xi2++;
  for (n = 1; n < m4; n++) {
    if (n == m8) {
      tmp1 = sqhalf * (*xr1 + *xi1);
      *xi1 = sqhalf * (*xi1 - *xr1);
      *xr1 = tmp1;
      tmp2 = sqhalf * (*xi2 - *xr2);
      *xi2 = -sqhalf * (*xr2 + *xi2);
      *xr2 = tmp2;
    } else {
      tmp2 = *cn++ * (*xr1 + *xi1);
      tmp1 = *spcn++ * *xr1 + tmp2;
      *xr1 = *smcn++ * *xi1 + tmp2;
      *xi1 = tmp1;
      tmp2 = *c3n++ * (*xr2 + *xi2);
      tmp1 = *spc3n++ * *xr2 + tmp2;
      *xr2 = *smc3n++ * *xi2 + tmp2;
      *xi2 = tmp1;
    }
    xr1++;
    xr2++;
    xi1++;
    xi2++;
  }

  srfft_recursive(s, xr, xi, logn - 1);
  srfft_recursive(s, xr + m2, xi + m2, logn - 2);
  m4 = 3 * (m / 4);
  srfft_recursive(s, xr + m4, xi + m4, logn - 2);
}

static void srfft_complex(Srfft *s, float *xr, float *xi) {
  srfft_recursive(s, xr, xi, s->logn);
  if (s->logn > 1) {
    srfft_bit_reverse(s, xr, s->logn);
    srfft_bit_reverse(s, xi, s->logn);
  }
}

static void srfft_real(Srfft *s, float *data) {
  int n = s->n, n2 = n / 2;
  int i;
  float *temp = (float *)malloc((size_t)n2 * sizeof(float));
  float rootN_re, rootN_im;
  float kN_re, kN_im;
  int k;
  for (i = 0; i < n2; i++) {
    data[i] = data[i * 2];
    temp[i] = data[i * 2 + 1];
  }
  memcpy(data + n2, temp, sizeof(float) * (size_t)n2);
  srfft_complex(s, data, data + n2);
  memcpy(temp, data + n2, sizeof(float) * (size_t)n2);
  for (i = n2 - 1; i > 0; i--) {
    data[i * 2] = data[i];
    data[i * 2 + 1] = temp[i];
  }
  data[1] = temp[0];
  free(temp);

  /* exp(-2pi/N) */
  {
    float angle = (float)(M_2PI / n * (double)(-1));
    struct __float2 sc = __sincosf_stret(angle);
    rootN_re = sc.__cosval;
    rootN_im = sc.__sinval;
  }
  kN_re = 1.0f;
  kN_im = 0.0f;
  for (k = 1; 2 * k <= n2; k++) {
    float Ck_re, Ck_im, Dk_re, Dk_im, tmp;
    tmp = rootN_re * kN_re - rootN_im * kN_im;
    kN_im = rootN_re * kN_im + rootN_im * kN_re;
    kN_re = tmp;
    Ck_re = 0.5f * (data[2 * k] + data[n - 2 * k]);
    Ck_im = 0.5f * (data[2 * k + 1] - data[n - 2 * k + 1]);
    Dk_re = 0.5f * (data[2 * k + 1] + data[n - 2 * k + 1]);
    Dk_im = -0.5f * (data[2 * k] - data[n - 2 * k]);
    data[2 * k] = Ck_re;
    data[2 * k + 1] = Ck_im;
    data[2 * k] += Dk_re * kN_re - Dk_im * kN_im;
    data[2 * k + 1] += Dk_re * kN_im + Dk_im * kN_re;
    {
      int kdash = n2 - k;
      if (kdash != k) {
        data[2 * kdash] = Ck_re;
        data[2 * kdash + 1] = -Ck_im;
        data[2 * kdash] += Dk_re * -kN_re - (-Dk_im) * kN_im;
        data[2 * kdash + 1] += Dk_re * kN_im + (-Dk_im) * -kN_re;
      }
    }
  }
  {
    float zeroth = data[0] + data[1];
    float n2th = data[0] - data[1];
    data[0] = zeroth;
    data[1] = n2th;
  }
}

/* ---------- power spectrum ---------- */

static void compute_power_spectrum(float *waveform, int dim) {
  int half = dim / 2, i;
  float first_energy = waveform[0] * waveform[0];
  float last_energy = waveform[1] * waveform[1];
  for (i = 1; i < half; i++) {
    float real = waveform[i * 2], imag = waveform[i * 2 + 1];
    waveform[i] = real * real + imag * imag;
  }
  waveform[0] = first_energy;
  waveform[half] = last_energy;
}

/* ---------- mel banks ---------- */

typedef struct {
  int offset;
  int size;
  float *weights;
} MelBin;

typedef struct {
  int num_bins;
  MelBin *bins;
} MelBanks;

static double mel_scale_d(double freq) {
  return 1127.0 * log(1.0 + freq / 700.0);
}

static float mel_scale(float freq) {
  const char *mode = getenv("KALDI_FBANK_MEL_MODE");
  char m = mode ? mode[0] : 'f';
  switch (m) {
    case 'd': return (float)mel_scale_d((double)freq);
    case 'm': return (float)(1127.0 * logf(1.0f + freq / 700.0f));
    case 'l': return (float)(1127.0 * log(1.0 + (double)freq / 700.0));
    case 'x': return 1127.0f * (float)log(1.0f + freq / 700.0f);
    case 'y': return 1127.0f * logf((float)(1.0 + (double)freq / 700.0));
    case 'z': return (float)(1127.0 * log((double)(1.0f + freq / 700.0f)));
    default: return 1127.0f * logf(1.0f + freq / 700.0f);
  }
}

static void mel_banks_init(MelBanks *mb, int num_bins, float sample_freq,
                           int padded_window) {
  int num_fft_bins = padded_window / 2;
  float nyquist = 0.5f * sample_freq;
  float low_freq = 20.0f, high_freq = nyquist;
  float fft_bin_width = sample_freq / padded_window;
  float mel_low = mel_scale(low_freq), mel_high = mel_scale(high_freq);
  float delta = (mel_high - mel_low) / (float)(num_bins + 1);
  float *this_bin = (float *)calloc((size_t)num_fft_bins, sizeof(float));
  int bin, i;
  mb->num_bins = num_bins;
  mb->bins = (MelBin *)calloc((size_t)num_bins, sizeof(MelBin));
  for (bin = 0; bin < num_bins; bin++) {
    float left_mel = mel_low + bin * delta;
    float center_mel = mel_low + (bin + 1) * delta;
    float right_mel = mel_low + (bin + 2) * delta;
    int first_index = -1, last_index = -1;
    memset(this_bin, 0, sizeof(float) * (size_t)num_fft_bins);
    for (i = 0; i < num_fft_bins; i++) {
      float freq = fft_bin_width * i;
      float mel = mel_scale(freq);
      int dm = getenv("KALDI_FBANK_WEIGHT_DOUBLE") != NULL;
      if (mel > left_mel && mel < right_mel) {
        float weight;
        if (dm) {
          double m = (double)mel, l = (double)left_mel,
                 c = (double)center_mel, r = (double)right_mel;
          weight = (float)(m <= c ? (m - l) / (c - l) : (r - m) / (r - c));
        } else if (mel <= center_mel)
          weight = (mel - left_mel) / (center_mel - left_mel);
        else
          weight = (right_mel - mel) / (right_mel - center_mel);
        this_bin[i] = weight;
        if (first_index == -1) first_index = i;
        last_index = i;
      }
    }
    if (first_index == -1 || last_index < first_index) {
      mb->bins[bin].offset = 0;
      mb->bins[bin].size = 0;
      mb->bins[bin].weights = NULL;
      continue;
    }
    mb->bins[bin].offset = first_index;
    mb->bins[bin].size = last_index + 1 - first_index;
    mb->bins[bin].weights = (float *)calloc(
        (size_t)mb->bins[bin].size, sizeof(float));
    memcpy(mb->bins[bin].weights, this_bin + first_index,
           sizeof(float) * (size_t)mb->bins[bin].size);
  }
  free(this_bin);
  if (getenv("KALDI_FBANK_DUMP_MEL")) {
    FILE *mf = fopen(getenv("KALDI_FBANK_DUMP_MEL"), "wb");
    if (mf) {
      for (bin = 0; bin < num_bins; bin++) {
        int j;
        for (j = 0; j < mb->bins[bin].size; j++)
          fwrite(&mb->bins[bin].weights[j], sizeof(float), 1, mf);
      }
      fclose(mf);
    }
  }
}

/* ---------- dither (captured kaldi::Dither / kaldi::Rand) ---------- */

static unsigned int g_rand_state = 42;

static int kaldi_rand(void) {
  g_rand_state = (unsigned int)
      (((unsigned long long)16807 * g_rand_state) % 2147483647ULL);
  return (int)g_rand_state;
}

static float dither_noise(void) {
  double r1 = (double)kaldi_rand();
  double r2 = (double)kaldi_rand();
  float u1 = (float)((r1 + 1.0) / 2147483649.0);
  float u2 = (float)((r2 + 1.0) / 2147483649.0);
  float magnitude = sqrtf(logf(u1) * -2.0f);
  float angle = (float)((double)u2 * 6.283185307179586);
  return magnitude * cosf(angle);
}

/* ---------- frontend object ---------- */

extern void *kaldi_srfft_cpp_create(int n);
extern void kaldi_srfft_cpp_real(void *object, float *data);

struct KaldiFbank {
  Srfft srfft;
  void *cpp_srfft;
  MelBanks mel;
  float *window;
  int frame_length;
  int padded;
};

KaldiFbank *kaldi_fbank_create(void) {
  KaldiFbank *fb = (KaldiFbank *)calloc(1, sizeof(KaldiFbank));
  int frame_length = 400, padded = 512;
  double a = M_2PI / (frame_length - 1);
  int i;
  fb->frame_length = frame_length;
  fb->padded = padded;
  fb->window = (float *)calloc((size_t)frame_length, sizeof(float));
  for (i = 0; i < frame_length; i++) {
    double i_fl = (double)i;
    fb->window[i] = (float)pow(0.5 - 0.5 * cos(a * i_fl), 0.85);
  }
  fb->srfft.n = padded;
  fb->srfft.logn = 0;
  {
    int value = padded / 2;
    while (value > 1) {
      value >>= 1;
      fb->srfft.logn++;
    }
  }
  srfft_compute_tables(&fb->srfft);
  /* The verbatim C++ srfft reproduces the runtime's FFT bit for bit; the
   * C transcription is kept only as a reference fallback. */
  fb->cpp_srfft = kaldi_srfft_cpp_create(padded);
  mel_banks_init(&fb->mel, 80, 16000.0f, padded);
  return fb;
}

void kaldi_fbank_reset(void) { g_rand_state = 42; }

/* Debug: apply the mel banks to an externally supplied power spectrum. */
void kaldi_fbank_mel_from_power(KaldiFbank *fb, const float *power,
                                float *out) {
  int i, j;
  const char *dotmode = getenv("KALDI_FBANK_MELDOT");
  char dm = dotmode ? dotmode[0] : 'd';
  for (i = 0; i < fb->mel.num_bins; i++) {
    MelBin *bin = &fb->mel.bins[i];
    double energy = 0.0;
    float fenergy = 0.0f;
    if (dm == 'b' && bin->size > 0) {
      energy = cblas_sdot(bin->size, bin->weights, 1,
                          power + bin->offset, 1);
    } else if (dm == '1') {
      for (j = 0; j < bin->size; j++)
        fenergy += bin->weights[j] * power[bin->offset + j];
      energy = fenergy;
    } else if (dm == 'm') {
      for (j = 0; j < bin->size; j++)
        fenergy = __builtin_fmaf(bin->weights[j], power[bin->offset + j],
                                 fenergy);
      energy = fenergy;
    } else if (dm == '4') {
      float acc[4] = {0, 0, 0, 0};
      int jj;
      for (jj = 0; jj + 4 <= bin->size; jj += 4) {
        acc[0] += bin->weights[jj] * power[bin->offset + jj];
        acc[1] += bin->weights[jj + 1] * power[bin->offset + jj + 1];
        acc[2] += bin->weights[jj + 2] * power[bin->offset + jj + 2];
        acc[3] += bin->weights[jj + 3] * power[bin->offset + jj + 3];
      }
      for (; jj < bin->size; jj++)
        acc[0] += bin->weights[jj] * power[bin->offset + jj];
      energy = (double)((acc[0] + acc[1]) + (acc[2] + acc[3]));
    } else {
      for (j = 0; j < bin->size; j++)
        energy += (double)bin->weights[j] * (double)power[bin->offset + j];
    }
    out[i] = (float)energy;
    if (out[i] < 1.1920929e-07f) out[i] = 1.1920929e-07f;
    if (!getenv("KALDI_FBANK_VVLOG")) out[i] = logf(out[i]);
  }
  if (getenv("KALDI_FBANK_VVLOG")) {
    int n = fb->mel.num_bins;
    vvlogf(out, out, &n);
  }
}

void kaldi_fbank_frame(KaldiFbank *fb, const short *samples, int count,
                       int start, float *out) {
  int frame_length = fb->frame_length;
  int i;
  float *windowed = (float *)calloc((size_t)fb->padded, sizeof(float));
  for (i = 0; i < frame_length; i++) {
    int source = start + i;
    if (source < 0) source = 0;
    if (source >= count) source = count - 1;
    windowed[i] = (float)samples[source];
  }
  /* Dither */
  for (i = 0; i < frame_length; i++) windowed[i] += 1.0f * dither_noise();
  if (getenv("KALDI_FBANK_DUMP_DITHER")) {
    FILE *df = fopen(getenv("KALDI_FBANK_DUMP_DITHER"), "wb");
    if (df) {
      fwrite(windowed, sizeof(float), (size_t)frame_length, df);
      fclose(df);
    }
  }
  /* DC removal: Sum() is a cblas_sdot with a stride-0 vector. */
  {
    /* The asset's Kaldi build accumulates Sum() in double (verified: the
     * dithered/DC-removed/windowed frame reproduces the runtime bit for
     * bit only with a double accumulator). */
    double dsum = 0.0;
    float sum, correction;
    for (i = 0; i < frame_length; i++) dsum += windowed[i];
    sum = (float)dsum;
    correction = -sum / (float)frame_length;
    for (i = 0; i < frame_length; i++) windowed[i] += correction;
  }
  /* Preemphasis */
  {
    float coeff = 0.97f;
    for (i = frame_length - 1; i > 0; i--) windowed[i] -= coeff * windowed[i - 1];
    windowed[0] -= coeff * windowed[0];
  }
  /* Window function */
  for (i = 0; i < frame_length; i++) windowed[i] *= fb->window[i];

  if (getenv("KALDI_FBANK_DUMP_WINDOW")) {
    FILE *wf = fopen(getenv("KALDI_FBANK_DUMP_WINDOW"), "wb");
    if (wf) {
      fwrite(windowed, sizeof(float), (size_t)fb->padded, wf);
      fclose(wf);
    }
  }
  if (fb->cpp_srfft)
    kaldi_srfft_cpp_real(fb->cpp_srfft, windowed);
  else
    srfft_real(&fb->srfft, windowed);
  compute_power_spectrum(windowed, fb->padded);
  if (getenv("KALDI_FBANK_DUMP_POWER")) {
    FILE *pf = fopen(getenv("KALDI_FBANK_DUMP_POWER"), "wb");
    if (pf) {
      fwrite(windowed, sizeof(float), 257, pf);
      fclose(pf);
    }
  }

  /* Mel banks: VecVec resolves to cblas_sdot in the runtime's build, and
   * ApplyLog resolves to Accelerate's vvlogf (verified by disassembly:
   * VecVec 0x63677c -> cblas_sdot, ApplyLog 0x63a880 -> vvlogf).  Using
   * exactly these makes the log-mel frame bit-identical. */
  for (i = 0; i < fb->mel.num_bins; i++) {
    MelBin *bin = &fb->mel.bins[i];
    float energy = 0.0f;
    if (bin->size > 0)
      energy = cblas_sdot(bin->size, bin->weights, 1,
                          windowed + bin->offset, 1);
    out[i] = energy;
    if (out[i] < 1.1920929e-07f) out[i] = 1.1920929e-07f;
  }
  {
    int n = fb->mel.num_bins;
    vvlogf(out, out, &n);
  }
  free(windowed);
}
