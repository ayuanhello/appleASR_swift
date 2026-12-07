#ifndef KALDI_FBANK_H
#define KALDI_FBANK_H

#include <Accelerate/Accelerate.h>

/* BNNS Graph compile-option setters missing from the SDK headers; see
 * qnn_options_shim.c. */
void qnn_options_set_extra(bnns_graph_compile_options_t options,
                           unsigned int upconvert_mode,
                           int predefined_optimizations);

typedef struct KaldiFbank KaldiFbank;

KaldiFbank *kaldi_fbank_create(void);
void kaldi_fbank_reset(void);
void kaldi_fbank_frame(KaldiFbank *fb, const short *samples, int count,
                       int start, float *out);
void kaldi_fbank_mel_from_power(KaldiFbank *fb, const float *power,
                                float *out);

#endif
