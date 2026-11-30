/* TinyLM: a llama2.c-style transformer forward pass in integer arithmetic only.
 *
 * Written for the fx-CG50's SH-4A, which has no FPU: every value is fixed point.
 *   activations   int32, 16.16
 *   matrices      int8, one scale per output row (model_data.c, from convert.py)
 *   matmul input  int16, scaled per vector by a power of two
 *   KV cache      int16: keys Q9 (|k| < 64), values Q12 (|v| < 8)
 * The same source builds on the PC (host/) and the calculator, and gives the same
 * bits on both, which is what the tests check. */
#ifndef TINYLM_H
#define TINYLM_H

#include <stdint.h>
#include "model_data.h"

/* Context length actually allocated (KV cache = 4 * LAYERS * SEQ * KV_DIM bytes). */
#ifndef TLM_SEQ
#define TLM_SEQ 256
#endif
#if TLM_SEQ > TLM_MAX_SEQ
#error TLM_SEQ is larger than the model context
#endif

#define TLM_BOS 1

/* Run one token at position pos (0 <= pos < TLM_SEQ); returns the logits, 16.16. */
const int32_t *tlm_forward(int token, int pos);

/* Pick the next token. temp_q8 = temperature * 256 (0 = argmax). rng: xorshift32 state, != 0. */
int tlm_sample(const int32_t *logits, int temp_q8, uint32_t *rng);

/* BPE-encode text (BOS first). Returns the number of tokens written (<= max). */
int tlm_encode(const char *text, int *tokens, int max);

/* The text of token after prev (a raw-byte token gives that byte). */
const char *tlm_decode(int prev, int token);

#endif
