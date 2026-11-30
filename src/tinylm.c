/* TinyLM: integer-only transformer forward pass. See tinylm.h for the number formats.
 * Follows llama2.c's run.c (Andrej Karpathy, MIT) step for step. */
#include "tinylm.h"
#include <string.h>

#define DIM TLM_DIM
#define HID TLM_HIDDEN
#define HS TLM_HEAD_SIZE
#define KVD TLM_KV_DIM
#define KV_MUL (TLM_HEADS / TLM_KV_HEADS)
#define MAXN (HID > DIM ? HID : DIM)
#define K_FRAC 9  /* key cache: Q9 int16 */
#define V_FRAC 12 /* value cache: Q12 int16 */

/* int32 accumulators must not overflow: int8 * int16 over a row, int16 * Q9 over a head */
_Static_assert((int64_t)MAXN * 127 * 32767 < ((int64_t)1 << 31), "matmul row too long");
_Static_assert(HS <= 8, "attention score accumulator sized for head_size <= 8");

static int16_t kcache[TLM_LAYERS][TLM_SEQ][KVD];
static int16_t vcache[TLM_LAYERS][TLM_SEQ][KVD];
static int32_t x[DIM], xb[DIM], xb2[DIM], q[DIM], kt[KVD], vt[KVD];
static int32_t hb[HID], hb2[HID], att[TLM_SEQ], logits[TLM_VOCAB];
static int16_t xq[MAXN];

/* v >> sh rounded to nearest; sh may be <= 0 (then a left shift) */
static inline int32_t rshr(int64_t v, int sh)
{
    if (sh <= 0)
        return (int32_t)(v << -sh);
    return (int32_t)((v + ((int64_t)1 << (sh - 1))) >> sh);
}

static int bitlen(uint32_t v)
{
    int n = 0;
    while (v) {
        n++;
        v >>= 1;
    }
    return n;
}

static uint32_t max_abs(const int32_t *v, int n)
{
    uint32_t m = 0;
    for (int i = 0; i < n; i++) {
        uint32_t a = v[i] < 0 ? -(uint32_t)v[i] : (uint32_t)v[i];
        if (a > m)
            m = a;
    }
    return m;
}

/* Scale v to int16 with |out| < 2^bits. Returns s: out = v >> s (s may be negative). */
static int quant16(const int32_t *v, int16_t *out, int n, int bits)
{
    uint32_t m = max_abs(v, n);
    int s = m ? bitlen(m) - bits : 0;
    int32_t lim = (1 << bits) - 1;
    for (int i = 0; i < n; i++) {
        int32_t t = rshr(v[i], s);
        out[i] = (int16_t)(t > lim ? lim : t < -lim ? -lim : t);
    }
    return s;
}

/* y[d] = W[d][n] * x[n]; W int8 with per-row scale ws (real = w * ws / 2^SCALE_BITS) */
static void matmul(int32_t *y, const int32_t *xin, const int8_t *w, const int32_t *ws, int n, int d)
{
    int sh = TLM_SCALE_BITS - quant16(xin, xq, n, 15);
    for (int i = 0; i < d; i++) {
        const int8_t *row = w + i * n;
        int32_t acc = 0;
        for (int j = 0; j < n; j++)
            acc += row[j] * xq[j];
        y[i] = rshr((int64_t)acc * ws[i], sh);
    }
}

static uint32_t isqrt64(uint64_t v)
{
    uint64_t r = 0, bit = (uint64_t)1 << 62;
    while (bit > v)
        bit >>= 2;
    while (bit) {
        if (v >= r + bit) {
            v -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return (uint32_t)r;
}

static void rmsnorm(int32_t *o, const int32_t *v, const int32_t *w, int n)
{
    uint64_t ss = 0;
    for (int i = 0; i < n; i++)
        ss += (uint64_t)((int64_t)v[i] * v[i]); /* Q32 */
    ss = ss / (uint32_t)n + 42950;              /* + 1e-5 */
    uint32_t r = isqrt64(ss);                   /* Q16 */
    int64_t inv = ((int64_t)1 << 32) / r;       /* 1/rms, Q16 */
    for (int i = 0; i < n; i++)
        o[i] = rshr((int64_t)rshr((int64_t)v[i] * inv, 16) * w[i], 16);
}

/* e^x for x <= 0, all Q16 */
static uint32_t exp_q16(int32_t xv)
{
    if (xv <= -(16 << 16))
        return 0;
    int32_t y = (int32_t)(((int64_t)xv * 94548) >> 16); /* x * log2(e) */
    int k = -(y >> 16);                                  /* 2^y = 2^r >> k */
    uint32_t r = (uint32_t)y & 0xFFFF;
    uint32_t i = r >> 8, f = r & 0xFF;
    uint32_t v = tlm_exp2[i] + (((tlm_exp2[i + 1] - tlm_exp2[i]) * f + 128) >> 8);
    return (v + ((1u << k) >> 1)) >> k;
}

/* x * sigmoid(x), Q16 */
static int32_t silu(int32_t v)
{
    uint32_t e = exp_q16(v >= 0 ? -v : v);           /* e^-|x| */
    uint32_t sig = 0xFFFFFFFFu / (65536 + e) + 1;    /* 1 / (1 + e^-|x|) */
    if (v < 0)
        sig = 65536 - sig;
    return rshr((int64_t)v * sig, 16);
}

static int16_t clamp16(int32_t v)
{
    return (int16_t)(v > 32767 ? 32767 : v < -32767 ? -32767 : v);
}

const int32_t *tlm_forward(int token, int pos)
{
    const int8_t *er = tlm_emb + token * DIM;
    for (int i = 0; i < DIM; i++)
        x[i] = rshr((int64_t)er[i] * tlm_emb_s[token], TLM_SCALE_BITS - 16);

    const int16_t *rope = tlm_rope + pos * HS;
    for (int l = 0; l < TLM_LAYERS; l++) {
        rmsnorm(xb, x, tlm_rms_att + l * DIM, DIM);
        matmul(q, xb, tlm_wq + l * DIM * DIM, tlm_wq_s + l * DIM, DIM, DIM);
        matmul(kt, xb, tlm_wk + l * KVD * DIM, tlm_wk_s + l * KVD, DIM, KVD);
        matmul(vt, xb, tlm_wv + l * KVD * DIM, tlm_wv_s + l * KVD, DIM, KVD);

        /* RoPE: rotate pairs of q and k */
        for (int i = 0; i < DIM; i += 2) {
            int32_t c = rope[(i % HS)], s = rope[(i % HS) + 1];
            int32_t a = q[i], b = q[i + 1];
            q[i] = rshr((int64_t)a * c - (int64_t)b * s, 14);
            q[i + 1] = rshr((int64_t)a * s + (int64_t)b * c, 14);
            if (i < KVD) {
                a = kt[i];
                b = kt[i + 1];
                kt[i] = rshr((int64_t)a * c - (int64_t)b * s, 14);
                kt[i + 1] = rshr((int64_t)a * s + (int64_t)b * c, 14);
            }
        }
        for (int i = 0; i < KVD; i++) {
            kcache[l][pos][i] = clamp16(rshr(kt[i], 16 - K_FRAC));
            vcache[l][pos][i] = clamp16(rshr(vt[i], 16 - V_FRAC));
        }

        /* attention, one head at a time */
        for (int h = 0; h < TLM_HEADS; h++) {
            int kvo = (h / KV_MUL) * HS;
            int32_t qs[HS];
            int16_t qq[HS];
            for (int i = 0; i < HS; i++) /* fold in 1/sqrt(head_size) */
                qs[i] = rshr((int64_t)q[h * HS + i] * TLM_INV_SQRT_HS, 16);
            int s = quant16(qs, qq, HS, 13);
            int sh = K_FRAC - s; /* score Q16 = acc >> sh */

            int32_t mx = INT32_MIN;
            for (int t = 0; t <= pos; t++) {
                const int16_t *k = &kcache[l][t][kvo];
                int32_t acc = 0;
                for (int i = 0; i < HS; i++)
                    acc += qq[i] * k[i];
                att[t] = rshr(acc, sh);
                if (att[t] > mx)
                    mx = att[t];
            }
            uint32_t sum = 0;
            for (int t = 0; t <= pos; t++) {
                att[t] = (int32_t)exp_q16(att[t] - mx);
                sum += (uint32_t)att[t];
            }
            uint32_t inv = (1u << 31) / sum; /* sum >= 65536, so inv <= 2^15 */
            int32_t o[HS] = { 0 };
            for (int t = 0; t <= pos; t++) {
                int32_t p = (int32_t)(((uint32_t)att[t] * inv) >> 16); /* Q15 */
                const int16_t *v = &vcache[l][t][kvo];
                for (int i = 0; i < HS; i++)
                    o[i] += p * v[i]; /* the p sum to 1, so this stays < 2^30 */
            }
            for (int i = 0; i < HS; i++)
                xb[h * HS + i] = rshr(o[i], 15 + V_FRAC - 16);
        }

        matmul(xb2, xb, tlm_wo + l * DIM * DIM, tlm_wo_s + l * DIM, DIM, DIM);
        for (int i = 0; i < DIM; i++)
            x[i] += xb2[i];

        rmsnorm(xb, x, tlm_rms_ffn + l * DIM, DIM);
        matmul(hb, xb, tlm_w1 + l * HID * DIM, tlm_w1_s + l * HID, DIM, HID);
        matmul(hb2, xb, tlm_w3 + l * HID * DIM, tlm_w3_s + l * HID, DIM, HID);
        for (int i = 0; i < HID; i++)
            hb[i] = rshr((int64_t)silu(hb[i]) * hb2[i], 16);
        matmul(xb, hb, tlm_w2 + l * DIM * HID, tlm_w2_s + l * DIM, HID, DIM);
        for (int i = 0; i < DIM; i++)
            x[i] += xb[i];
    }

    rmsnorm(x, x, tlm_rms_final, DIM);
    matmul(logits, x, tlm_emb, tlm_emb_s, DIM, TLM_VOCAB);
    return logits;
}

static uint32_t xorshift(uint32_t *s)
{
    uint32_t v = *s;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    return *s = v;
}

int tlm_sample(const int32_t *lg, int temp_q8, uint32_t *rng)
{
    static uint32_t p[TLM_VOCAB];
    int best = 0;
    for (int i = 1; i < TLM_VOCAB; i++)
        if (lg[i] > lg[best])
            best = i;
    if (temp_q8 <= 0)
        return best;
    uint32_t sum = 0;
    for (int i = 0; i < TLM_VOCAB; i++) {
        int32_t d = lg[i] - lg[best];
        if (d < -(64 << 16))
            d = -(64 << 16);
        p[i] = exp_q16(d * 256 / temp_q8);
        sum += p[i];
    }
    uint32_t r = xorshift(rng) % sum;
    for (int i = 0; i < TLM_VOCAB; i++) {
        if (r < p[i])
            return i;
        r -= p[i];
    }
    return best;
}

/* ---- tokenizer ---- */

static const char *piece(int id) { return tlm_vocab_str + tlm_vocab_off[id]; }

static int lookup(const char *s, int n)
{
    for (int id = 0; id < TLM_VOCAB; id++) {
        const char *p = piece(id);
        if (p[0] == s[0] && strlen(p) == (size_t)n && !memcmp(p, s, n))
            return id;
    }
    return -1;
}

int tlm_encode(const char *text, int *tok, int max)
{
    int n = 0;
    char buf[2 * TLM_MAX_TOKEN_LEN + 2];
    if (max < 1)
        return 0;
    tok[n++] = TLM_BOS;
    if (!*text)
        return n;
    int sp = lookup(" ", 1); /* sentencepiece's dummy prefix */
    if (sp >= 0 && n < max)
        tok[n++] = sp;
    for (const unsigned char *c = (const unsigned char *)text; *c && n < max;) {
        int len = 1; /* one UTF-8 code point */
        while (len < 4 && (c[len] & 0xC0) == 0x80)
            len++;
        int id = lookup((const char *)c, len);
        if (id >= 0) {
            tok[n++] = id;
        } else {
            for (int i = 0; i < len && n < max; i++)
                tok[n++] = c[i] + 3; /* byte fallback: <0x00> is id 3 */
        }
        c += len;
    }
    for (;;) { /* merge the best-scoring adjacent pair until none merges */
        int best = -1, best_id = -1;
        int32_t best_score = INT32_MIN;
        for (int i = 0; i + 1 < n; i++) {
            const char *a = piece(tok[i]), *b = piece(tok[i + 1]);
            size_t la = strlen(a), lb = strlen(b);
            if (la + lb >= sizeof buf)
                continue;
            memcpy(buf, a, la);
            memcpy(buf + la, b, lb);
            int id = lookup(buf, (int)(la + lb));
            if (id >= 0 && tlm_vocab_score[id] > best_score) {
                best_score = tlm_vocab_score[id];
                best = i;
                best_id = id;
            }
        }
        if (best < 0)
            break;
        tok[best] = best_id;
        for (int i = best + 1; i + 1 < n; i++)
            tok[i] = tok[i + 1];
        n--;
    }
    return n;
}

const char *tlm_decode(int prev, int token)
{
    static char byte[2];
    const char *p = piece(token);
    if (prev == TLM_BOS && p[0] == ' ')
        p++;
    if (p[0] == '<' && p[1] == '0' && p[2] == 'x' && strlen(p) == 6 && p[5] == '>') {
        int v = 0;
        for (int i = 3; i < 5; i++) {
            char c = p[i];
            v = v * 16 + (c >= 'A' ? (c | 0x20) - 'a' + 10 : c - '0');
        }
        byte[0] = (char)v;
        return byte;
    }
    return p;
}
