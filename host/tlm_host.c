/* PC build of the TinyLM engine, for testing (check.py runs it).
 *
 *   tlm_host gen   <n> <temp_q8> <seed> [prompt]   generate text with the integer engine
 *   tlm_host check <model.bin> <n> [prompt]        integer vs float reference, teacher-forced
 *   tlm_host tokens <n> [prompt]                    greedy token ids, the loop of bench/bench.c
 *
 * The float reference is llama2.c's forward pass (run.c), restated here in float. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/tinylm.h"

/* ---- float reference ---- */
typedef struct { int dim, hid, nl, nh, nkv, vocab, seq; } Cfg;
static Cfg C;
static float *emb, *ra, *wq, *wk, *wv, *wo, *rf, *w1, *w2, *w3, *rfin;
static float *kc, *vc;

static void load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fread(&C, sizeof C, 1, f) != 1) exit(1);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f) - (long)sizeof C;
    fseek(f, sizeof C, SEEK_SET);
    float *d = malloc(sz);
    if (fread(d, 1, sz, f) != (size_t)sz) exit(1);
    fclose(f);
    int kvd = C.dim * C.nkv / C.nh;
    emb = d; d += C.vocab * C.dim;
    ra = d; d += C.nl * C.dim;
    wq = d; d += C.nl * C.dim * C.dim;
    wk = d; d += C.nl * kvd * C.dim;
    wv = d; d += C.nl * kvd * C.dim;
    wo = d; d += C.nl * C.dim * C.dim;
    rf = d; d += C.nl * C.dim;
    w1 = d; d += C.nl * C.hid * C.dim;
    w2 = d; d += C.nl * C.dim * C.hid;
    w3 = d; d += C.nl * C.hid * C.dim;
    rfin = d;
    kc = calloc((size_t)C.nl * C.seq * kvd, sizeof(float));
    vc = calloc((size_t)C.nl * C.seq * kvd, sizeof(float));
}

static void rms(float *o, const float *x, const float *w, int n)
{
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) o[i] = w[i] * (ss * x[i]);
}

static void mm(float *y, const float *x, const float *w, int n, int d)
{
    for (int i = 0; i < d; i++) {
        float v = 0;
        for (int j = 0; j < n; j++) v += w[i * n + j] * x[j];
        y[i] = v;
    }
}

static float *fforward(int tok, int pos)
{
    static float x[1024], xb[1024], xb2[1024], hb[4096], hb2[4096], q[1024], att[4096], lg[32000];
    int dim = C.dim, kvd = dim * C.nkv / C.nh, hs = dim / C.nh, kvm = C.nh / C.nkv;
    memcpy(x, emb + tok * dim, dim * sizeof(float));
    for (int l = 0; l < C.nl; l++) {
        rms(xb, x, ra + l * dim, dim);
        float *k = kc + ((size_t)l * C.seq + pos) * kvd, *v = vc + ((size_t)l * C.seq + pos) * kvd;
        mm(q, xb, wq + l * dim * dim, dim, dim);
        mm(k, xb, wk + l * dim * kvd, dim, kvd);
        mm(v, xb, wv + l * dim * kvd, dim, kvd);
        for (int i = 0; i < dim; i += 2) {
            float fr = 1.0f / powf(10000.0f, (i % hs) / (float)hs), val = pos * fr;
            float c = cosf(val), s = sinf(val);
            for (int r = 0; r < (i < kvd ? 2 : 1); r++) {
                float *vec = r ? k : q, a = vec[i], b = vec[i + 1];
                vec[i] = a * c - b * s;
                vec[i + 1] = a * s + b * c;
            }
        }
        for (int h = 0; h < C.nh; h++) {
            float mx = -1e30f, sum = 0;
            for (int t = 0; t <= pos; t++) {
                float *kk = kc + ((size_t)l * C.seq + t) * kvd + (h / kvm) * hs, sc = 0;
                for (int i = 0; i < hs; i++) sc += q[h * hs + i] * kk[i];
                att[t] = sc / sqrtf(hs);
                if (att[t] > mx) mx = att[t];
            }
            for (int t = 0; t <= pos; t++) sum += att[t] = expf(att[t] - mx);
            for (int i = 0; i < hs; i++) xb[h * hs + i] = 0;
            for (int t = 0; t <= pos; t++) {
                float *vv = vc + ((size_t)l * C.seq + t) * kvd + (h / kvm) * hs;
                for (int i = 0; i < hs; i++) xb[h * hs + i] += att[t] / sum * vv[i];
            }
        }
        mm(xb2, xb, wo + l * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) x[i] += xb2[i];
        rms(xb, x, rf + l * dim, dim);
        mm(hb, xb, w1 + l * dim * C.hid, dim, C.hid);
        mm(hb2, xb, w3 + l * dim * C.hid, dim, C.hid);
        for (int i = 0; i < C.hid; i++) hb[i] = hb[i] / (1.0f + expf(-hb[i])) * hb2[i];
        mm(xb, hb, w2 + l * dim * C.hid, C.hid, dim);
        for (int i = 0; i < dim; i++) x[i] += xb[i];
    }
    rms(x, x, rfin, dim);
    mm(lg, x, emb, dim, C.vocab);
    return lg;
}

static int argmaxf(const float *v, int n)
{
    int b = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

static void put(int prev, int tok)
{
    const char *p = tlm_decode(prev, tok);
    if (p[0] && !p[1] && (unsigned char)p[0] < 32 && p[0] != '\n') return;
    fputs(p, stdout);
}

int main(int argc, char **argv)
{
    static int toks[TLM_SEQ];
    if (argc >= 5 && !strcmp(argv[1], "gen")) {
        int n = atoi(argv[2]), temp = atoi(argv[3]);
        uint32_t rng = (uint32_t)strtoul(argv[4], 0, 0);
        int np = tlm_encode(argc > 5 ? argv[5] : "", toks, TLM_SEQ);
        int tok = toks[0], prev = 0;
        if (n > TLM_SEQ) n = TLM_SEQ;
        for (int pos = 0; pos < n; pos++) {
            const int32_t *lg = tlm_forward(tok, pos);
            int next = pos + 1 < np ? toks[pos + 1] : tlm_sample(lg, temp, &rng);
            if (next == TLM_BOS) break;
            put(tok, next);
            prev = tok;
            tok = next;
        }
        (void)prev;
        putchar('\n');
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "tokens")) { /* the same loop as bench/bench.c */
        int n = atoi(argv[2]);
        int np = tlm_encode(argc > 3 ? argv[3] : "", toks, 64);
        int tok = toks[0];
        if (n > TLM_SEQ) n = TLM_SEQ;
        for (int pos = 0; pos < n; pos++) {
            const int32_t *lg = tlm_forward(tok, pos);
            int next = pos + 1 < np ? toks[pos + 1] : tlm_sample(lg, 0, 0);
            printf("%d\n", next);
            tok = next;
        }
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "check")) {
        load(argv[2]);
        int n = atoi(argv[3]);
        int np = tlm_encode(argc > 4 ? argv[4] : "", toks, TLM_SEQ);
        if (n > TLM_SEQ) n = TLM_SEQ;
        /* teacher forcing: both engines see the integer engine's greedy tokens */
        int tok = toks[0], agree = 0, steps = 0;
        double maxd = 0, sumd = 0, sumref = 0;
        for (int pos = 0; pos < n; pos++) {
            const int32_t *lg = tlm_forward(tok, pos);
            float *fl = fforward(tok, pos);
            for (int i = 0; i < TLM_VOCAB; i++) {
                double d = fabs(lg[i] / 65536.0 - fl[i]);
                if (d > maxd) maxd = d;
                sumd += d;
                sumref += fabs(fl[i]);
            }
            int ti = tlm_sample(lg, 0, 0), tf = argmaxf(fl, TLM_VOCAB);
            agree += ti == tf;
            steps++;
            int next = pos + 1 < np ? toks[pos + 1] : ti;
            if (next == TLM_BOS) break;
            tok = next;
        }
        printf("positions %d  argmax agrees %d (%.1f%%)  logit |err| max %.4f mean %.5f (mean |logit| %.3f)\n",
               steps, agree, 100.0 * agree / steps, maxd, sumd / (steps * TLM_VOCAB),
               sumref / (steps * TLM_VOCAB));
        /* free-running float greedy, for the side-by-side text (the caches are overwritten) */
        tok = toks[0];
        int prev = 0;
        printf("float greedy: ");
        for (int pos = 0; pos < n; pos++) {
            float *fl = fforward(tok, pos);
            int next = pos + 1 < np ? toks[pos + 1] : argmaxf(fl, TLM_VOCAB);
            if (next == TLM_BOS) break;
            put(tok, next);
            prev = tok;
            tok = next;
        }
        (void)prev;
        putchar('\n');
        return 0;
    }
    fprintf(stderr, "usage: tlm_host gen <n> <temp_q8> <seed> [prompt] | tokens <n> [prompt] | check <model.bin> <n> [prompt]\n");
    return 2;
}
