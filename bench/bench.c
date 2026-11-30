/* TinyLM benchmark for the emulator, bare metal (crt0.S, link.ld; build with ../check.py).
   Greedy-generates from a fixed prompt; the Go test (casio-cg50: emu_go/tinylm_bench_probe_test.go)
   stops at bench_tick() after every token to count instructions, then checks the tokens
   against the PC build's (tlm_host tokens). */
#include <stddef.h>
#include "tinylm.h"

#define N_TOKENS 256
static const char prompt[] = "Once upon a time";

int bench_tokens[N_TOKENS];
volatile int bench_count;

/* the Go test sets a breakpoint here */
void __attribute__((noinline)) bench_tick(int pos) { bench_count = pos; }

void bench_main(void)
{
	static int toks[64];
	int np = tlm_encode(prompt, toks, 64);
	int tok = toks[0];
	bench_tick(-1);
	for (int pos = 0; pos < N_TOKENS; pos++) {
		const int32_t *lg = tlm_forward(tok, pos);
		int next = pos + 1 < np ? toks[pos + 1] : tlm_sample(lg, 0, 0);
		bench_tokens[pos] = next;
		bench_tick(pos);
		tok = next;
	}
}

/* the few libc calls tinylm.c makes */
void *memcpy(void *d, const void *s, size_t n)
{
	char *a = d;
	const char *b = s;
	while (n--) *a++ = *b++;
	return d;
}
void *memset(void *d, int c, size_t n)
{
	char *a = d;
	while (n--) *a++ = (char)c;
	return d;
}
int memcmp(const void *x, const void *y, size_t n)
{
	const unsigned char *a = x, *b = y;
	for (; n; n--, a++, b++)
		if (*a != *b) return *a - *b;
	return 0;
}
size_t strlen(const char *s)
{
	const char *p = s;
	while (*p) p++;
	return (size_t)(p - s);
}
/* GCC's trap for paths it proves undefined (pos < 0 would divide by zero) */
void abort(void)
{
	for (;;) {}
}
