/* TinyLM add-in: type the start of a story, the model writes the rest.
 *
 * The keyboard types letters without ALPHA (the letters printed above the keys: X,θ,T = a,
 * log = b, ... 0 = z), SHIFT makes the next letter a capital, [.] is a space, [x10^x] a
 * full stop, [(-)] a comma, DEL erases, EXE writes. F1 changes the temperature.
 * While writing: EXIT stops. Afterwards: EXE writes another story, EXIT edits the prompt. */
#include <gint/display.h>
#include <gint/keyboard.h>
#include <gint/rtc.h>
#include <string.h>
#include <stdio.h>
#include "tinylm.h"

#define MARGIN 6
#define LINE_H 12
#define TEXT_TOP 24
#define TEXT_BOTTOM (DHEIGHT - 20)
#define MAX_LINES 256

static char story[4096];
static int story_len;

static const int temps[] = { 0, 128, 205, 256 }; /* 0, 0.5, 0.8, 1.0 */
static const char *const temp_names[] = { "0 (always the same)", "0.5", "0.8", "1.0" };
static int temp_i = 2;

/* key -> letter, as printed above the key for ALPHA */
static int key_letter(int key)
{
    static const struct { int key; char c; } map[] = {
        { KEY_XOT, 'a' }, { KEY_LOG, 'b' }, { KEY_LN, 'c' }, { KEY_SIN, 'd' }, { KEY_COS, 'e' },
        { KEY_TAN, 'f' }, { KEY_FRAC, 'g' }, { KEY_FD, 'h' }, { KEY_LEFTP, 'i' }, { KEY_RIGHTP, 'j' },
        { KEY_COMMA, 'k' }, { KEY_ARROW, 'l' }, { KEY_7, 'm' }, { KEY_8, 'n' }, { KEY_9, 'o' },
        { KEY_4, 'p' }, { KEY_5, 'q' }, { KEY_6, 'r' }, { KEY_MUL, 's' }, { KEY_DIV, 't' },
        { KEY_1, 'u' }, { KEY_2, 'v' }, { KEY_3, 'w' }, { KEY_ADD, 'x' }, { KEY_SUB, 'y' },
        { KEY_0, 'z' }, { KEY_DOT, ' ' }, { KEY_EXP, '.' }, { KEY_NEG, ',' },
    };
    for (unsigned i = 0; i < sizeof map / sizeof *map; i++)
        if (map[i].key == key)
            return map[i].c;
    return 0;
}

static void header(const char *right)
{
    drect(0, 0, DWIDTH - 1, 17, C_RGB(4, 10, 20));
    dtext(MARGIN, 4, C_WHITE, "TinyLM - stories260K");
    if (right)
        dtext_opt(DWIDTH - MARGIN, 4, C_WHITE, C_NONE, DTEXT_RIGHT, DTEXT_TOP, right, -1);
}

static void footer(const char *text)
{
    drect(0, DHEIGHT - 17, DWIDTH - 1, DHEIGHT - 1, C_RGB(26, 26, 26));
    dtext(MARGIN, DHEIGHT - 13, C_BLACK, text);
}

/* Word-wrap story[] and draw the lines that fit, the last ones if it is too long. */
static void draw_story(void)
{
    static int starts[MAX_LINES], lens[MAX_LINES];
    int n = 0, i = 0, width = DWIDTH - 2 * MARGIN;
    while (i < story_len && n < MAX_LINES) {
        int nl = i;
        while (nl < story_len && story[nl] != '\n')
            nl++;
        char save = story[nl];
        story[nl] = 0;
        int end = drsize(story + i, NULL, width, NULL) - story;
        story[nl] = save;
        if (end < nl) { /* break at the last space that fits */
            int sp = end;
            while (sp > i && story[sp] != ' ')
                sp--;
            end = sp > i ? sp : (end > i ? end : i + 1);
        }
        starts[n] = i;
        lens[n] = end - i;
        n++;
        i = end;
        if (i < story_len && (story[i] == ' ' || story[i] == '\n'))
            i++;
    }
    int fit = (TEXT_BOTTOM - TEXT_TOP) / LINE_H;
    int first = n > fit ? n - fit : 0;
    for (int k = first; k < n; k++)
        dtext_opt(MARGIN, TEXT_TOP + (k - first) * LINE_H, C_BLACK, C_NONE, DTEXT_LEFT, DTEXT_TOP,
                  story + starts[k], lens[k]);
}

static void append(const char *s)
{
    for (; *s && story_len < (int)sizeof story - 1; s++) {
        unsigned char c = *s;
        if (c < 32 && c != '\n')
            continue;
        story[story_len++] = c >= 127 ? '?' : c;
    }
    story[story_len] = 0;
}

static uint32_t now_ticks(void)
{
    rtc_time_t t;
    rtc_get_time(&t);
    return ((t.hours * 60 + t.minutes) * 60 + t.seconds) * 128 + t.ticks;
}

/* Returns 0 at the model's end of story, 1 if stopped with EXIT, 2 when the context is full */
static int write_story(const char *prompt, uint32_t *rng)
{
    static int toks[TLM_SEQ];
    char status[64];
    int np = tlm_encode(prompt, toks, TLM_SEQ);
    int tok = toks[0], stopped = 0, pos;
    story_len = 0;
    story[0] = 0;
    uint32_t t0 = now_ticks();
    for (pos = 0; pos < TLM_SEQ - 1; pos++) {
        const int32_t *lg = tlm_forward(tok, pos);
        int next = pos + 1 < np ? toks[pos + 1] : tlm_sample(lg, temps[temp_i], rng);
        if (next == TLM_BOS)
            break;
        append(tlm_decode(tok, next));
        tok = next;

        uint32_t dt = now_ticks() - t0;
        int tps10 = dt ? (int)((pos + 1) * 1280 / dt) : 0;
        snprintf(status, sizeof status, "%d tokens  %d.%d/s", pos + 1, tps10 / 10, tps10 % 10);
        dclear(C_WHITE);
        header(status);
        draw_story();
        footer("[EXIT] stop");
        dupdate();

        key_event_t ev;
        while ((ev = pollevent()).type != KEYEV_NONE)
            if (ev.type == KEYEV_DOWN && ev.key == KEY_EXIT)
                stopped = 1;
        if (stopped)
            break;
    }
    return stopped ? 1 : pos >= TLM_SEQ - 1 ? 2 : 0;
}

int main(void)
{
    static char prompt[64] = "Once upon a time";
    int plen = strlen(prompt), caps = 0;
    uint32_t rng = now_ticks() * 2654435761u | 1;

    for (;;) {
        char line[96];
        dclear(C_WHITE);
        header(NULL);
        dtext(MARGIN, 30, C_BLACK, "Start of the story:");
        snprintf(line, sizeof line, "%s%s", prompt, caps ? "^" : "_");
        drect(MARGIN - 2, 46, DWIDTH - MARGIN, 64, C_RGB(28, 28, 31));
        dtext(MARGIN + 2, 50, C_BLACK, line);
        dtext(MARGIN, 80, C_BLACK, "Letters as for ALPHA (X,T = a ... 0 = z),");
        dtext(MARGIN, 94, C_BLACK, "SHIFT = capital, [.] space, [x10] full stop,");
        dtext(MARGIN, 108, C_BLACK, "[(-)] comma, DEL erases. Empty = any story.");
        snprintf(line, sizeof line, "Temperature: %s", temp_names[temp_i]);
        dtext(MARGIN, 130, C_BLACK, line);
        dtext(MARGIN, 160, C_RGB(12, 12, 12), "260K-parameter model (Karpathy's tinyllamas),");
        dtext(MARGIN, 174, C_RGB(12, 12, 12), "int8 weights, integer arithmetic only.");
        footer("[EXE] write   [F1] temperature   [MENU] quit");
        dupdate();

        /* SHIFT and ALPHA come back as keys, not as modifiers */
        key_event_t ev = getkey_opt(GETKEY_DEFAULT & ~(GETKEY_MOD_SHIFT | GETKEY_MOD_ALPHA), NULL);
        int c = key_letter(ev.key);
        if (ev.key == KEY_EXE) {
            for (;;) {
                int end = write_story(prompt, &rng);
                dclear(C_WHITE);
                header(end == 1 ? "stopped" : end == 2 ? "256 tokens: full" : "the end");
                draw_story();
                footer("[EXE] another story   [EXIT] change the start");
                dupdate();
                int k;
                do
                    k = getkey().key;
                while (k != KEY_EXE && k != KEY_EXIT);
                if (k == KEY_EXIT)
                    break;
            }
        } else if (ev.key == KEY_F1) {
            temp_i = (temp_i + 1) % 4;
        } else if (ev.key == KEY_SHIFT) {
            caps = !caps;
        } else if (ev.key == KEY_DEL) {
            if (plen)
                prompt[--plen] = 0;
        } else if (ev.key == KEY_ACON) {
            plen = 0;
            prompt[0] = 0;
        } else if (c && plen < (int)sizeof prompt - 1) {
            if (caps && c >= 'a' && c <= 'z')
                c -= 32;
            caps = 0;
            prompt[plen++] = c;
            prompt[plen] = 0;
        }
    }
}
