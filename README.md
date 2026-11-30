# TinyLM: a language model on the fx-CG50

A gint add-in for the Casio fx-CG50 that writes children's stories with Andrej Karpathy's
**stories260K**, a 260,000-parameter Llama-2-style transformer trained on TinyStories (from
[tinyllamas](https://huggingface.co/karpathy/tinyllamas), MIT). You type the start of a
story, it writes the rest one token at a time.

![The start screen](docs/start.png) ![A story](docs/story.png)

*Both screenshots are from the emulator of
[hexbinoct/casio-cg50](https://github.com/hexbinoct/casio-cg50) running the real OS 3.60.*

| | |
|---|---|
| Model | dim 64, 5 layers, 8 heads (4 KV heads), FFN 172, vocabulary 512, context 512 |
| Weights | 259,328 matrix weights as int8, one scale per row: 266 KB in the add-in |
| RAM | KV cache 160 KB for 256 tokens (int16), activations a few KB |
| Arithmetic | integer only (the SH-4A has no FPU): 16.16 activations, int8 x int16 matmuls |

## Number formats (src/tinylm.c)

* activations int32 in 16.16; RMSNorm with an integer square root;
* matmul: the input vector is scaled to int16 by a power of two, multiplied by the int8
  row in an int32 accumulator, then by the row's scale (2^-24 units) in 64 bits;
* RoPE from a precomputed cos/sin table (Q14); exp() from a 257-entry 2^x table, which
  serves softmax, SiLU and the sampler;
* KV cache int16: keys Q9 (|k| < 64; the largest seen is 30), values Q12 (|v| < 8; seen 3.6);
* attention scores and the weighted sum of values stay in int32 (the softmax weights sum
  to one, so the sum cannot overflow).

Against llama2.c's float forward pass, with both fed the same tokens for 256 positions,
the most likely next token is the same at 250 of 256 positions (97.7%); the mean logit
error is 0.06 for logits of mean size 7.9. Greedy (temperature 0) stories follow the float
one for about 45 tokens, then take their own path. The rest of the error is the int8 weight
rounding; the attention formats make no difference (tried Q8-Q10 keys, Q12-Q13 values).

## Speed

**On the calculator: about 18 tokens/s** (the add-in's own running average, 2026-11-30).

The rest of this section is what the emulator predicted.

The bare-metal benchmark (below) counts SuperH instructions for a greedy story from
"Once upon a time":

| | instructions |
|---|---|
| encoding the prompt | 0.9 M |
| token at position 0 | 2.0 M |
| token at position 127 | 3.0 M |
| token at position 255 | 3.9 M (attention grows with the context) |
| mean over 256 tokens | 3.0 M |

The calculator runs OS code at about 45 M instructions/s (measured with the emulator against
the real calculator), which would make it **about 15 tokens/s** (up to 40 at the full
118 MHz).

The whole add-in on the real OS 3.60 in the emulator, at 70 M instructions/s, shows
24.5 tokens/s at token 139 and 20.4 at token 248, screen update included. Scaled to
45 M/s that is 13 to 16 tokens/s, so drawing each token costs little. The calculator does
better, about 18: at roughly 2.9 M instructions per token with the screen update, that is
some 50 M instructions/s. This tight integer loop runs faster than the OS code that the
45 M/s figure was measured on, and reading the 266 KB of weights from flash every token
costs little.

The matmul inner loop is 6 instructions per multiply-accumulate (`mov.w`, `mov.b`, `mul.l`,
`sts`, `add`, `dt`/`bf.s`). The SH's `mac.w @Rm+,@Rn+` would do it in one, with the weights
stored as int16 (532 KB in the add-in): the obvious next step if it needs to be faster.

Plans, a bigger model trained for the calculator first: [TODO.md](TODO.md).

## Building

With the fxSDK 2.11 / gint 2.11 toolchain (GCC 14.1). Ours comes either prebuilt (the
private fxprgm/cg-toolchain, unpacked into `~/.local`) or from the Docker image of
casio-cg50's `tools/fxsdk-docker`:

```sh
python convert.py      # downloads stories260K.bin + tok512.bin, writes src/model_data.[ch]
fxsdk build-cg         # TinyLM.g3a; or in Docker:
docker run --rm -v "$PWD:/work" fxsdk:latest fxsdk build-cg
```

`convert.py` needs only Python (no numpy). The model and the generated files are
git-ignored. `make_icons.py` redraws the two menu icons in `assets-cg/` (Pillow).

Copy `TinyLM.g3a` to the calculator's storage memory over USB (mass storage).

## Testing without the calculator

```sh
python check.py        # PC check, then the SuperH benchmark in the emulator
python check.py host   # PC part only
```

1. **PC build** (`host/tlm_host.c`, plain gcc): the same engine source, compared with a float
   reference (llama2.c's forward pass restated in C), plus a sample story.
2. **SuperH benchmark** (`bench/`): the engine built bare metal with `sh-elf-gcc` (no OS,
   no gint), loaded into the DRAM of the Go emulator from
   [hexbinoct/casio-cg50](https://github.com/hexbinoct/casio-cg50) by its
   `emu_go/tinylm_bench_probe_test.go`,
   which counts instructions per token. The engine is integer-only, so the SuperH build
   must produce exactly the PC build's tokens, and the test checks that. No firmware is
   needed for this. `check.py` looks for the emulator next to this checkout
   (`../casio-cg50` or `../cg50`, or `CG50_EMU`); without `sh-elf-gcc` on the PATH it
   compiles in Docker (`FXSDK_IMAGE`, default `fxsdk:latest`).

The add-in itself, in that emulator on the real OS: its C47 probe installs and launches any
add-in, presses keys and saves the screen to `$TMPDIR/cg50_c47_NN.png`. It needs your own
32 MB flash image and its save-state (`CG50_FLASH`, `CG50_STATE`; by default casio-cg50's
`os/flash_dump/`). From the casio-cg50 checkout, a whole story takes `wait:16`:

```sh
C47_G3A=../../tinylm-cg/TinyLM.g3a C47_KEYS="shot,EXE,wait:4,shot,wait:12,shot" \
  go -C emu_go test -tags probe -run 'TestC47$' -count=1 -v .
```

## Using it

* The keys type letters without ALPHA: the letters printed above the keys (X,θ,T = a,
  log = b, ... 0 = z). SHIFT makes the next letter a capital; [.] is a space, [×10^x] a
  full stop, [(−)] a comma; DEL erases, AC clears.
* F1 changes the temperature: 0 (always the same story), 0.5, 0.8 (default), 1.0.
* EXE writes; EXIT stops. Afterwards EXE writes another story from the same start. A story
  ends when the model ends it ("the end") or after 256 tokens ("256 tokens: full").
* An empty prompt lets the model start on its own (it nearly always picks "Once upon a time").

## Licence

MIT (LICENSE). The engine and the float reference follow llama2.c's `run.c` (Andrej Karpathy,
MIT); the stories260K weights and tokenizer, also MIT, are downloaded by `convert.py`, not
stored here.
