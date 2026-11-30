# TODO

## Train a small model of our own (~1-2M parameters)

stories260K runs at about 18 tokens/s on the calculator. Its stories are fluent sentence by
sentence but lose the thread quickly. The next published size, stories15M, does not fit
(15 MB as int8, with an add-in limit of 2 MB), and nothing is published in between. So we
train one ourselves with llama2.c's `train.py`, on TinyStories, with a small custom vocabulary
(`tinystories.py train_vocab`; stories260K uses 512 tokens).

**A starting configuration** (about 1.2M parameters, 1.2 MB as int8):

| dim | layers | heads / KV heads | head size | hidden | vocab | context |
|---|---|---|---|---|---|---|
| 128 | 6 | 8 / 4 | 16 | 344 | 1024 | 256 |

* Training takes a GPU an hour or two. Keep the classifier shared with the embedding:
  `convert.py` supports only that.
* **Expected speed:** about 4.6 times the work of stories260K, so roughly 4 tokens/s as the
  engine is now. With `mac.w` (below), about 10 tokens/s.

**What the engine needs first** (`src/tinylm.c`):

* `head_size <= 8` is asserted: the int32 attention score sums 8 products of a 13-bit query
  and a key below 2^14. Head size 16 needs a 12-bit query or an int64 sum.
* Matmul rows are limited to 516 inputs (an int8 x int16 row in an int32 accumulator).
  hidden 344 is fine; check again for anything larger.
* The weights go in the add-in, which the OS lists only up to 2 MB, so about 1.5M parameters
  is the ceiling for weights stored there. Beyond that, load them from a file in storage
  memory into the ~3.2 MB of DRAM the OS never touches (casio-cg50 RECON_NOTES, the DRAM map).
* KV cache: layers x context x KV dim x 4 bytes = 6 x 256 x 64 x 4 = 384 KB. That is too much
  for the add-in's 512 KB RAM next to everything else, so it would also move to the unused
  DRAM, or the context goes down to 128.
* Check the activation ranges (`k` < 64, `v` < 8) of the new model; `convert.py` could
  measure them and pick the formats.

**Done when:** `check.py` passes on the new model (argmax agreement with the float reference
around 97% or better, the SuperH tokens identical to the PC's), and it runs on the
calculator with stories that stay on topic noticeably longer.

## Faster matmuls with `mac.w`

The matmul inner loop is 6 instructions per multiply-accumulate. `mac.w @Rm+,@Rn+` does one
in a single instruction, but needs both operands as int16. So: store the weights as int16
(double the size), or widen each int8 row into a small int16 buffer first. That cuts the
matmul instructions about 3x, the most worthwhile change for a bigger model.
