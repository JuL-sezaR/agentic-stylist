# Decisions

## VLM backbone: `qwen3.5:9b` through Ollama (week 1)

Tested on an RTX 5080 Laptop GPU (16 GB), Ollama 0.40.21, with `scripts/bench_vlm.py`
(10 prompts: describe, choose settings, judge an edit; 1 to 3 images each).

| Model | Valid JSON | Average per call | VRAM |
|-------|-----------:|-----------------:|-----:|
| `qwen3.5:9b` (Q4_K_M) | 10/10 | 3.8 s | 5.8 GB |
| `qwen3-vl:8b` (Q4_K_M) | 9/10 | 18.3 s | 6.6 GB |
| Inkling 2 Mini (Unsloth UD-Q2_K_XL), stop strings fixed | 9/10 | 27.9 s | 9.7 GB |

The averages in this table include the failed calls, which ran long, so the 9/10 rows look slower
than their successful calls were. `bench_vlm.py` now averages successful calls only. The Inkling
row also needed a local `stop` option that the committed script does not set (see below).

**Why:** valid on every prompt, about five times faster than the next, and it leaves about 8.7 GB
for the other models (14.5 GB free minus 5.8 GB). Apache 2.0. Pulled from the official Ollama
library, model id `6488c96fa5fa` (check with `ollama list`).

**Not chosen:**
- `qwen3-vl:8b`: this tag is a thinking build and ignored `think: false`; on the failed prompt it
  reasoned until the context was full and returned nothing.
- Inkling 2 Mini (26B): slower by about 7 times, one prompt ran out of the 8192-token context while
  reasoning, and it takes about 4 GB more VRAM. See below.
- Qwen3.8-27B: 55.6 GB at full precision. No quantized build was tested.
- Inkling 2 Small: 594B parameters (394 GB), cannot run locally.
- Unquantized Qwen3-VL-8B through `transformers`: 17.5 GB of weights, more than the GPU holds.

**Found on the way:** Ollama's `format` fixes the JSON shape but not number limits (7/10 valid for
`qwen3.5:9b`, out-of-range values). `ask()` therefore also puts the schema in the prompt.

**Not shown by this test:** whether the answers are good. The images were unrelated sample photos.
`qwen3.5:9b` also returned the same exposure, contrast and saturation for three different
settings prompts, so week 2 (B2 on 10 dev images) must check that it reacts to the images.

### Inkling 2 Mini check

**Build:** `hf.co/unsloth/Inkling-2-Mini-GGUF:UD-Q2_K_XL` (9.1 GB plus 0.6 GB vision file). No
official build fits this GPU (official weights 19.5 GB, Ollama library tags 19 to 20 GB), so this is
a third-party quantization, an exception to the official-repos rule. It was the comfortable choice
with about 14.5 GB of VRAM free; the next one considered, UD-IQ3_XXS, is 11.7 GB.

**As downloaded it scored 0/10:** every reply was empty, because the imported stop strings include
`<|content_text|>`, which ends the reply at the first token. The row above was measured with
`"stop": ["<|content_model_end_sampling|>"]` added to the request options. `ask()` does not set this.

**Reasoning cannot be turned down here:** `think: false` had no effect and `think: "low"` was
rejected (HTTP 400).

Higher-precision quantizations and a larger context were not tested.
