# CloudGoat Pixel Decoder (CPD)

A standalone, trunk-agnostic decoder for fixed-length **K-byte patch**
autoregressive models (default `K=3`: one RGB pixel per step).

Many byte-level models compress text into fixed-length patches — 3 bytes
as an "RGB pixel", or any other fixed `K` — and let a trunk (Transformer,
RNN, anything) emit one hidden state `h_t` per patch. The question CPD
answers is: **how should the next patch's bytes be predicted from `h_t`?**

The naive answer — `K` independent parallel heads — turns out to be the
single biggest bottleneck in such models (see
[`docs/TECH_REPORT.md`](docs/TECH_REPORT.md)): bytes inside a patch depend
strongly on each other, and independent heads cannot express that. CPD
instead predicts the patch as an intra-patch causal chain

```
p(b0 | h_t) * p(b1 | h_t, b0) * ... * p(b_{K-1} | h_t, b0..b_{K-2})
```

with a small byte-level decoder that has direct attention access to the
recent confirmed byte stream.

## How it works

```
trunk (any architecture)                CloudGoatPixelDecoder
-------------------------               ---------------------
patches ... P_{t-1}  P_t  ──► h_t ──┬──► r_head(h_t) ─────────────► b0   (first byte, direct)
                                     │
                                     └──► proj_c(RMSNorm(h_t))  (per-slot injection, c = 0..K-1)
                                                │
confirmed byte stream, shifted so each          ▼
position holds the byte just before      ┌──────────────────────────────┐
the one it predicts:                     │ 2 modern layers              │
                                         │ Pre-RMSNorm + SwiGLU +       │
 stream pos Kt+c holds b[Kt+c+K-1]       │ QK-Norm + byte-level RoPE    │
 (K=3 slots of patch t: [B_t, R, G]      │ causal sliding-window attn   │
  of the *next* patch)                   │ W = 24 bytes, band mask      │
                                         └──────────────────────────────┘
                                                │
                              readouts at Kt+1 .. Kt+K-1 ──► b1 .. b_{K-1}
```

Key properties:

- **Trunk-agnostic.** The only interface is `H [B, L, d_model]`, one hidden
  state per patch. Transformer, GRU, or anything else.
- **Independent dimensions.** `d_model` (trunk output) and `d_dec`
  (decoder internal width) are separate constructor arguments; slot
  projections are `Linear(d_model -> d_dec, bias=False)`.
- **General patch size.** `patch_size=K` for any `K >= 2` (default 3).
- **Byte-history access.** Unlike additive conditioning
  (`head(h + emb(prev_byte))`), the decoder attends directly over the
  last `window` confirmed bytes, so intra-patch dependencies are
  processed by attention, not squeezed through a vector sum.
- **Incremental generation.** A rolling sliding-window KV cache
  (`new_cache` / `prime` / `step_generate`) generates one patch in
  `K-1` small decoder passes; teacher-forced and incremental logits
  agree to ~2e-6.
- **Optional UTF-8 safety net.** `utf8_mask=True` restricts sampling to
  bytes allowed by a strict RFC 3629 state machine (no overlong forms,
  no surrogates, nothing above U+10FFFF).

## Quickstart

```bash
pip install -e .
```

```python
import torch
from cloudgoat_pixel_decoder import CloudGoatPixelDecoder

decoder = CloudGoatPixelDecoder(d_model=320, d_dec=320, patch_size=3)

H = trunk(pixels)                    # [B, L, d_model], any trunk
logits = decoder(H, pixels)          # [B, L-1, K, 256]; logits[:, t] predicts patch t+1
loss = torch.nn.functional.cross_entropy(
    logits.reshape(-1, 256), pixels[:, 1:].reshape(-1))
```

Mismatched dimensions, other patch sizes, and non-Transformer trunks
need no other changes:

```python
decoder = CloudGoatPixelDecoder(d_model=512, d_dec=256, patch_size=6)
gru = torch.nn.GRU(512, 512, num_layers=4, batch_first=True)
H, _ = gru(patch_embeddings)         # [B, L, 512]
logits = decoder(H, pixels_k6)       # [B, L-1, 6, 256]
```

Generation uses the incremental cache:

```python
cache = decoder.new_cache()
decoder.prime(cache, H_prompt, prompt_pixels)
patch, logits = decoder.step_generate(h_t, prev_last_byte, cache,
                                      temperature=0.8, top_k=40)
```

See [`examples/quickstart_minimal.py`](examples/quickstart_minimal.py) for
a complete train-and-generate example with GRU and Transformer trunks.

## Benchmarks

All numbers are held-out **bits per byte (BPB, lower is better)** from
10M-parameter models, parameter-matched to 10,278,736 ± 0.5% by adjusting
the trunk FFN intermediate width (SwiGLU inter), block 128 patches,
3 epochs, batch 32. Japanese: Aozora Bunko 30MB. English: TinyStories 30MB. Full conditions, per-channel BPB, speed,
VRAM, UTF-8 error counts, and phase-probe diagnostics are in
[`docs/TECH_REPORT.md`](docs/TECH_REPORT.md).

### Four decoder generations on the same strong trunk

Trunk: `concat_mlp` patch encoder + modern Transformer trunk
(RoPE + Pre-RMSNorm + SwiGLU + QK-Norm), Muon + WSD recipe, seed 0.

| Decoder | JA BPB | EN BPB |
|---|---:|---:|
| classic (independent parallel heads) | 2.1207 | 1.3035 |
| omnichain (PixelOmni-style additive chain) | 1.7736 | 1.0025 |
| local2 (1-layer classic local block) | 1.6035 | 0.7986 |
| **CPD (this package)** | **1.5905** | **0.7934** |

`omnichain` reproduces the current upstream PixelOmni decoder mechanism,
`logits_c = head_c(h + sum_{i<c} condition_i(byte_i))` with
`condition_i = Embedding(256, d_model)` and no norm, gate, or local
attention. Deviation, stated plainly: the upstream EOS/stop heads and
UTF-8 generation mask were omitted because the benchmark harness is a
continuous LM that measures UTF-8 errors separately; the additive-chain
mechanism itself is reproduced faithfully. Even so, CPD beats it by
0.183 BPB (JA) and 0.209 BPB (EN).

### Rescuing a weak trunk

Trunk: original Pixel-style `sum` input + classic trunk + AdamW, seed 0.
Only the decoder changes.

| Decoder | JA BPB | EN BPB |
|---|---:|---:|
| classic | 2.5634 | 1.9049 |
| local2 | 2.0640 | 1.2055 |
| **CPD** | **1.8697** | **1.0744** |

CPD on the weak trunk (JA 1.8697) beats even the strong trunk with
classic heads (JA 2.1207). Decoder conditioning, not trunk quality, is
the dominant factor.

### Non-Transformer trunk (GRU) and longer patches (K=6), Japanese, seed 0

| Setting | classic | local2 | **CPD** |
|---|---:|---:|---:|
| 4-layer GRU trunk (`d_model=512`, `d_dec=320`) | 2.3011 | — | **1.6847** |
| `K=6` patches (modern trunk, block 64 patches) | 2.6335 | 1.7222 | **1.6247** |

CPD's advantage grows with patch length (local2 gap: −0.013 at K=3 on
the strong trunk, −0.098 at K=6), although K=6 absolute BPB is worse
than K=3 because the trunk steps half as often per byte and the first
byte of each patch carries more load.

### Three-seed confirmation (Muon + WSD)

Strong trunk as above, 3 seeds × 2 languages. CPD-SWA-A is the design
shipped in this package; SWA-B adds cross-attention to trunk states,
B-Lite is a restricted variant.

| Variant | JA BPB | EN BPB |
|---|---:|---:|
| **CPD-SWA-A (this package)** | **1.5872 ± 0.0008** | 0.7947 ± 0.0009 |
| CPD-SWA-B (cross-attention) | 1.6103 ± 0.0009 | **0.7895 ± 0.0014** |
| CPD-SWA-B-Lite | 1.5916 ± 0.0013 | 0.7955 ± 0.0022 |
| local2 reference (seed 0) | 1.6033 | 0.7974 |

### Costs and limits (stated plainly)

- **Inference speed is the cost.** Eager batch-1 generation runs at
  ~0.63× the speed of local2 (86.1 vs 137.4 patches/s on the strong
  trunk), because each patch needs `K-1` passes through 2 decoder
  layers over a 3× longer byte stream. Training throughput is
  comparable to local2 (slightly faster on the strong trunk), peak
  VRAM is ~0.5 GiB smaller, and UTF-8 errors were 0 in every CPD run.
- The module-wide comparison (weak/strong/GRU/K=6/omnichain) is
  **seed 0 only**; the 3-seed result above covers the strong trunk.
- **First-byte prediction is the trunk's job.** Byte 0 comes straight
  from `h_t`; when the trunk is weak, it becomes the worst channel.
  CPD solves intra-patch dependency, not first-byte prediction.

## API

```python
CloudGoatPixelDecoder(
    d_model,              # trunk output dim
    d_dec=None,           # decoder internal dim (default: d_model)
    patch_size=3,         # K bytes per patch
    n_layers=2,           # decoder layers
    window=24,            # sliding-window width, in bytes
    n_heads=8,
    d_ff=None,            # SwiGLU intermediate (default ~1.6 * d_dec)
    theta=10000.0,        # RoPE base
    max_pos=8192,         # max stream position (K * patches)
    utf8_mask=False,      # RFC 3629 sampling mask by default
)
```

- `forward(hidden_states, target_pixels) -> logits [B, L-1, K, 256]`
  Teacher-forced. `logits[:, t]` is the distribution of patch `t+1`.
- `new_cache()` / `prime(cache, hidden_states, target_pixels)`
  Prime the incremental cache with a prompt.
- `step_generate(h_t, prev_last_byte, cache, temperature=0.0, top_k=0,
  generator=None, utf8_mask=None, teacher_patch=None)
  -> (patch [B, K], logits [B, K, 256])`
  Generate one patch. `teacher_patch` forces known bytes (for scoring /
  consistency checks); logits remain the model's own.
- `forward_incremental(hidden_states, target_pixels)`
  Teacher-forced logits through the cache path; must match `forward`.

## Tests

```bash
pip install -e ".[dev]"
pytest -v
```

The suite covers future-leakage (exact 0.00 differences), teacher-forcing
vs incremental-cache consistency (< 1e-4), mismatched `d_model`/`d_dec`,
`K=3`/`K=6`, an `nn.GRU` trunk, UTF-8 mask integration, and gradient flow.

## Acknowledgements and references

- [Summer110622](https://github.com/Summer110622)'s
  [Pixel](https://github.com/Summer110622/Pixel) and
  [PixelOmni](https://github.com/Summer110622/PixelOmni) —
  the RGB-pixel byte modelling this work started from, and the current
  upstream decoder CPD is benchmarked against.
- **MegaByte** and **BLT (Byte Latent Transformer)** — the patch-based
  byte modelling lineage whose local/global split inspired giving the
  local byte level real computation instead of parallel heads.
- [**Somme4096**](https://github.com/Somme4096) — compute for the
  experiments behind these benchmarks (Google Colab resources) was
  generously provided by [Somme4096](https://github.com/Somme4096).
  Thank you.

## License

MIT. See [LICENSE](LICENSE).
