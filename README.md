# CloudGoat Pixel Decoder (CPD)

A standalone, general-purpose decoder module for fixed-length
**byte-patch models** — autoregressive models whose trunk emits one state
per fixed-length **K-byte patch** (default `K=3`: one RGB pixel per step).
The name reflects its Pixel-style origin; the interface itself is for
fixed-length byte-patch models generally.

Many byte-level models compress text into fixed-length patches — 3 bytes
as an "RGB pixel", or any other fixed `K` — and let a trunk emit one hidden
state `h_t` per patch. The question CPD answers is: **how should the next
patch's bytes be predicted from `h_t`?**

The naive answer is `K` independent parallel heads. In our
parameter-matched experiments on Pixel-style fixed-patch models, the
decoder was the largest remaining bottleneck we measured (see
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

- **Interface-level trunk-agnostic.** The only interface is
  `H [B, L, d_model]`, one hidden state per patch. It has been tested with
  Transformer and GRU trunks; other trunk types use the same interface but
  were not benchmarked here.
- **Independent dimensions.** `d_model` (trunk output) and `d_dec`
  (decoder internal width) are separate constructor arguments; slot
  projections are `Linear(d_model -> d_dec, bias=False)`.
- **General patch size.** `patch_size=K` for any `K >= 2` (default 3).
- **Byte-history access.** Unlike the omnichain-style additive chain
  (`head(h + emb(prev_byte))`), the decoder attends directly over the
  last `window` confirmed bytes, so intra-patch dependencies are
  processed by attention, not squeezed through a vector sum. Byte-history
  access itself is not unique to CPD: MegaByte cross-patch attention, BLT,
  and AU-Net also expose earlier bytes to local computation (see
  [Related work](#related-work)).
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

### Decoder comparison on the same strong trunk

Trunk: `concat_mlp` patch encoder + modern Transformer trunk
(RoPE + Pre-RMSNorm + SwiGLU + QK-Norm), Muon + WSD recipe, seed 0.

| Decoder | JA BPB | EN BPB |
|---|---:|---:|
| classic (independent parallel heads) | 2.1207 | 1.3035 |
| omnichain (PixelOmni-style additive chain) | 1.7736 | 1.0025 |
| local2 (our earlier 1-layer classic local block) | 1.6035 | 0.7986 |
| CPD (this package) | 1.5905 | 0.7934 |
| **MegaByte-style local decoder** | **1.5669** | **0.7877** |

`omnichain` reproduces the current upstream PixelOmni decoder mechanism,
`logits_c = head_c(h + sum_{i<c} condition_i(byte_i))` with
`condition_i = Embedding(256, d_model)` and no norm, gate, or local
attention. Deviation, stated plainly: the upstream EOS/stop heads and
UTF-8 generation mask were omitted because the benchmark harness is a
continuous LM that measures UTF-8 errors separately; the additive-chain
mechanism itself is reproduced faithfully. Even so, CPD beats it by
0.183 BPB (JA) and 0.209 BPB (EN).

The MegaByte-style row is a follow-up comparison, not a claim that CPD has
the best BPB. It adapts MegaByte's slot-sliced global state, shared
projection, previous-byte embedding addition, patch-local Transformer, and
cross-patch attention to `K=3` (`D_G=106`, `D_L=160`, 10 local layers,
`r=3`; adaptation details are in the technical report). At matched total
parameters and seed 0, it beats CPD by 0.0236 BPB (JA) and 0.0057 BPB (EN),
and on every R/G/B channel. CPD's measured advantages are instead speed,
memory, and modularity: inference 86.1 vs 33.0 patches/s (2.6×), training
309,415 vs 230,094 B/s on Japanese (1.34×), and 0.86 vs 1.13 GiB peak VRAM.
Parameter count was matched; compute was not.

### Rescuing a weak trunk

Trunk: original Pixel-style `sum` input + classic trunk + AdamW, seed 0.
Only the decoder changes.

| Decoder | JA BPB | EN BPB |
|---|---:|---:|
| classic | 2.5634 | 1.9049 |
| local2 | 2.0640 | 1.2055 |
| **CPD** | **1.8697** | **1.0744** |

CPD on the weak trunk (JA 1.8697) beats even the strong trunk with
classic heads (JA 2.1207). In these measured settings, replacing weak
decoder conditioning mattered more than the tested trunk upgrade.

### Non-Transformer trunk (GRU) and longer patches (K=6), Japanese, seed 0

| Setting | classic | local2 | **CPD** |
|---|---:|---:|---:|
| 4-layer GRU trunk (`d_model=512`, `d_dec=320`) | 2.3011 | — | **1.6847** |
| `K=6` patches (modern trunk, block 64 patches) | 2.6335 | 1.7222 | **1.6247** |

Among the decoders tested in these two settings, CPD's advantage over
local2 grows with patch length (−0.013 at K=3 on the strong trunk,
−0.098 at K=6), although K=6 absolute BPB is worse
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

- **Inference speed is a cost relative to shallow heads.** Eager batch-1
  generation runs at ~0.63× the speed of local2 (86.1 vs 137.4 patches/s
  on the strong trunk), because each patch needs `K-1` passes through 2
  decoder layers over a 3× longer byte stream. Against the deeper
  MegaByte-style local decoder above, however, CPD inference is 2.6×
  faster. Training throughput is comparable to local2 (slightly faster on
  the strong trunk), peak VRAM is ~0.5 GiB smaller than local2, and UTF-8
  errors were 0 in the shipped SWA-A runs reported here.
- The module-wide comparison (weak/strong/GRU/K=6/omnichain/MegaByte-style)
  is **seed 0 only**; the 3-seed result above covers the strong trunk.
  The MegaByte-style adaptation also has design freedom (`D_G`, `D_L`,
  local depth, and `r` were chosen from the paper's ratios), so its exact
  margin should not be read as a universal constant.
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

## Related work

CPD combines known ingredients rather than introducing byte-level local
computation itself. The closest lines of work differ as follows:

- **MegaByte** ([arXiv:2305.07185](https://arxiv.org/abs/2305.07185)) —
  fixed patches with slot-sliced global states, shared projection,
  previous-byte embedding addition, a patch-local Transformer, and optional
  cross-patch attention; CPD instead separates byte 0 as a direct readout,
  uses per-slot projections of one `h_t`, and runs SWA over a shifted
  continuous byte stream.
- **BLT** ([arXiv:2412.09871](https://arxiv.org/abs/2412.09871)) — variable
  entropy patches and a local decoder conditioned by cross-attention; CPD
  uses fixed patches and additive per-slot injection.
- **Bolmo** ([arXiv:2512.15586](https://arxiv.org/abs/2512.15586)) —
  byteifies an existing subword LLM and additively depools patch states;
  CPD is a standalone decoder for fixed-length byte-patch models, with
  independent `d_model`/`d_dec` and slot-specific projections.
- **AU-Net** ([arXiv:2506.14761](https://arxiv.org/abs/2506.14761)) —
  hierarchical pooling/upsampling with position-specific linear maps
  (Multi-Linear Upsampling); CPD applies slot-specific projections inside
  a causal byte-stream decoder rather than an integrated hierarchy.
- **DeepSeek-V3 sequential MTP**
  ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) — preserves a
  causal chain across predicted tokens and combines RMSNormed states with
  embeddings by projection; CPD uses a related conditioning form for bytes
  inside fixed patches, not multi-token prediction heads.
- **Scratchpad Patching**
  ([arXiv:2605.09630](https://arxiv.org/abs/2605.09630)) — identifies
  patch lag from stale patch representations; CPD's phase probe instead
  measures how the same byte group changes BPB by landing slot and isolates
  readout degradation in a weak local block.

## Acknowledgements and references

- [Summer110622](https://github.com/Summer110622)'s
  [Pixel](https://github.com/Summer110622/Pixel) and
  [PixelOmni](https://github.com/Summer110622/PixelOmni) —
  the RGB-pixel byte modelling this work started from, and the current
  upstream decoder CPD is benchmarked against.
- **MegaByte** and **BLT (Byte Latent Transformer)** — prior patch-based
  byte-modelling systems with real local byte computation; see
  [Related work](#related-work) for the differences and the matched-parameter
  MegaByte-style comparison.
- [**Somme4096**](https://github.com/Somme4096) — compute for the
  experiments behind these benchmarks (Google Colab resources) was
  generously provided by [Somme4096](https://github.com/Somme4096).
  Thank you.

## License

MIT. See [LICENSE](LICENSE).
