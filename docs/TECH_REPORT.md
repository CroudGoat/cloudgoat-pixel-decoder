# CloudGoat Pixel Decoder — Technical Report

How a phase probe exposed a structural decoder bottleneck in fixed-length
byte-patch models, and how CPD (CloudGoat Pixel Decoder) — a standalone,
general-purpose decoder module for fixed-length byte-patch models —
removes that measured bottleneck. The name reflects its Pixel-style
origin; the interface is not Pixel-specific.

All experiments were run in December 2026 on 10M-parameter models unless
stated otherwise. BPB = held-out bits per byte (lower is better).
Japanese data: Aozora Bunko, 30MB train / 507,067-byte held-out.
English data: TinyStories, 30MB train / 162,958-byte held-out.
Common setup: block 128 patches (384 bytes), batch 32, 3 epochs,
parameter-matched to 10,278,736 ± 0.5% by adjusting the trunk FFN
intermediate width (SwiGLU inter; hidden size fixed at 320), so
decoder variants differ in structure, not size.

---

## 1. Background: pixels, patches, and where bytes get predicted

Pixel-style models group raw UTF-8 bytes into fixed-length patches —
classically 3 bytes read as an RGB pixel — embed each patch into one
trunk position, and run a causal trunk over patches. This shortens the
attention sequence 3×, but it creates a new problem at the output side:
from one trunk state `h_t`, the model must produce the next patch's
3 bytes, which are strongly dependent on each other (in Japanese text,
the 2nd and 3rd bytes of a character are nearly determined by the 1st).

The comparison in this report separates upstream designs, our earlier
design, and an established local-decoder baseline:

1. **classic** — `K` independent parallel heads on `h_t`. This is the old
   Pixel design, not the current upstream decoder. Byte dependencies
   inside a patch are unexpressible.
2. **omnichain** — additive embedding chain, the current upstream
   PixelOmni decoder: `logits_c = head_c(h + Σ_{i<c} condition_i(byte_i))`,
   `condition_i = Embedding(256, d_model)`. Conditioning exists, but it
   is a single vector addition: no norm, no gate, no attention, and no
   access to byte history beyond what `h_t` already summarised and the
   preceding in-patch byte embeddings.
3. **local2** — our own earlier design, not an upstream system: byte 0
   straight from `h_t`, bytes 1..K−1 from a 1-layer classic local block
   (Pre-LayerNorm + GELU) over a length-K sequence
   `[h_t, emb(b0), emb(b1)]`, independent per patch.
4. **MegaByte-style** — an adaptation of MegaByte's patch-local decoder:
   slot-sliced global states, a shared projection, previous-byte embedding
   addition, a patch-local Transformer, and cross-patch attention. This is
   the established strong local-decoder baseline added in Section 6.4.

CPD is another byte-level decoder design (Section 4), not the first use
of local byte computation. Its distinguishing combination is a direct
byte-0 readout, per-slot projections of one trunk state, and SWA over a
shifted continuous byte stream, packaged with independent dimensions and
general `K`.

## 2. The bottleneck-decoder problem (phase probe)

The problem was found by a diagnostic, not by staring at loss curves.

**Phase probe protocol.** Take held-out text chunks. Prepend 0, 1, 2, or
3 space bytes, shifting every text byte's phase (its position mod 3,
i.e. which channel R/G/B it lands in) while keeping the byte multiset
identical. Score the same body bytes under each offset and group them by
their *original* position mod 3. The group of original mod-3 = 2 bytes
(third bytes, mostly Japanese character-final bytes) can then be tracked
as it lands in R (offset 1), G (offset 2), or B (offset 0/3). If the
decoder treats channels symmetrically, its BPB should not depend on
where it lands. (Sanity: offset-0 overall BPB matched the standard
evaluation exactly; offsets 0 and 3 share a phase and differed by
≤ 0.006 BPB.)

**Finding 1 — the trunk absorbs phase; there is no phase loss to
recover.** Shifting phase changed overall BPB by at most +0.011 across
10M/100M models × Aozora/FineWeb-2 held-outs, and usually improved it
slightly. Hidden states stay phase-separated (final-layer cosine
0.05–0.12 between phases, vs 0.95–1.00 for same-phase controls): the
model handles each phase with phase-specific representations plus
readout rather than converging to a phase-invariant representation.
Training on a continuous byte stream cut into blocks means all phases
appear at all positions, so this is expected in hindsight.

**Finding 2 — the decoder is asymmetric, and B pays for it.** For the
original mod-3 = 2 byte group in the 10M local2 model (Aozora):

| Lands in | R (off 1) | G (off 2) | B (off 0) | B (off 3) | Gap B − R |
|---|---:|---:|---:|---:|---:|
| BPB | 1.8303 | 1.8537 | 1.9152 | 1.9158 | **+0.0849** |

The same bytes are ~0.09 BPB worse purely for landing in channel B —
despite B having the *most* conditioning (both R and G known). Per-channel
BPB was monotonic R < G < B in every 100M run as well. The asymmetry is
structural in local2: R is read straight from `h_t`, while G and B pass
through a single classic local block in which the trunk state is
degraded before readout. The better-conditioned byte gets the worse
representation. We call this the **bottleneck-decoder problem**.

This also bounds the prize: if B could be predicted at R's level, the
recoverable gain is on the order of 0.09 BPB on one third of bytes
(~0.03 overall) at 10M scale, before any other improvement.

## 3. First ablation: is it structural? (AdamW, seed 0)

Four decoders on the same strong trunk (`concat_mlp` patch encoder +
modern trunk: RoPE, Pre-RMSNorm, SwiGLU, QK-Norm), AdamW recipe
(lr 0.002, cosine, batch 32):

- **local2** — existing design (above).
- **CPD-Modern** — local block modernised (Pre-RMSNorm + SwiGLU +
  QK-Norm + RoPE) and deepened to 2 layers; still length-K, per-patch
  independent, no byte-stream attention.
- **CPD-SWA-A** — byte-stream decoder with slot condition injection
  (Section 4).
- **CPD-SWA-B** — SWA-A plus per-layer causal cross-attention to trunk
  states `H`. (In this first run B shared A's decoder module and
  therefore also included slot injection; see Section 5.)

Pre-gates, all passed before training: parameter match ≤ 0.026%,
future-leakage max difference exactly 0.00, teacher-forcing vs
incremental generation agreement ≤ 2.03e-06.

| Decoder | JA BPB | JA R/G/B | EN BPB | EN R/G/B | Phase gap |
|---|---:|---|---:|---|---:|
| local2 | 1.6441 | 1.6369 / 1.6390 / 1.6566 | 0.8647 | 0.8346 / 0.8618 / 0.8977 | +0.0523 |
| CPD-Modern | 1.6279 | 1.6407 / 1.6276 / 1.6155 | 0.8553 | 0.8383 / 0.8525 / 0.8752 | +0.0024 |
| CPD-SWA-A | **1.6159** | 1.6390 / 1.6154 / 1.5932 | 0.8528 | 0.8485 / 0.8434 / 0.8666 | +0.0063 |
| CPD-SWA-B | 1.6168 | 1.6438 / 1.6148 / **1.5917** | **0.8333** | 0.8500 / **0.8208** / 0.8290 | −0.0104 |

(Phase gap = original mod-3 = 2 group, B-landing minus R-landing BPB,
Aozora probe; local2 retrained in this experiment: +0.0523.)

**Verdict: structural.** CPD-Modern changed nothing but the local
block's modernity and depth — the readout asymmetry remained — yet the
phase gap collapsed from +0.0523 to +0.0024 (−96%), mostly by B
improving (1.8851 → 1.8438 on the probe group). The third byte was
never intrinsically hard; the 1-layer classic block was degrading `h`.
SWA-A additionally gave the best JA BPB, fastest training, and smallest
VRAM; SWA-B was best on EN and reversed the gap.

## 4. CPD design (CPD-SWA-A, as shipped)

```
p(b0 | h_t) * p(b1 | h_t, b0) * ... * p(b_{K-1} | h_t, b0..b_{K-2})
```

Figure 1 summarises the data flow.

![Figure 1. CPD (K=3): byte 0 is read straight from `h_t`; bytes
1..K-1 are read from a 2-layer causal SWA decoder over the continuous
byte stream shifted right by one byte, with per-slot injection
`proj_c(RMSNorm(h_t))` carrying trunk context into every
position.](figures/fig1_architecture_en.png)

- **Byte 0** is predicted straight from the trunk state:
  `logits_0 = r_head(h_t)`, `r_head: d_model -> 256`. It never passes
  through the decoder blocks, so it cannot be degraded by them.
- **Bytes 1..K−1** come from a 2-layer modern decoder over a continuous
  byte stream. Stream position `Kt + c` holds confirmed byte
  `b[Kt + c + (K−1)]` — for K=3 the slots of patch `t` are
  `[B_t, R_{t+1}, G_{t+1}]` — i.e. each position holds the byte
  immediately before the one its readout predicts. The last `K−1`
  slots of a finite sequence are filler id 256. Readouts at positions
  `Kt+1 .. Kt+K−1` predict bytes `1..K−1` of patch `t+1` through
  per-slot heads `gb_heads[c]: d_dec -> 256`.
- **Slot condition injection.** Position `Kt + c` additionally receives
  `proj_c(RMSNorm(h_t))`, with a separate `proj_c: d_model -> d_dec`
  (bias-free) per slot `c`. Note the slot index is the position within
  the patch, not the channel of the byte stored there. This is how
  trunk context enters every decoder position, in place of
  cross-attention.
- **Blocks.** Pre-RMSNorm + SwiGLU + QK-Norm + byte-level RoPE, causal
  sliding-window self-attention with window `W = 24` bytes and a static
  band mask (`0 <= i - j < W`), no unfold. The decoder therefore sees
  the actual last 24 confirmed bytes — byte history is attended to
  directly, not reconstructed from `h_t`.
- **Generalisation.** `d_model` and `d_dec` are independent;
  `patch_size=K`, layer count, window, head count, and FFN width are
  constructor arguments. The shipped module differs from the
  experiment-internal SWA-A in exactly one respect: `proj_c` bias was
  removed (960 parameters at K=3, d_dec=320), with no visible BPB
  change (JA 1.5905 seed 0 vs the 3-seed mean 1.5872 ± 0.0008 below).
- **Generation.** Rolling SWA KV cache capped at `window` entries.
  The first decoder pass of a patch feeds two stream elements (previous
  patch's last byte + confirmed byte 0); later passes feed one each —
  `K−1` passes per patch. Teacher-forced vs incremental logits agree
  to ~2e-6 across all tested configurations (mismatched dims, K=3/K=6,
  GRU trunk); leakage differences are exactly 0.00.
- **UTF-8 mask (optional).** Sampling can be restricted by a strict
  RFC 3629 state machine (second-byte ranges for E0/ED/F0/F4 included),
  with per-row state folded over prompt and generated bytes. In
  practice the shipped SWA-A form needed it least: its reported runs
  below had 0 UTF-8 errors, greedy and sampling, mask off.

## 5. Final configuration comparison (Muon + WSD, 3 seeds)

Recipe upgraded to Muon + WSD (lr 0.002, warmup 5% / stable 75% /
decay 20%); 3 seeds × 2 languages × 3 variants = 18 runs. Inference
measured fairly for all variants: KV-cached trunk (one trunk step per
patch) + incremental decoder, eager. One deliberate non-continuity:
this time SWA-B is injection-free per its spec (cross-attention only),
unlike the first ablation where it also had slot injection — its
numbers are therefore not directly comparable to Section 3's B.

Variants: **A** = slot injection only (shipped). **B** = no injection,
causal cross-attention to all `H` in both layers. **B-Lite** = slot
injection + cross-attention in layer 2 only, restricted to the last
8 patches.

Japanese:

| Variant | BPB | R / G / B | Train B/s | VRAM | Infer b1/b8 px/s | UTF-8 err g/s |
|---|---:|---|---:|---:|---|---:|
| **SWA-A** | **1.5872 ± 0.0008** | 1.6156 / 1.5812 / 1.5649 | **300,243** | 0.86 GiB | **88.1 / 86.5** | 0 / 0 |
| SWA-B | 1.6103 ± 0.0009 | 1.6250 / 1.6165 / 1.5894 | 265,202 | 0.93 GiB | 79.4 / 76.9 | 0 / 0 |
| SWA-B-Lite | 1.5916 ± 0.0013 | 1.6223 / 1.5848 / 1.5676 | 275,163 | 0.90 GiB | 81.3 / 80.0 | 0 / 0 (one seed 0/1) |
| local2 ref (seed 0) | 1.6033 | — | — | — | 130.4 / 126.3 | — |

English:

| Variant | BPB | R / G / B | Train B/s | VRAM | Infer b1/b8 px/s | UTF-8 err g/s |
|---|---:|---|---:|---:|---|---:|
| SWA-A | 0.7947 ± 0.0009 | 0.7944 / 0.7851 / 0.8047 | **305,231** | 0.86 GiB | **86.1 / 86.2** | 0 / 0 |
| **SWA-B** | **0.7895 ± 0.0014** | 0.8056 / 0.7800 / 0.7829 | 269,797 | 0.93 GiB | 79.2 / 77.1 | 0 / 0 |
| SWA-B-Lite | 0.7955 ± 0.0022 | 0.7997 / 0.7856 / 0.8011 | 280,155 | 0.90 GiB | 81.5 / 80.3 | 0 / 0 |
| local2 ref (seed 0) | 0.7974 | — | — | — | 130.4 / 126.3 | — |

Phase-probe gaps (seed 0): A **−0.0135**, B −0.0051, B-Lite −0.0089 —
the bottleneck gap is gone or reversed in all three, under Muon too.

Reading: slot condition injection is the main driver. Cross-attention
adds a clear gain only for English B (−0.0052 vs A), while costing
Japanese dearly (+0.0231) and slowing training/inference. B-Lite sits
between A and B on every metric — the window/depth restriction cancels
most of B's English gain without reaching A's Japanese level. A is the
best balanced, fastest, smallest-variance, and simplest variant, which
is why it is the shipped design. (If a future derivative optimises for
English only, B is the candidate.)

## 6. General-module validation (19 runs plus MegaByte follow-up, seed 0)

The shipped module was then validated as a standalone component across
trunks, recipes, languages, trunk types, and patch sizes: 17 planned
runs + 2 follow-up runs against the upstream omnichain decoder. A later
2-run follow-up against a MegaByte-style local decoder is reported in
Section 6.4.
Parameter match within 0.152% worst case; all pre-gates (parameter
match, leakage 0.00, generation consistency, backward smoke, optimizer
split assert) passed before training.

### 6.1 Same-trunk decoder comparison

Strong trunk (`concat_mlp` + modern + Muon + WSD), Japanese:

| Decoder | BPB | R / G / B | Train B/s | VRAM | Infer b1/b8 | UTF-8 g/s | Phase gap |
|---|---:|---|---:|---:|---|---:|---:|
| classic | 2.1207 | 1.6222 / 2.2568 / 2.4829 | 470,362 | 0.55 | 155.9 / 151.4 | 22 / 182 | +1.065 |
| omnichain | 1.7736 | 1.6195 / 1.8026 / 1.8989 | 393,183 | 0.55 | 154.1 / 141.9 | 0 / 3 | +0.340 |
| local2 | 1.6035 | 1.6140 / 1.5948 / 1.6017 | 298,761 | 1.35 | 137.4 / 130.9 | 0 / 3 | +0.024 |
| CPD | 1.5905 | 1.6175 / 1.5859 / 1.5681 | 309,415 | 0.86 | 86.1 / 82.6 | 0 / 0 | −0.018 |
| **MegaByte-style** | **1.5669** | **1.5864 / 1.5680 / 1.5463** | 230,094 | 1.13 | 33.0 / 31.8 | 0 / 1 | −0.007 |

Strong trunk, English:

| Decoder | BPB | R / G / B | Train B/s | VRAM | Infer b1/b8 | UTF-8 g/s |
|---|---:|---|---:|---:|---|---:|
| classic | 1.3035 | 0.7886 / 1.2999 / 1.8220 | 475,357 | 0.55 | 154.1 / 148.0 | 3 / 6 |
| omnichain | 1.0025 | 0.7916 / 0.9871 / 1.2288 | 389,696 | 0.55 | 151.5 / 145.3 | 0 / 0 |
| local2 | 0.7986 | 0.7832 / 0.7901 / 0.8226 | 302,662 | 1.35 | 135.1 / 133.3 | 0 / 0 |
| CPD | 0.7934 | 0.7952 / 0.7828 / 0.8022 | 315,490 | 0.86 | 86.4 / 84.5 | 0 / 0 |
| **MegaByte-style** | **0.7877** | **0.7853 / 0.7858 / 0.7920** | 232,564 | 1.13 | 33.0 / 31.5 | 0 / 0 |

![Figure 2. Five decoder designs on the strong trunk
(`concat_mlp` + modern + Muon + WSD, seed 0): held-out BPB, Japanese
and English. The MegaByte-style local decoder has the lowest BPB in
both languages.](figures/fig2_four_generations_en.png)

Weak trunk (original Pixel-style `sum` input + classic trunk + AdamW):

| Decoder | JA BPB | JA R/G/B | EN BPB | EN R/G/B | JA phase gap |
|---|---:|---|---:|---|---:|
| classic | 2.5634 | 2.1399 / 2.7326 / 2.8176 | 1.9049 | 1.2346 / 1.9285 / 2.5517 | +0.836 |
| local2 | 2.0640 | 2.1830 / 2.0660 / 1.9429 | 1.2055 | 1.2267 / 1.1958 / 1.1940 | −0.285 |
| **CPD** | **1.8697** | 2.2876 / 1.6756 / 1.6459 | **1.0744** | 1.2495 / 0.9869 / 0.9866 | −0.728 |

![Figure 3. Phase-probe gap on the strong trunk (Japanese): how much
worse the same bytes score when they land in channel B rather than R.
With CPD the gap is gone.](figures/fig3_phase_gap_en.png)

Notes:

- **Decoder conditioning dominates these measured comparisons.** Classic
  heads are catastrophic even on the strong trunk (JA 2.1207, G/B channels
  explode); upgrading input, trunk, and recipe does not repair independent
  heads. CPD on the weak trunk (JA 1.8697) beats the strong trunk with
  classic heads and the weak trunk with local2.
- **CPD helps most where the trunk is weakest, relative to local2:**
  −0.194 JA / −0.131 EN on the weak trunk; −0.013 / −0.005 on the strong
  trunk. The strong-trunk margin is small, and Section 6.4 shows that a
  MegaByte-style local decoder is better still on BPB.
- **Omnichain (upstream current decoder)** partially repairs classic
  (JA −0.347, phase gap +1.065 → +0.340) but its R is merely equal
  (1.6195) while G/B degrade stepwise (1.8026 / 1.8989). One embedding
  addition is too weak as conditioning; CPD leads it by 0.183 JA /
  0.209 EN BPB. Its compensation is speed: faster training than local2
  and CPD, near-fastest inference, and smallest VRAM (classic trains
  faster still). Deviation, again plainly:
  upstream EOS/stop heads and UTF-8 generation mask were omitted in
  this harness (continuous LM, UTF-8 errors measured separately); the
  additive-chain mechanism is faithful.
- **Bottleneck relocation.** On the weak trunk, CPD's R (2.2876) is
  worse than local2's (2.1830): parameter matching shrank the trunk
  more for CPD, and the weak `sum` input concentrates its damage in the
  trunk-direct channel, while G/B fall to 1.68 / 1.65. The −0.728 phase
  gap is the same picture. CPD moves the bottleneck to byte 0; it does
  not abolish bottlenecks.

### 6.2 GRU trunk transfer (Japanese, AdamW)

`concat_mlp` input + 4-layer GRU trunk (`d_model=512`), CPD connected
with mismatched `d_dec=320`. GRU ran eager (cuDNN RNN graph-breaks
under torch.compile).

| Decoder | BPB | R / G / B | Train B/s | VRAM | Infer b1/b8 | UTF-8 g/s | Phase gap |
|---|---:|---|---:|---:|---|---:|---:|
| classic | 2.3011 | 1.8015 / 2.4627 / 2.6391 | 514,549 | 0.41 | 1105.6 / 1092.0 | 36 / 175 | +1.064 |
| **CPD** | **1.6847** | 1.7793 / 1.6537 / 1.6212 | 295,841 | 0.79 | 162.6 / 153.4 | 0 / 0 | −0.110 |

−0.616 BPB from swapping only the decoder on a trunk with no attention
at all. GRU+CPD (1.6847, AdamW) beats weak-trunk local2 (2.0640) by a
wide margin and approaches strong-trunk local2 (1.6035). This is
evidence that the interface works beyond Transformer trunks in one GRU
configuration, not proof for arbitrary trunk types. Inference becomes
decoder-bound (162.6 vs 1105.6 px/s), though still ~1.9× faster than
CPD on the Transformer trunk.

### 6.3 Longer patches: K=6 (Japanese, Muon + WSD)

6-byte `concat_mlp` input + modern trunk, block 64 patches (384 bytes).
local2(K=6) defined as: byte 0 direct + length-6 local sequence
`[h, e0..e4]`, readouts at positions 1..5.

| Decoder | BPB | ch 0..5 | Train B/s | VRAM | Infer b1/b8 | UTF-8 g/s |
|---|---:|---|---:|---:|---|---:|
| classic | 2.6335 | 1.7320 / 2.3890 / 2.5802 / 2.9729 / 3.0687 / 3.0580 | 498,080 | 0.36 | 156.2 / 153.3 | 32 / 214 |
| local2 | 1.7222 | 1.6998 / 1.7187 / 1.6846 / 1.7564 / 1.7322 / 1.7412 | 428,041 | 0.80 | 110.9 / 107.0 | 0 / 0 |
| **CPD** | **1.6247** | 1.7169 / 1.6348 / 1.5917 / 1.6277 / 1.5921 / 1.5850 | 369,466 | 0.63 | 50.6 / 49.0 | 0 / 0 |

The CPD–local2 gap widens from −0.013 (K=3, strong trunk) to −0.098
(K=6): the longer the patch, the more "who processes intra-patch byte
dependency" dominates, and direct SWA over the byte stream wins by
more. But K=6 CPD (1.6247) is still worse in absolute BPB than K=3 CPD
(1.5905): the trunk steps half as often per byte, and channel 0
(trunk-direct) becomes the worst channel (1.7169). Lengthening K is not
a free win under these conditions, and inference needs K−1 = 5 decoder
passes (50.6 px/s).

![Figure 4. CPD across regimes (Japanese, seed 0): weak Pixel trunk,
GRU trunk, and K=6 patches. In each panel the improvement comes from
swapping the decoder alone.](figures/fig4_generality_en.png)

### 6.4 MegaByte-style local decoder follow-up (strong trunk, seed 0)

The prior-art review identified the largest missing comparison: an
established MegaByte-style local decoder at matched parameters. We
therefore adapted MegaByte (Yu et al., NeurIPS 2023) to the same strong
trunk and harness. The global state is sliced by slot, passed through a
shared projection, added to the previous-byte embedding (a learned pad
embedding at slot 0), and decoded by a patch-local Transformer with
cross-patch attention to the previous patch. Unlike CPD, there is no
direct byte-0 readout: the local model predicts all `K` bytes, and its
output head is tied to the local byte embedding.

Adaptation choices, fixed before training from the paper's ratios where
available: slice width `D_G=106` (the 320-dimensional trunk state leaves
2 dimensions unused because 320 is not divisible by 3), local width
`D_L=160`, 10 local layers, 4 heads, cross-patch width `r=3` (the whole
previous patch; the paper does not specify `r`), and modernised blocks
(Pre-RMSNorm + SwiGLU + QK-Norm + RoPE) to match CPD's block family.
Total parameters were 10,281,728 (+0.029% from the target), adjusted by
trunk FFN intermediate width. These choices are part of the result: a
shallower/wider local model or a different `r` could move the numbers.

The result is in the strong-trunk tables and Figure 2 above. The
MegaByte-style decoder has the best BPB in both languages — JA 1.5669 vs
CPD 1.5905 (−0.0236) and EN 0.7877 vs 0.7934 (−0.0057) — and is better
on every R/G/B channel. In particular, its slot-0 prediction (JA R
1.5864) beats CPD's direct readout (1.6175), so at this scale the
byte-0 separation is not a BPB advantage. Its phase gap is also
eliminated (−0.007 vs CPD −0.018), confirming that removing the
bottleneck is a property of a competent local decoder generally, not a
CPD-specific effect.

The trade-off is compute. CPD inference is 2.6× faster (86.1 vs 33.0
px/s, batch 1, Japanese), training is 1.34× faster (309,415 vs 230,094
B/s), and peak VRAM is smaller (0.86 vs 1.13 GiB). Parameter count was
matched; compute was not. The honest conclusion is therefore narrower
than a BPB claim: **no CPD-specific BPB advantage was confirmed**. CPD's
remaining advantages are inference/training speed, VRAM, and modularity
(independent dimensions, general `K`, and the GRU connection test), at a
small BPB cost relative to this MegaByte-style adaptation.

## 7. Trade-offs and limitations

Stated without varnish:

1. **Inference speed depends on the comparison.** Eager batch-1
   generation is ~0.63× local2 (86.1 vs 137.4 px/s strong trunk; 88.1 vs
   130.4 in the 3-seed study), ~0.55× classic/omnichain, and degrades
   with K (50.6 px/s at K=6). This is structural: `K−1` passes of 2
   decoder layers over a stream `K`× longer than the patch sequence. It
   is measured with KV-cached trunk + incremental decoder for all
   variants, so it is not an implementation artefact — though
   kernel-level optimisation (fused steps, CUDA graphs) was out of scope
   and could narrow it. Against the deeper MegaByte-style local decoder,
   CPD is instead 2.6× faster at inference and 1.34× faster in training,
   with smaller VRAM (about 0.5 GiB smaller than local2); parameter count
   was matched there, compute was not.
2. **K=6 absolute quality.** Decoder improvement grows with K, but
   absolute BPB at K=6 (1.6247) loses to K=3 (1.5905) because first-byte
   prediction load grows as trunk steps per byte shrink. CPD makes long
   patches less bad; it does not make them good.
3. **Single-seed module comparison.** The 19-run general-module
   validation and the 2-run MegaByte follow-up (Section 6) are seed 0
   only. Mitigating facts: the strong-trunk CPD number (JA 1.5905)
   agrees with the 3-seed mean (1.5872 ± 0.0008), and the MegaByte-style
   margins (JA −0.0236, EN −0.0057 relative to CPD) are larger than the
   seed standard deviations measured for CPD variants. Still, small
   margins (strong trunk, −0.013/−0.005 vs local2) and the MegaByte
   adaptation choices (`D_G=106`, `D_L=160`, 10 layers, `r=3`) should be
   read with seed and design-freedom uncertainty in mind.
4. **First-byte prediction is the trunk's responsibility.** Byte 0
   bypasses the decoder by design. Weak trunk or large K ⇒ byte 0 is
   the worst channel (weak trunk R 2.2876; K=6 ch0 1.7169). Anyone
   adopting CPD should budget trunk capacity for byte 0; parameter
   matching that starves the trunk to feed the decoder shows up there
   first.
5. **Scale.** All validation is 10M-parameter, 30MB-data scale. The
   mechanism (intra-patch dependency needs attention over bytes) should
   transfer, but effect sizes at 100M+ and on other languages/scripts
   are unmeasured. English already shows a different variant ranking
   (cross-attention B best), so language dependence is real.
6. **No CPD-specific BPB advantage over MegaByte-style decoding.** At
   matched parameters on the strong trunk, the MegaByte-style local
   decoder beats CPD in both languages and every channel. CPD should be
   chosen for speed, memory, or modularity, not for best BPB in this
   setting. Weak-trunk, GRU, and K=6 MegaByte-style behaviour remains
   unmeasured.
7. **No EOS / stopping semantics.** CPD is a continuous-LM decoder:
   no stop head, no length modelling. Applications needing termination
   must add it (as PixelOmni does) — the UTF-8 mask only constrains
   byte validity, not stopping.

## 8. Summary

- The bottleneck-decoder problem is real, measurable (+0.085 BPB phase
  gap), and structural: a weak local readout degrades the
  best-conditioned bytes most.
- Giving the local byte level real computation — 2 modern layers,
  sliding-window attention over the confirmed byte stream, per-slot
  trunk-state injection — removes the gap (to −0.018…−0.0135) and beats
  classic, omnichain, and local2 in the tested combinations: weak/strong
  trunk, AdamW/Muon, Japanese/English, Transformer/GRU trunk, and
  K=3/K=6. Against the current upstream additive-chain decoder the margin
  is 0.18–0.21 BPB.
- A MegaByte-style local decoder removes the gap too and has better BPB
  than CPD at matched parameters (JA 1.5669 vs 1.5905; EN 0.7877 vs
  0.7934, seed 0). CPD's confirmed advantages are therefore speed
  (2.6× inference and 1.34× training vs that adaptation), VRAM, and
  modularity — not best BPB. Relative to local2, inference remains
  about 0.63× as fast.
- The remaining bottleneck moves to first-byte prediction, which stays
  the trunk's job.

## Related work

CPD's ingredients have substantial prior art; its contribution is the
specific combination, the phase-probe diagnosis, modularisation, and
matched-condition validation in the Pixel-style fixed-patch setting.

- **MegaByte** ([arXiv:2305.07185](https://arxiv.org/abs/2305.07185)) —
  fixed patches, slot-sliced global states, shared projection,
  previous-byte embedding addition, patch-local Transformer, and
  cross-patch attention. It also reports worse later-token performance
  within a patch. CPD differs by direct byte-0 readout, per-slot
  projections of one `h_t`, and SWA over a shifted continuous stream;
  Section 6.4 compares the two directly.
- **BLT** ([arXiv:2412.09871](https://arxiv.org/abs/2412.09871)) —
  variable entropy patches with cross-attention local decoding. CPD uses
  fixed patches and additive slot injection instead of cross-attention.
- **Bolmo** ([arXiv:2512.15586](https://arxiv.org/abs/2512.15586)) —
  byteifies an existing subword LLM; additive depooling of patch states
  precedes CPD's additive injection, but without slot-specific
  projections or independent decoder dimensions.
- **AU-Net** ([arXiv:2506.14761](https://arxiv.org/abs/2506.14761)) —
  hierarchical pooling and Multi-Linear Upsampling with position-specific
  linear maps. CPD uses slot-specific projections in a standalone causal
  byte-stream decoder, not an integrated hierarchy.
- **DeepSeek-V3 sequential MTP**
  ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) — preserves a
  causal chain across predicted tokens and projects combinations of
  RMSNormed states and embeddings. The conditioning form is related; the
  task is multi-token prediction, not fixed byte patches.
- **Scratchpad Patching**
  ([arXiv:2605.09630](https://arxiv.org/abs/2605.09630)) — formalises
  patch lag from stale patch representations. CPD's phase probe measures
  a different mechanism: slot-dependent readout degradation for the same
  byte group.

## Acknowledgements

Compute for the experiments reported here (Google Colab resources) was
generously provided by [**Somme4096**](https://github.com/Somme4096).
The RGB-pixel formulation and the upstream decoders benchmarked against
are due to [Summer110622](https://github.com/Summer110622)'s
[Pixel](https://github.com/Summer110622/Pixel) and
[PixelOmni](https://github.com/Summer110622/PixelOmni). Prior
patch-based byte-modelling systems, especially MegaByte and BLT, are
discussed in Related work above.
