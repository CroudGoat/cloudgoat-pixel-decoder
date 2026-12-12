"""Tests for CloudGoatPixelDecoder.

Covers future-leakage (exact 0.00 differences), teacher-forcing vs
incremental-cache consistency (< 1e-4), mismatched d_model/d_dec,
patch_size K=3/K=6, an nn.GRU trunk, UTF-8 mask integration, and
backward gradient flow.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cloudgoat_pixel_decoder import CloudGoatPixelDecoder
from cloudgoat_pixel_decoder.utf8_mask import GROUND, allowed_bytes, transition

torch.manual_seed(0)

CONFIGS = [
    # (d_model, d_dec, patch_size, n_heads)
    (320, 320, 3, 8),
    (320, 320, 6, 8),
    (64, 192, 3, 4),
    (64, 192, 6, 4),
    (512, 256, 3, 8),
    (512, 256, 6, 8),
    (512, 320, 3, 8),
]


def make(d_model, d_dec, k, n_heads, **kw):
    torch.manual_seed(1234)
    dec = CloudGoatPixelDecoder(
        d_model=d_model, d_dec=d_dec, patch_size=k, n_heads=n_heads, **kw
    )
    dec.eval()
    return dec


def rand_inputs(b, length, d_model, k):
    g = torch.Generator().manual_seed(7)
    h = torch.randn(b, length, d_model, generator=g)
    pixels = torch.randint(0, 256, (b, length, k), generator=g)
    return h, pixels


@pytest.mark.parametrize("d_model,d_dec,k,n_heads", CONFIGS)
def test_forward_shape(d_model, d_dec, k, n_heads):
    dec = make(d_model, d_dec, k, n_heads)
    h, pixels = rand_inputs(2, 9, d_model, k)
    with torch.no_grad():
        logits = dec(h, pixels)
    assert logits.shape == (2, 8, k, 256)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("d_model,d_dec,k,n_heads", CONFIGS)
def test_no_future_leakage(d_model, d_dec, k, n_heads):
    """Changing later bytes / future patches / future hidden states
    must not change earlier predictions. Differences are exactly 0."""
    dec = make(d_model, d_dec, k, n_heads)
    h, pixels = rand_inputs(2, 10, d_model, k)
    t = 4  # logits[:, t] predicts patch t+1
    with torch.no_grad():
        base = dec(h, pixels)

        # (i) Later bytes of the target patch itself: byte c's logits
        # must not depend on target bytes > c of the same patch.
        for c in range(k - 1):
            p2 = pixels.clone()
            p2[:, t + 1, c + 1 :] = (p2[:, t + 1, c + 1 :] + 37) % 256
            out = dec(h, p2)
            diff = (out[:, t, c] - base[:, t, c]).abs().max().item()
            assert diff == 0.0, f"leakage into byte {c}: {diff}"

        # (ii) Future patches: changing patches after t+1 must not
        # change the prediction of patch t+1 (or anything earlier).
        p3 = pixels.clone()
        p3[:, t + 2 :] = (p3[:, t + 2 :] + 91) % 256
        out = dec(h, p3)
        diff = (out[:, : t + 1] - base[:, : t + 1]).abs().max().item()
        assert diff == 0.0, f"future-patch leakage: {diff}"

        # (iii) Future hidden states: changing h_{t+1..} must not
        # change logits[:, :t+1].
        h2 = h.clone()
        h2[:, t + 1 :] = h2[:, t + 1 :] + 3.0
        out = dec(h2, pixels)
        diff = (out[:, : t + 1] - base[:, : t + 1]).abs().max().item()
        assert diff == 0.0, f"future-H leakage: {diff}"


@pytest.mark.parametrize("d_model,d_dec,k,n_heads", CONFIGS)
def test_teacher_forcing_vs_incremental_cache(d_model, d_dec, k, n_heads):
    dec = make(d_model, d_dec, k, n_heads)
    h, pixels = rand_inputs(2, 12, d_model, k)
    with torch.no_grad():
        tf = dec(h, pixels)
        inc = dec.forward_incremental(h, pixels)
    diff = (tf - inc).abs().max().item()
    assert diff < 1e-4, f"cache consistency diff {diff}"


@pytest.mark.parametrize("k", [3, 6])
def test_prime_and_step_generate_manual(k):
    """Drive new_cache/prime/step_generate by hand with teacher
    patches and compare against the teacher-forced forward."""
    d_model, d_dec = 128, 96
    dec = make(d_model, d_dec, k, 4)
    h, pixels = rand_inputs(1, 8, d_model, k)
    with torch.no_grad():
        tf = dec(h, pixels)
        cache = dec.new_cache()
        dec.prime(cache, h[:, :1], pixels[:, :1])
        cols = []
        for t in range(7):
            patch, logits = dec.step_generate(
                h[:, t], pixels[:, t, k - 1], cache,
                teacher_patch=pixels[:, t + 1],
            )
            assert torch.equal(patch, pixels[:, t + 1])
            cols.append(logits)
        inc = torch.stack(cols, dim=1)
    assert (tf - inc).abs().max().item() < 1e-4


def test_mismatched_dims():
    # d_model < d_dec and d_model > d_dec both connect and train.
    for d_model, d_dec in [(64, 192), (512, 256)]:
        dec = make(d_model, d_dec, 3, 8 if d_dec % 8 == 0 else 4)
        dec.train()
        h, pixels = rand_inputs(2, 6, d_model, 3)
        logits = dec(h, pixels)
        loss = F.cross_entropy(
            logits.reshape(-1, 256), pixels[:, 1:].reshape(-1)
        )
        loss.backward()
        assert torch.isfinite(loss)


class GRUTrunk(nn.Module):
    """Minimal non-Transformer trunk: byte embedding + GRU."""

    def __init__(self, d_model=128, patch_size=3):
        super().__init__()
        self.k = patch_size
        self.emb = nn.Embedding(256, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True)

    def forward(self, pixels):
        x = self.emb(pixels.long()).mean(dim=2)  # [B, L, d_model]
        h, _ = self.gru(x)
        return h


@pytest.mark.parametrize("k", [3, 6])
def test_gru_trunk_connection(k):
    torch.manual_seed(0)
    trunk = GRUTrunk(d_model=128, patch_size=k)
    dec = CloudGoatPixelDecoder(d_model=128, d_dec=160, patch_size=k,
                                 n_heads=4)
    pixels = torch.randint(0, 256, (2, 10, k))
    h = trunk(pixels)
    logits = dec(h, pixels)
    assert logits.shape == (2, 9, k, 256)
    loss = F.cross_entropy(logits.reshape(-1, 256),
                           pixels[:, 1:].reshape(-1))
    loss.backward()
    # Gradients reach both the trunk and the decoder.
    assert trunk.gru.weight_ih_l0.grad is not None
    assert dec.proj_c[0].weight.grad is not None


def test_backward_gradients():
    dec = make(96, 128, 3, 4)
    dec.train()
    h, pixels = rand_inputs(2, 8, 96, 3)
    h.requires_grad_(True)
    logits = dec(h, pixels)
    loss = F.cross_entropy(logits.reshape(-1, 256),
                           pixels[:, 1:].reshape(-1))
    loss.backward()
    for name, p in [
        ("r_head", dec.r_head.weight),
        ("gb_heads[0]", dec.gb_heads[0].weight),
        ("gb_heads[1]", dec.gb_heads[1].weight),
        ("proj_c[0]", dec.proj_c[0].weight),
        ("proj_c[1]", dec.proj_c[1].weight),
        ("proj_c[2]", dec.proj_c[2].weight),
        ("byte_emb", dec.byte_emb.weight),
    ]:
        assert p.grad is not None, f"no grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"
        assert p.grad.abs().sum() > 0, f"zero grad for {name}"
    assert h.grad is not None and h.grad.abs().sum() > 0


def test_utf8_mask_state_machine():
    # Ground state forbids continuation bytes and overlong leads.
    allowed = allowed_bytes(GROUND)
    assert 0x41 in allowed and 0xC3 in allowed and 0xE3 in allowed
    assert 0x80 not in allowed and 0xC0 not in allowed
    assert 0xC1 not in allowed and 0xF5 not in allowed
    # E0 requires second byte A0..BF (no overlong).
    ok, st = transition(GROUND, 0xE0)
    assert ok and allowed_bytes(st) == list(range(0xA0, 0xC0))
    # ED forbids surrogates: second byte 80..9F.
    ok, st = transition(GROUND, 0xED)
    assert ok and allowed_bytes(st) == list(range(0x80, 0xA0))
    # A full 3-byte character returns to ground.
    st = GROUND
    for b in "あ".encode("utf-8"):
        ok, st = transition(st, b)
        assert ok
    assert st is GROUND


def test_utf8_mask_generation_is_valid():
    """With utf8_mask=True, sampled bytes always form valid UTF-8
    (up to a possibly incomplete trailing character)."""
    torch.manual_seed(3)
    dec = CloudGoatPixelDecoder(d_model=64, d_dec=64, patch_size=3,
                                 n_heads=4, utf8_mask=True)
    dec.eval()
    prompt = "こんにちは、世界。".encode("utf-8")
    # Pad prompt to a whole number of patches with ASCII spaces is
    # not valid here; instead prime with complete patches only.
    n_patch = len(prompt) // 3
    prompt = prompt[: n_patch * 3]
    pixels = torch.tensor(list(prompt), dtype=torch.long).view(1, n_patch, 3)
    h = torch.randn(1, n_patch + 40, 64)
    cache = dec.new_cache()
    dec.prime(cache, h[:, :n_patch], pixels)
    gen = torch.Generator().manual_seed(11)
    out = bytearray(prompt)
    prev_last = pixels[:, -1, -1]
    for t in range(n_patch - 1, n_patch + 39):
        patch, _ = dec.step_generate(
            h[:, t], prev_last, cache,
            temperature=1.0, top_k=50, generator=gen,
        )
        out.extend(patch[0].tolist())
        prev_last = patch[:, -1]
    # The whole byte stream must decode, allowing an incomplete
    # trailing character at the very end.
    text = bytes(out)
    for trim in range(4):
        try:
            text[: len(text) - trim].decode("utf-8")
            break
        except UnicodeDecodeError:
            continue
    else:
        pytest.fail("generated bytes are not valid UTF-8")


def test_generation_without_prime():
    """step_generate from a fresh cache (single known patch)."""
    dec = make(64, 64, 3, 4)
    h_t = torch.randn(2, 64)
    prev_last = torch.tensor([65, 66])
    cache = dec.new_cache()
    patch, logits = dec.step_generate(h_t, prev_last, cache)
    assert patch.shape == (2, 3)
    assert logits.shape == (2, 3, 256)
    assert cache["pos"] == 3
    # A second patch continues the stream.
    patch2, _ = dec.step_generate(h_t, patch[:, -1], cache)
    assert patch2.shape == (2, 3)
    assert cache["pos"] == 6
