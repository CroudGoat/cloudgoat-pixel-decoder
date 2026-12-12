"""Minimal quickstart: plug CloudGoatPixelDecoder into a GRU trunk
(and, in passing, a Transformer-style trunk), train a few steps on
toy text, and generate.

Run:  python examples/quickstart_minimal.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cloudgoat_pixel_decoder import CloudGoatPixelDecoder

K = 3          # bytes per patch (RGB pixel)
D_MODEL = 128  # trunk output dim
D_DEC = 192    # decoder internal dim (independent of D_MODEL)


class GRUTrunk(nn.Module):
    """Non-Transformer trunk: patch embedding + GRU."""

    def __init__(self, d_model=D_MODEL):
        super().__init__()
        self.emb = nn.Embedding(256, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True)

    def forward(self, pixels):  # pixels [B, L, K] -> H [B, L, d_model]
        x = self.emb(pixels.long()).mean(dim=2)
        h, _ = self.gru(x)
        return h


class TransformerTrunk(nn.Module):
    """Transformer-style trunk with the same interface."""

    def __init__(self, d_model=D_MODEL, max_len=256):
        super().__init__()
        self.emb = nn.Embedding(256, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead=4, dim_feedforward=4 * d_model,
            batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2,
                                         enable_nested_tensor=False)

    def forward(self, pixels):
        b, length, _ = pixels.shape
        x = self.emb(pixels.long()).mean(dim=2)
        x = x + self.pos(torch.arange(length, device=pixels.device))
        mask = torch.triu(
            torch.full((length, length), float("-inf")), diagonal=1
        )
        return self.enc(x, mask=mask)


def to_patches(data: bytes, k=K) -> torch.Tensor:
    n = len(data) // k * k
    return torch.tensor(list(data[:n]), dtype=torch.long).view(1, -1, k)


def main():
    torch.manual_seed(0)

    # --- the plug-in is three lines ---------------------------------
    trunk = GRUTrunk()
    decoder = CloudGoatPixelDecoder(d_model=D_MODEL, d_dec=D_DEC,
                                     patch_size=K, utf8_mask=True)
    # logits[:, t] predicts patch t+1:  decoder(trunk(pixels), pixels)
    # ----------------------------------------------------------------

    text = (
        "The cloud goat climbs the pixel mountain. "
        "Bytes arrive three at a time, red, green, and blue. "
        "A small decoder reads the stream and guesses what comes next. "
    ) * 40
    pixels = to_patches(text.encode("utf-8"))
    seq = 32
    opt = torch.optim.AdamW(
        list(trunk.parameters()) + list(decoder.parameters()), lr=3e-3
    )

    trunk.train(); decoder.train()
    for step in range(60):
        starts = torch.randint(0, pixels.shape[1] - seq - 1, (8,))
        batch = torch.stack([pixels[0, s:s + seq] for s in starts])
        logits = decoder(trunk(batch), batch)
        loss = F.cross_entropy(
            logits.reshape(-1, 256), batch[:, 1:].reshape(-1)
        )
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 0 or step == 59:
            print(f"step {step:3d}  loss {loss.item():.4f}  "
                  f"BPB {loss.item() / 0.693147:.4f}")

    # --- generation with the incremental cache ----------------------
    trunk.eval(); decoder.eval()
    prompt = to_patches(b"The cloud goat climbs the pixel ")
    cache = decoder.new_cache()
    with torch.no_grad():
        h = trunk(prompt)
        decoder.prime(cache, h, prompt)
        out = bytearray(prompt.reshape(-1).tolist())
        cur = prompt
        for _ in range(16):  # 16 patches = 48 bytes
            h = trunk(cur)
            patch, _ = decoder.step_generate(
                h[:, -1], cur[:, -1, -1], cache, temperature=0.8, top_k=40
            )
            out.extend(patch[0].tolist())
            cur = torch.cat([cur, patch.unsqueeze(1)], dim=1)
    print("generated:", bytes(out).decode("utf-8", errors="replace"))

    # --- same decoder, Transformer trunk: nothing else changes -----
    t_trunk = TransformerTrunk()
    with torch.no_grad():
        logits = decoder(t_trunk(prompt), prompt)
    print("transformer-trunk logits shape:", tuple(logits.shape))


if __name__ == "__main__":
    main()
