"""Greedy single-window inference directly from Whisper Small's MLX-format tensors.

Only the tensor layout is MLX-specific. The forward pass uses PyTorch. The
asset wheel is a source of the multilingual byte vocabulary and filter bank.
"""

from base64 import b64decode
from io import BytesIO
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from .corpus import file_hash

WEIGHTS = "55b6674c9b339702d486e2b1573839a66f8ec8f821ed2886993ef717a86b09f5"
WHEEL = "6b82b6597a994643a3e5496c7bc229a672e5ca308458455bfe276e76ae024489"
# Whisper's 99 language tokens in vocabulary order, starting at 50259.
LANGS = """en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro
da hu ta no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy
ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps
tk nn mt sa lb my bo tl mg as tt haw ln ha ba jw su""".split()
END, START, FIRST_LANG, TRANSCRIBE, NO_TIMES = 50257, 50258, 50259, 50359, 50363


def audio(path, samples):
    x, sr = sf.read(path, dtype="float32")
    if (
        sr != 16000
        or x.shape != (samples,)
        or not 0 < samples < 480000
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Unexpected recording format in {path}")
    return torch.from_numpy(x)


def features(wave, filters):
    # Centered 25 ms periodic Hann windows, 10 ms hop, exactly 3,000 frames.
    x = F.pad(wave, (0, 480000 - wave.shape[-1]))
    bins = torch.stft(x, 400, 160, window=torch.hann_window(400), return_complex=True)
    power = bins[..., :-1].abs().square()
    mel = (filters @ power).clamp_min(1e-10).log10()
    floor = mel.amax(dim=(-1, -2), keepdim=True) - 8
    return (torch.maximum(mel, floor) + 4) / 4


class WhisperSmall:
    def __init__(self, weights: Path, wheel: Path, device="cpu"):
        if file_hash(weights) != WEIGHTS or file_hash(wheel) != WHEEL:
            raise ValueError("Unexpected model or vocabulary archive")
        self.device = device
        with ZipFile(wheel) as z:
            bank = z.read("mlx_whisper/assets/mel_filters.npz")
            bpe = z.read("mlx_whisper/assets/multilingual.tiktoken")
        with np.load(BytesIO(bank), allow_pickle=False) as f:
            self.filters = torch.from_numpy(f["mel_80"])
        self.text = {
            int(i): b64decode(s) for s, i in (r.split() for r in bpe.splitlines())
        }
        with np.load(weights, allow_pickle=False) as f:
            self.w = {
                k: torch.from_numpy(f[k]).to(device=device, dtype=torch.float32)
                for k in f.files
                if k != "alignment_heads"
            }
        self.vocab = self.w["decoder.token_embedding.weight"]
        self.pos = self.w["decoder.positional_embedding"]
        freq = torch.exp(torch.arange(384) * (-math.log(10000) / 383))
        phase = torch.arange(1500)[:, None] * freq
        self.positions = torch.cat([phase.sin(), phase.cos()], -1).to(device)

    def norm(self, x, prefix):
        return F.layer_norm(
            x, (768,), self.w[prefix + ".weight"], self.w[prefix + ".bias"]
        )

    def project(self, x, prefix):
        return F.linear(x, self.w[prefix + ".weight"], self.w.get(prefix + ".bias"))

    def heads(self, x, prefix):
        return self.project(x, prefix).unflatten(-1, (12, 64)).transpose(1, 2)

    def attention(self, x, prefix, *, encoded=None, cache=None):
        q = self.heads(x, prefix + ".query")
        prev = None if cache is None else cache.get(prefix)
        if encoded is not None and prev is not None:
            k, v = prev
        else:
            source = x if encoded is None else encoded
            k = self.heads(source, prefix + ".key")
            v = self.heads(source, prefix + ".value")
            if prev is not None:
                k = torch.cat([prev[0], k], 2)
                v = torch.cat([prev[1], v], 2)
            if cache is not None:
                cache[prefix] = (k, v)
        causal = cache is not None and encoded is None and x.shape[1] > 1
        if causal and prev is not None:
            raise ValueError("Cached decoding takes one new token at a time")
        state = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.project(state.transpose(1, 2).flatten(2), prefix + ".out")

    def blocks(self, x, side, encoded=None, cache=None):
        for i in range(12):
            p = f"{side}.blocks.{i}."
            x = x + self.attention(self.norm(x, p + "attn_ln"), p + "attn", cache=cache)
            if encoded is not None:
                x = x + self.attention(
                    self.norm(x, p + "cross_attn_ln"),
                    p + "cross_attn",
                    encoded=encoded,
                    cache=cache,
                )
            hidden = self.project(self.norm(x, p + "mlp_ln"), p + "mlp1")
            x = x + self.project(F.gelu(hidden), p + "mlp2")
        return x

    def encode(self, wave):
        x = features(wave, self.filters).to(self.device)
        for i in (1, 2):
            p = f"encoder.conv{i}."
            x = F.gelu(
                F.conv1d(
                    x,
                    self.w[p + "weight"].transpose(1, 2),
                    self.w[p + "bias"],
                    stride=i,
                    padding=1,
                )
            )
        x = self.blocks(x.transpose(1, 2) + self.positions, "encoder")
        return self.norm(x, "encoder.ln_post")

    def logits(self, tokens, encoded, cache, offset=0):
        x = (
            F.embedding(tokens, self.vocab)
            + self.pos[offset : offset + tokens.shape[1]]
        )
        x = self.blocks(x, "decoder", encoded, cache)
        return F.linear(self.norm(x[:, -1], "decoder.ln"), self.vocab)

    def detect(self, encoded):
        start = torch.full(
            (len(encoded), 1), START, device=self.device, dtype=torch.long
        )
        values = self.logits(start, encoded, {})[
            :, FIRST_LANG : FIRST_LANG + len(LANGS)
        ]
        return [LANGS[i] for i in values.argmax(-1).tolist()]

    def decode(self, encoded, langs, limit=128):
        # Permit ordinary text and EOT only. No timestamp, retries or beam search.
        tokens = torch.tensor(
            [
                [START, FIRST_LANG + LANGS.index(lang), TRANSCRIBE, NO_TIMES]
                for lang in langs
            ],
            device=self.device,
        )
        cache = {}
        offset = 0
        finished = torch.zeros(len(langs), device=self.device, dtype=torch.bool)
        outputs = []
        for _ in range(limit):
            scores = self.logits(tokens, encoded, cache, offset)
            offset += tokens.shape[1]
            nxt = scores[:, : END + 1].argmax(dim=-1)
            outputs.append(nxt)
            finished = finished | (nxt == END)
            if bool(finished.all()):
                break
            tokens = nxt[:, None]
        for ids in torch.stack(outputs, dim=1).tolist():
            capped = END not in ids
            ids = ids if capped else ids[: ids.index(END)]
            yield (
                b"".join(self.text[t] for t in ids)
                .decode("utf-8", errors="replace")
                .strip(),
                capped,
            )
