"""Optional independent checks with JiWER and OpenAI's Whisper implementation."""

import argparse
from pathlib import Path

from .corpus import CACHE, manifest, read
from .metrics import measure, words
from .report import MODES, PREDICTIONS, join


def verify_rates(records):
    import jiwer

    checked = 0
    for row in records:
        for mode in MODES:
            for loose in (False, True):
                ref, hyp = [
                    words(row[k], row["lang"], loose=loose) for k in ("reference", mode)
                ]
                c, _ = measure(row["reference"], row[mode], row["lang"], loose=loose)
                rates = (
                    jiwer.wer(" ".join(ref), " ".join(hyp)),
                    jiwer.cer("".join(ref), "".join(hyp)),
                )
                if rates != (c.errors / c.n, c.char_errors / c.chars):
                    raise ValueError(f"Edit disagreement on {row['file']}")
                checked += 1
    print(f"JiWER matched {checked} WER and CER pairs")


def verify_decoder(weights):
    import torch
    import whisper
    from whisper.model import ModelDimensions, Whisper
    from whisper.tokenizer import get_tokenizer
    from .decoder import (
        LANGS,
        FIRST_LANG,
        START,
        TRANSCRIBE,
        NO_TIMES,
        END,
        audio,
        features,
    )
    from .infer import load_model, compare

    torch.set_num_threads(4)
    with torch.inference_mode():
        model = load_model("cpu", weights)
        original = Whisper(
            ModelDimensions(80, 1500, 768, 12, 12, 51865, 448, 768, 12, 12)
        ).eval()
        state = {}
        for key, tensor in model.w.items():
            k = key.replace(".mlp1.", ".mlp.0.").replace(".mlp2.", ".mlp.2.")
            state[k] = (
                tensor.transpose(1, 2)
                if k.startswith("encoder.conv") and k.endswith(".weight")
                else tensor
            )
        state["encoder.positional_embedding"] = original.encoder.positional_embedding
        original.load_state_dict(state, strict=True)
        # Cut the token sequence before converting bytes to Unicode.
        pieces = {v: k for k, v in model.text.items() if len(v) == 1}
        ids = [pieces[b"a"]] * 127 + [pieces[b"\xc3"], pieces[b"\xa9"], END]
        if model.transcript(ids, 128) != ("a" * 127 + "�", True) or model.transcript(
            ids, 224
        ) != ("a" * 127 + "é", False):
            raise ValueError("Byte boundary handling failed")
        for i, code in enumerate(LANGS):
            tok = get_tokenizer(True, language=code, task="transcribe")
            if tok.sot_sequence_including_notimestamps != (
                START,
                FIRST_LANG + i,
                TRANSCRIBE,
                NO_TIMES,
            ):
                raise ValueError(f"Token mismatch for {code}")
        for row in manifest()[:2]:
            x = audio(CACHE / row["lang"] / row["file"], row["samples"])
            standard = whisper.log_mel_spectrogram(whisper.pad_or_trim(x))
            torch.testing.assert_close(features(x, model.filters), standard)
            memory = model.encode(x[None])
            reference = original.encoder(standard[None])
            torch.testing.assert_close(
                model.positions, original.encoder.positional_embedding
            )
            # The MLX convolution kernels use a transposed view. Allow small
            # floating-point differences from upstream's contiguous tensors.
            torch.testing.assert_close(memory, reference, atol=0.003, rtol=0.0001)
            if float((memory - reference).abs().mean()) > 0.00001:
                raise ValueError("Encoder mean absolute difference exceeds 1e-5")
            predicted = model.detect(memory)
            lid = original.decoder(torch.tensor([[START]]), reference)[
                0, 0, FIRST_LANG : FIRST_LANG + len(LANGS)
            ]
            if predicted != [LANGS[int(lid.argmax())]]:
                raise ValueError("Language decision mismatch")
            lang = row["lang"]
            tag = FIRST_LANG + LANGS.index(lang)
            cache = {}
            prefix = torch.tensor([[START, tag, TRANSCRIBE, NO_TIMES]])
            for step in range(9):
                tokens = prefix if not step else prefix[:, -1:]
                logits = model.logits(
                    tokens, memory, cache, prefix.size(1) - tokens.size(1)
                )
                other = original.decoder(prefix, reference)[:, -1]
                torch.testing.assert_close(logits, other, atol=0.0005, rtol=0.0001)
                best = other[:, :50258].argmax(-1, keepdim=True)
                if not torch.equal(best, logits[:, :50258].argmax(-1, keepdim=True)):
                    raise ValueError("Next token mismatch")
                prefix = torch.cat([prefix, best], dim=1)
            # Stopping the same greedy path earlier must match a shorter decode.
            short = next(compare(model, memory, lang, (8,)))
            combined = next(compare(model, memory, lang, (8, 12)))
            if short[8] != combined[8]:
                raise ValueError("Different prefixes across decoding limits")
            print(lang, "features, encoder states and nine cached decoding steps match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    args = parser.parse_args()
    verify_rates(join(manifest(), read(args.predictions)))
    if args.decoder:
        verify_decoder(args.weights)
