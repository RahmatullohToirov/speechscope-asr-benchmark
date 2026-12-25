# Reproducing Ovoz

Run commands from the repository root. Use a fresh directory for new results. The reference machine ran Python 3.11.18 on Apple M5 with PyTorch 2.15.0, MPS and batches of eight. Recorded scoring is independent of the inference hardware.

## 1. Score the published outputs

```sh
python -S -m unittest discover -s tests
python -S -m ovoz.report
python -S -m ovoz.report --extended
```

Each report checks SHA-256 digests for the sample and the selected prediction stream, joins by prompt and language, checks filenames, and recomputes every score, interval and browser data file byte for byte. The [main predictions](results/predictions.jsonl) and [longer predictions](results/extended/predictions.jsonl) are complete. The tests confirm that both runs used the same WAV hashes and that all uncapped main outputs were unchanged in the longer run.

## 2. Recover the speech

```sh
python -m ovoz.corpus
python -m ovoz.corpus --audio
python -S -m ovoz.report --verify-audio
python -S -m ovoz.report --extended --verify-audio
```

The first command downloads only the two source TSVs. The second uses `curl` to fetch approximately 810 MB of test audio. Downloads remain under `.work/` and can resume. The program checks both archives and extracts only the selected numeric WAV names. Both report commands check each extracted recording against its saved SHA-256.

## 3. Decode both conditions

Create a Python 3.11 virtual environment and activate it. On Windows, the activation script is in `.venv\Scripts`. Use the CPU if the machine lacks the requested accelerator.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python -m ovoz.infer --device mps --batch 8 --output reproduced/main.jsonl
python -m ovoz.infer --device mps --batch 8 --limit 224 --output reproduced/long.jsonl
python -m ovoz.report --predictions reproduced/main.jsonl --verify-audio --output reproduced/main
python -m ovoz.report --extended --predictions reproduced/long.jsonl --verify-audio --output reproduced/long
```

Other device choices are `cpu` and `cuda`. The first inference call downloads the [481 MB checkpoint](https://huggingface.co/mlx-community/whisper-small-mlx/tree/45f3915923c7a79a5a5b5a7d909d39aeb0e5630e) and the [MLX Whisper 0.4.3 wheel](https://pypi.org/project/mlx-whisper/0.4.3/). The wheel is opened as a zip for its byte vocabulary and mel filters. No MLX runtime is needed. Both downloads have [pinned hashes](ovoz/decoder.py). To reuse a local checkpoint, add `--weights /path/to/weights.npz` to inference and decoder verification.

The recorded run expands the checkpoint weights to FP32. A periodic Hann window of 400 samples, a hop of 160 and 80 mel bins produce 3,000 frames from the right-padded 30-second window. A single start token selects the most likely of 99 language tokens. The transcription prefix then includes the selected language, the transcribe token and the no-timestamps token. Each decoding step permits normal text or end-of-text. Greedy decoding stops at end-of-text or the limit. There is no beam search, temperature fallback, suppression of ordinary text, prior transcript or repetition filter.

The two paths share the same encoder output. Identical language tokens share one transcript. The supplied pass runs only for mismatches. The cache keeps past self-attention keys and values and reuses encoder projections. The inference path never passes the reference transcript to the model.

Compare `reproduced/main/results/summary.json` and `reproduced/long/results/extended/summary.json` with the published summaries. Different hardware and batch sizes can change close token decisions and subsequent repetitions. The byte-for-byte guarantee applies to rescoring the frozen predictions.

## 4. Independent checks

```sh
python -m pip install -r requirements-verify.txt
python -m ovoz.verify --decoder
python -m ovoz.verify --predictions results/extended/predictions.jsonl
```

[JiWER](https://pypi.org/project/jiwer/4.0.0/) checks both error rates for each recording, condition and spelling rule. It uses the same normalized strings, so this validates edit counting separately from the normalization rules. The CPU decoder comparison loads the same weights into [OpenAI Whisper](https://github.com/openai/whisper) with transposed convolution kernels and renamed layers. It checks all language token prefixes, features, encoder states, detected language and nine successive greedy choices for each recording in the first prompt pair. The [numerical checks](ovoz/verify.py) allow small floating-point differences. This limited comparison does not establish model parity on every input.

## 5. Inspect the player

Open `docs/index.html` directly. To regenerate listening copies after extracting the sources, run `python -m ovoz.previews` with FFmpeg and its libmp3lame encoder on PATH. Encoding can vary by FFmpeg version. The checked-in copies used FFmpeg 9.0.2. The speech recognizer uses the original WAVs.

```sh
python -m pip install playwright==1.50.0 ruff==0.14.10
python -m playwright install chromium --only-shell
python tests/browser.py
ruff check ovoz tests
ruff format --check ovoz tests
```

[CI](.github/workflows/verify.yml) checks recorded scoring on Linux and Windows, compares the metrics with JiWER and exercises playback, filters, deep links and layouts in Chromium. Downloading the model and running GPU inference are separate local steps.

## 6. Score another decoder

Produce one JSON object per clip on its own line, using the fields in [the original stream](results/predictions.jsonl). Match the manifest’s integer `prompt`, `lang` and `file`. Include the source WAV `sha256`, the `detected` language code, the two string transcripts `auto` and `supplied`, and boolean `auto_capped` and `supplied_capped` flags. Identical language tokens must share a transcript and cap status.

```sh
python -m ovoz.report --predictions my-run.jsonl --verify-audio --output reproduced/my-run
```

The report requires every clip exactly once. It always takes the reference from the pinned manifest. Use the generated tables for comparison and document the decoding settings. Keep the original results alongside any new experiment.
