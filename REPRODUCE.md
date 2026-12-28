# Reproducing SpeechScope

Run commands from the repository root. Use a fresh directory for new results. The reference machine ran Python 3.11.18 on Apple M5 with PyTorch 2.15.0, MPS and batches of eight. Recorded scoring is independent of the inference hardware.

## 1. Score the published outputs

```sh
python -S -m unittest discover -s tests
python -S -m speechscope.report
python -S -m speechscope.report --extended
```

Each report checks SHA-256 digests for the sample and the selected prediction stream, joins by prompt and language, checks filenames, and recomputes every score, interval, SVG interval chart and transcript data file byte for byte. The [main predictions](results/predictions.jsonl) and [longer predictions](results/extended/predictions.jsonl) are complete. The first 256 prediction lines in each file retain the original release hashes. The tests confirm that both runs used the same WAV hashes and that all uncapped main outputs were unchanged in the longer run.

## 2. Recover the speech

```sh
python -m speechscope.corpus
python -m speechscope.corpus --audio
python -S -m speechscope.report --verify-audio
python -S -m speechscope.report --extended --verify-audio
```

The first command downloads only the two source TSVs. The second uses `curl` to fetch approximately 810 MB of test audio. Downloads remain under `.work/` and can resume. The program checks both archives and extracts only the selected numeric WAV names. Both report commands check each extracted recording against its saved SHA-256.

## 3. Decode both conditions

Create a Python 3.11 virtual environment and activate it. On Windows, the activation script is in `.venv\Scripts`. Use the CPU if the machine lacks the requested accelerator.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python -m speechscope.infer --device mps --batch 8 --output reproduced/main.jsonl --also-extended reproduced/long.jsonl
python -m speechscope.report --predictions reproduced/main.jsonl --verify-audio --output reproduced/main
python -m speechscope.report --extended --predictions reproduced/long.jsonl --verify-audio --output reproduced/long
```

Other device choices are `cpu` and `cuda`. The first inference call downloads the [481 MB checkpoint](https://huggingface.co/mlx-community/whisper-small-mlx/tree/45f3915923c7a79a5a5b5a7d909d39aeb0e5630e) and the [MLX Whisper 0.4.3 wheel](https://pypi.org/project/mlx-whisper/0.4.3/). The wheel is opened as a zip for its byte vocabulary and mel filters. No MLX runtime is needed. Both downloads have [pinned hashes](speechscope/decoder.py). To reuse a local checkpoint, add `--weights /path/to/weights.npz` to inference and decoder verification.

The first 128 pairs were originally decoded in two separate runs. For the additional 217 pairs, the generator saved both prefixes from a single greedy pass. The 128-token transcript cuts the token sequence before converting the token bytes into Unicode. This also handles a limit inside a multibyte character. To reconstruct the two stages separately, add `--stage pilot` or `--stage additional`. Use `--limit 224` without `--also-extended` for only the longer run. The 128-pair boundary aligns with batches of eight. To replay the exact published order, concatenate the pilot and additional JSONL files for each limit. Scoring joins on keys and accepts either order.

The recorded run expands the checkpoint weights to FP32. A periodic Hann window of 400 samples, a hop of 160 and 80 mel bins produce 3,000 frames from the right-padded 30-second window. A single start token selects the most likely of 99 language tokens. The transcription prefix then includes the selected language, the transcribe token and the no-timestamps token. Each decoding step permits normal text or end-of-text. Greedy decoding stops at end-of-text or the limit. There is no beam search, temperature fallback, suppression of ordinary text, prior transcript or repetition filter.

The two paths share the same encoder output. Identical language tokens share one transcript. The supplied pass runs only for mismatches. The cache keeps past self-attention keys and values and reuses encoder projections. The inference path never passes the reference transcript to the model.

Compare `reproduced/main/results/summary.json` and `reproduced/long/results/extended/summary.json` with the published summaries. Different hardware and batch sizes can change close token decisions and subsequent repetitions. The byte-for-byte guarantee applies to rescoring the frozen predictions.

## 4. Independent checks

```sh
python -m pip install -r requirements-verify.txt
python -m speechscope.verify --decoder
python -m speechscope.verify --predictions results/extended/predictions.jsonl
```

[JiWER](https://pypi.org/project/jiwer/4.0.0/) checks both error rates for each recording, condition and spelling rule. It uses the same normalized strings, so this validates edit counting separately from the normalization rules. The CPU decoder comparison loads the same weights into [OpenAI Whisper](https://github.com/openai/whisper) with transposed convolution kernels and renamed layers. It checks all language token prefixes, features, encoder states, detected language and nine successive greedy choices for each recording in the first prompt pair. The [numerical checks](speechscope/verify.py) allow small floating-point differences. This limited comparison does not establish model parity on every input.

### Checking token boundaries

The optional [comparison](speechscope/verify_tokens.py) uses the [proposed TorchEval implementation](https://github.com/RahmatullohToirov/torcheval/commit/bcc825b3c082493422d934ad78f8adba0d9e728e) for [issue #217](https://github.com/meta-pytorch/torcheval/issues/217). It takes the word lists produced by SpeechScope directly. The main scoring pipeline still uses only the standard library.

From the repository root on macOS or Linux, run the following in a fresh environment with Python 3.11 and Git.

```sh
python3.11 -m venv .work/wer-env
. .work/wer-env/bin/activate
if [ "$(uname -s)" = Darwin ]; then
    python -m pip install torch==2.8.0
else
    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
fi
python -m pip install numpy==2.3.5 rapidfuzz==4.0.1
git init -q .work/wer
git -C .work/wer fetch --depth=1 https://github.com/RahmatullohToirov/torcheval.git bcc825b3c082493422d934ad78f8adba0d9e728e
git -C .work/wer checkout --detach FETCH_HEAD
PYTHONPATH=.work/wer python -m speechscope.verify_tokens
```

The script checks both prediction files, the manifest and the two TorchEval source files by SHA-256. It compares the edit distance on every recording with RapidFuzz and TorchEval using identical normalized words. Two decoding limits, two language settings and two spelling rules give eight scores for each of 690 recordings. All 5,520 scores matched. For each of the eight settings, one batch, incremental updates and merged states gave the same corpus rate within floating-point tolerance. This checks edit counting and aggregation. The normalization rules are shared.

The synthetic check uses the tokens `a`, `b`, `a b` and `oʻ`. It enumerates zero to three predicted tokens and one to three reference tokens. The three implementations agree on all 7,140 pairs. Joining each list with spaces and splitting it again changes 4,405 scores. For example, `["a b"]` and `["a", "b"]` become the same string. This deliberately ambiguous vocabulary tests boundary preservation. It does not estimate how often the problem occurs in FLEURS.

## 5. Inspect the player

Open `docs/index.html` directly. The results tab switches between original, additional and combined samples at either limit. Each cell in the Uzbek table opens its corresponding audio cases. The download includes both languages in the selected stage. To regenerate listening copies after extracting the sources, run `python -m speechscope.previews` with FFmpeg and its libmp3lame encoder on PATH. Encoding can vary by FFmpeg version. The checked-in copies used FFmpeg 9.0.2. The speech recognizer uses the original WAVs.

```sh
python -m pip install playwright==1.50.0 ruff==0.14.10
python -m playwright install chromium --only-shell
python tests/browser.py
ruff check speechscope tests
ruff format --check speechscope tests
```

[CI](.github/workflows/verify.yml) checks recorded scoring on Linux and Windows, compares the metrics with JiWER and exercises playback, filters, deep links and layouts in Chromium. Downloading the model and running GPU inference are separate local steps.

## 6. Compare one transcript per recording

A recognizer without a language detector needs only a JSONL file with `file` and `text` strings on each line. Use original WAV basenames from the manifest. The following example exports the recorded automatic transcripts for the 217 additional Uzbek prompts and compares them with the supplied-language baseline.

```sh
python -S -m speechscope.compare --language uz --stage additional --baseline auto --export reproduced/example.jsonl
python -S -m speechscope.compare --language uz --stage additional --baseline supplied --input reproduced/example.jsonl
```

Replace the file with another recognizer’s output to evaluate it. Empty strings count as empty transcripts. Unknown, missing and duplicate filenames fail the comparison. Choose `--language uz` or `--language en` and `--stage pilot`, `--stage additional` or `--stage all`. Add `--limit 224` to select the longer baseline. Keep runs separate from tuning. Report how transcripts were generated and which test prompts were previously inspected.

This command reports baseline minus candidate. Positive values mean fewer errors for the candidate. In the example above the baseline is Supplied, so the difference has the opposite sign to the main Auto minus Supplied comparison.

## 7. Score another paired decoder

Produce one JSON object per clip on its own line, using the fields in [the original stream](results/predictions.jsonl). Match the manifest’s integer `prompt`, `lang` and `file`. Include the source WAV `sha256`, the `detected` language code, the two string transcripts `auto` and `supplied`, and boolean `auto_capped` and `supplied_capped` flags. Identical language tokens must share a transcript and cap status.

```sh
python -m speechscope.report --predictions my-run.jsonl --verify-audio --output reproduced/my-run
```

The report requires every clip exactly once. It always takes the reference from the pinned manifest. Use the generated tables for comparison and document the decoding settings. Keep the original results alongside any new experiment.
