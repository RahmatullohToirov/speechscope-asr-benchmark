# SpeechScope — Multilingual ASR Benchmark

**Does Whisper transcribe Uzbek more accurately when you tell it the language?**

SpeechScope tests automatic speech recognition (ASR) on 345 paired Uzbek and English prompts. It compares two ways of running Whisper Small on each recording and lets you [score another recognizer](REPRODUCE.md#6-compare-one-transcript-per-recording) against either baseline.

On 345 Uzbek recordings, supplying the language reduced character error by **40.16 percentage points**. The word error reduction was **2.31 points**, with a 95% paired bootstrap interval from **−0.51 to +5.28**. On 101 recordings, the transcript came closer to the reference character by character while getting more words wrong.

[**Listen to one of those 101 recordings**](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#uz/1870) · [Explore results](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#results/all/128) · [Study protocol](PROTOCOL.md) · [Reproduce](REPRODUCE.md) · [Offline player](https://github.com/RahmatullohToirov/speechscope-asr-benchmark/releases/latest/download/speechscope-player.zip)

[![The SpeechScope listening desk showing an Uzbek reference and two Whisper Small transcripts for prompt 1897.](docs/preview.png)](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#uz/1897)

## What changed with more data?

SpeechScope covers **all 345 eligible prompts shared by the Uzbek and US English FLEURS test sets**. There is one reading per prompt and language, for 690 recordings and about 126 minutes of speech. For each recording, Whisper Small either chooses the language token itself (**Auto**) or receives the dataset language (**Supplied**). Both paths use the same encoded audio and greedy decoder.

I kept the original 128 pairs and their predictions unchanged, then [specified the follow-up](https://github.com/RahmatullohToirov/speechscope-asr-benchmark/commit/b7b49d21d2f4bfaf78271d79a889fb92a98b56ec) before decoding the other 217 pairs. The original and additional sets share no prompt IDs. Some readers may occur in both.

[![Supplying Uzbek increases word error slightly on the original sample and reduces it on the additional sample. Character error falls substantially in both.](docs/intervals-128.svg)](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#results/additional/128)

| Uzbek sample | Word error reduction | 95% paired interval | Character error reduction |
|---|---:|---:|---:|
| [Original 128](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#results/pilot/128) | −1.43 | −7.02 to +3.84 | +38.16 |
| [Additional 217](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#results/additional/128) | +4.59 | +1.42 to +7.88 | +41.36 |
| [Combined 345](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#results/all/128) | +2.31 | −0.51 to +5.28 | +40.16 |

All differences are Auto minus Supplied in percentage points at 128 generated tokens. Positive values favor supplying the language. The additional sample shows a word-level gain. The combined interval includes zero. The combined estimate reuses both samples, and the 5,000 bootstrap draws measure variation across prompts. They cannot estimate uncertainty across unseen speakers.

## Why do the metrics disagree?

Listen to [prompt 1870](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#uz/1870) and select **Word edits**. Automatic detection chose Arabic. With Uzbek supplied, character edits fell from 69 to 21 but word edits rose from 10 to 11. The reference word `piramidalar` appears as `pyramida lara`. The character score ignores spaces, while the word score charges for splitting and misspelling a word. A change of script also affects character counts.

For the opposite word-level outcome, [prompt 1897](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#uz/1897) drops from 13 to 9 word edits. Switch to [English](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#en/1897) to hear the corresponding sentence. These examples were chosen after scoring. The [interactive table](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#results/all/128) opens every recording behind each count.

| Language | Language token | Word error rate | Character error rate | Outputs at limit |
|---|---|---:|---:|---:|
| Uzbek | Detected | 111.20% | 84.52% | 133 |
| Uzbek | Supplied | 108.89% | 44.36% | 43 |
| English | Detected | 6.80% | 3.05% | 0 |
| English | Supplied | 6.80% | 3.05% | 0 |

Whisper Small identified Uzbek on **20 of 345** clips and English on **345 of 345**. Matching tokens share one prediction. Supplying Uzbek saved 1,056 word deletions but added 733 substitutions and 174 insertions, leaving 149 fewer edits across 6,447 reference words. Insertions can push word error above 100%. By recording, word edits fell on 156 clips, stayed the same on 76 and rose on 113.

[Per-clip scores](results/clips.tsv) · [Transcripts](results/predictions.jsonl) · [All estimates and intervals](results/comparisons.tsv) · [Edit totals](results/summary.json) · [Manifest](data/clips.jsonl)

## What happens when the decoder keeps going?

At least one output reached the 128-token limit on 157 Uzbek recordings. Extending the limit to 224 reduced that count to 122, but it also allowed longer repetitions. Insertions with Uzbek supplied rose from 996 to 1,468. Word error reached 119.25% for Auto and 116.10% for Supplied. This [sensitivity check](results/extended/comparisons.tsv) uses the same recordings. The [longer transcripts](https://rahmatullohtoirov.github.io/speechscope-asr-benchmark/#uz/1897/224) are available alongside the originals.

## Reproduce the scores

Python 3.11 or 3.13 is sufficient for the recorded runs. No account, model download or external package is required.

```sh
git clone https://github.com/RahmatullohToirov/speechscope-asr-benchmark.git
cd speechscope-asr-benchmark
python -S -m unittest discover -s tests
python -S -m speechscope.report
python -S -m speechscope.report --extended
```

Open `docs/index.html` for offline playback. To compare another recognizer, provide one JSON object per line with the original WAV basename in `file` and the transcript in `text`. This example uses the published Auto outputs as a candidate against Supplied.

```sh
python -S -m speechscope.compare --language uz --stage additional --baseline auto --export reproduced/example.jsonl
python -S -m speechscope.compare --language uz --stage additional --baseline supplied --input reproduced/example.jsonl
```

The comparison command reports **baseline minus candidate**, so this example reverses the sign of the table above. See the [reproduction guide](REPRODUCE.md) for audio downloads, model inference, JiWER checks and how to evaluate your own transcripts.

The optional [token-level WER check](REPRODUCE.md#checking-token-boundaries) passes the normalized word lists directly to a proposed TorchEval change. All 5,520 scores across the same 690 recordings agreed with SpeechScope and RapidFuzz. A separate experiment tests what happens when one token contains a space.

## How it works

```mermaid
flowchart LR
    A[Two FLEURS test splits] --> B[345 shared prompt IDs]
    B --> C[One recording per language]
    C --> D[Whisper Small encoder]
    D --> E[Detect language]
    D --> F[Supply dataset language]
    E --> G[Greedy transcription]
    F --> G
    G --> H[Align with reference]
    H --> I[Paired bootstrap]
    H --> J[Listening desk]
```

The [decoder](speechscope/decoder.py) runs a PyTorch forward pass on the [MLX-format Whisper Small checkpoint](https://huggingface.co/mlx-community/whisper-small-mlx/tree/45f3915923c7a79a5a5b5a7d909d39aeb0e5630e). Both conditions use the same encoded audio and greedy decoding. The scoring tools keep apostrophe distinctions in Uzbek. Removing those marks in a secondary check gives 111.03% and 108.17% word error.

## Limits and next experiment

These are short, read sentences with one selected recording per prompt and language. The test metadata lists a single gender category for Uzbek. Readers can recur, and the recordings are not speaker-matched across languages. Differences between languages also reflect spelling, recording conditions, script and recognition training. This is a specific single-window decoder without the full Whisper transcription pipeline’s fallbacks. Results should not be generalized to every Whisper configuration or conversational Uzbek.

A useful follow-up would compare a language-specific model on held-out readers, using the same scoring policy and a separately specified rule for repeated output. [Study design and limitations](PROTOCOL.md) · [Data card](data/README.md)

## Credit

Code under [MIT](LICENSE). Recordings and references adapted from [FLEURS](https://huggingface.co/datasets/google/fleurs) by [Conneau et al. (2022)](https://arxiv.org/abs/2205.12446), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Model and decoding references include [Whisper](https://github.com/openai/whisper) and [MLX Whisper](https://pypi.org/project/mlx-whisper/0.4.3/). Weights are downloaded separately. Please cite the software, dataset and model using [CITATION.cff](CITATION.cff).
