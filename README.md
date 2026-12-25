# Ovoz

**Does Whisper transcribe Uzbek more accurately when you tell it the language?**

Ovoz runs a paired speech recognition experiment on 128 prompts read in Uzbek and English. For each of the 256 recordings, it compares automatic language detection with the dataset language supplied to the same model.

[**Listen to a recording**](https://rahmatullohtoirov.github.io/ovoz-asr-benchmark/#uz/1897) · [Compare both experiments](https://rahmatullohtoirov.github.io/ovoz-asr-benchmark/#results) · [Study protocol](PROTOCOL.md) · [Reproduce the run](REPRODUCE.md) · [Downloads](https://github.com/RahmatullohToirov/ovoz-asr-benchmark/releases/latest)

[![The Ovoz listening desk showing an Uzbek reference and two Whisper Small transcripts for prompt 1897.](docs/preview.png)](https://rahmatullohtoirov.github.io/ovoz-asr-benchmark/#uz/1897)

## Closer spelling did not produce a clear word-level gain

Whisper Small chose the Uzbek language token on **9 of 128** Uzbek clips. Supplying the correct token lowered character error by **38.16 percentage points**. Whole words remained difficult. Supplying Uzbek saved 347 deletions but added 226 substitutions and 156 insertions, for 35 more word edits in total.

| Language | Language token | Word error | Character error | Outputs at limit |
|---|---|---:|---:|---:|
| Uzbek | Detected | 109.50% | 84.54% | 48 |
| Uzbek | Supplied | 110.93% | 46.39% | 22 |
| English | Detected | 7.29% | 3.56% | 0 |
| English | Supplied | 7.29% | 3.56% | 0 |

The primary estimate was **−1.43 points** of Uzbek word error reduction. Its paired 95% bootstrap interval spans **−7.02 to +3.84**. The supplied token produced fewer word edits on 54 recordings, the same number on 27 and more on 47. On English, the automatic token matched the supplied one on all 128 recordings, so the two conditions share the same output.

Word error can exceed 100% because insertions add errors without adding reference words. A single wrong character can also turn an entire word into a substitution. The character metric counts differences between scripts, so a change in script can account for some improvement.

[Per-clip counts](results/clips.tsv) · [Raw predictions](results/predictions.jsonl) · [Totals and intervals](results/summary.json) · [Sample manifest](data/clips.jsonl)

## Listen to the same prompt in both languages

Start with [prompt 1897 in Uzbek](https://rahmatullohtoirov.github.io/ovoz-asr-benchmark/#uz/1897). Automatic detection chose Arabic. Supplying Uzbek reduced the word edits from 13 to 9. Choose **Word edits** to inspect the alignment. Switch to [English](https://rahmatullohtoirov.github.io/ovoz-asr-benchmark/#en/1897) to hear the corresponding sentence.

For a different outcome, [prompt 1772](https://rahmatullohtoirov.github.io/ovoz-asr-benchmark/#uz/1772) has nine edits in both conditions despite visibly different transcripts. These examples illustrate the scoring rule. The estimates use the complete sample.

## When the decoder keeps going

On 61 Uzbek recordings, at least one output reached the main run’s 128-token limit. After inspecting that result, I repeated the experiment with 224 tokens on all 256 clips.

| Uzbek output limit | Auto WER | Supplied WER | Auto CER | Supplied CER |
|---|---:|---:|---:|---:|
| 128 tokens | 109.50% | 110.93% | 84.54% | 46.39% |
| 224 tokens | 115.19% | 121.95% | 88.20% | 51.37% |

The longer run reduced the number of Uzbek clips hitting either limit to 46. It also allowed longer repetitions. Supplied-token insertions rose from 430 to 704. This [sensitivity check](results/extended/summary.json) uses the same audio, with a paired interval of −19.60 to +4.40 points for word error reduction. It provides no independent replication.

## Reproduce the scores

Python 3.11 or 3.13 is sufficient for the recorded runs. No account, model download or external package is required.

```sh
git clone https://github.com/RahmatullohToirov/ovoz-asr-benchmark.git
cd ovoz-asr-benchmark
python -S -m unittest discover -s tests
python -S -m ovoz.report
python -S -m ovoz.report --extended
```

Open `docs/index.html` locally for playback. See the [reproduction guide](REPRODUCE.md) for original audio, inference, independent checks and a new prediction file.

## How it works

```mermaid
flowchart LR
    A[Two FLEURS test splits] --> B[128 shared prompt IDs]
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

The [decoder](ovoz/decoder.py) runs a PyTorch forward pass on the [MLX-format Whisper Small checkpoint](https://huggingface.co/mlx-community/whisper-small-mlx/tree/45f3915923c7a79a5a5b5a7d909d39aeb0e5630e). Both conditions use the same encoded audio and greedy decoding. The scoring tools keep apostrophe distinctions in Uzbek. Removing those marks in a secondary check gives 109.30% and 110.24% word error.

## Limits and next experiment

These are short, read sentences with one selected recording per prompt and language. The test metadata lists a single gender category for Uzbek. Readers can recur, and the recordings are not speaker-matched across languages. Differences between languages also reflect spelling, recording conditions, script and recognition training. This is a specific single-window decoder without the full Whisper transcription pipeline’s fallbacks. Results should not be generalized to every Whisper configuration or conversational Uzbek.

A useful follow-up would compare a language-specific model on held-out readers, using the same scoring policy and a separately specified rule for repeated output. [Study design and limitations](PROTOCOL.md) · [Data card](data/README.md)

## Credit

Code under [MIT](LICENSE). Recordings and references adapted from [FLEURS](https://huggingface.co/datasets/google/fleurs) by [Conneau et al. (2022)](https://arxiv.org/abs/2205.12446), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Model and decoding references include [Whisper](https://github.com/openai/whisper) and [MLX Whisper](https://pypi.org/project/mlx-whisper/0.4.3/). Weights are downloaded separately. Please cite the software, dataset and model using [CITATION.cff](CITATION.cff).
