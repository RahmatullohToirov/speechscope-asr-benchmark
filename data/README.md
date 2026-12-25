# Ovoz evaluation sample

[Google FLEURS](https://huggingface.co/datasets/google/fleurs) by Conneau, Ma, Khanuja, Zhang, Axelrod, Dalmia, Riesa, Rivera and Bapna (2022). See the [paper](https://arxiv.org/abs/2205.12446) and [source revision](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data). Source text and recordings carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution. Code is licensed separately.

[clips.jsonl](clips.jsonl) is a selected and reformatted subset of the two official test TSV files. The raw reference spelling is preserved. The language codes are shortened and the integer prompt ID, WAV basename and sample count at 16 kHz retained. Recordings may repeat a prompt. A prompt ID identifies related content across languages, never a speaker. Full audio stays outside Git.

| Source | Original clips | Distinct prompts | Selected recordings |
|---|---:|---:|---:|
| [Uzbek](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/uz_uz) | 862 | 345 | 128 |
| [US English](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us) | 647 | 350 | 128 |

One Uzbek recording exceeds the single-window duration limit. All 345 Uzbek prompt IDs still have an eligible recording and a corresponding English prompt. See the [selection rule](../PROTOCOL.md#sampling). The chosen recordings contain about 26.55 minutes of Uzbek and 21.38 minutes of English. These are read sentences. The sample cannot establish recognition quality for conversational speech, dialects or code switching.

Run `python -m ovoz.corpus` to verify selection from the original test reference files. Add `--audio` to fetch the two original archives and extract the selected recordings under `.work/`. Downloads are checked against the [pinned hashes](../ovoz/corpus.py).
