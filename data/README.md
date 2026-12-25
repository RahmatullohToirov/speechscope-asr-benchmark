# SpeechScope evaluation sample

[Google FLEURS](https://huggingface.co/datasets/google/fleurs) by Conneau, Ma, Khanuja, Zhang, Axelrod, Dalmia, Riesa, Rivera and Bapna (2022). See the [paper](https://arxiv.org/abs/2205.12446) and [source revision](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data). Source text and recordings carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution. Code is licensed separately.

[clips.jsonl](clips.jsonl) is a selected and reformatted subset of the two official test TSV files. The raw reference spelling is preserved. The language codes are shortened and the integer prompt ID, WAV basename and sample count at 16 kHz retained. Recordings may repeat a prompt. A prompt ID identifies related content across languages, never a speaker. Full audio stays outside Git.

| Source | Original clips | Distinct prompts | Selected recordings |
|---|---:|---:|---:|
| [Uzbek](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/uz_uz) | 862 | 345 | 345 |
| [US English](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us) | 647 | 350 | 345 |

One Uzbek recording exceeds the single-window duration limit. All 345 Uzbek prompt IDs still have an eligible recording and a corresponding English prompt. See the [selection rule](../PROTOCOL.md#sampling). The chosen recordings contain about 69.12 minutes of Uzbek and 56.74 minutes of English. These are read sentences. The sample cannot establish recognition quality for conversational speech, dialects or code switching.

Run `python -m speechscope.corpus` to verify selection from the original test reference files. Add `--audio` to fetch the two original archives and extract the selected recordings under `.work/`. Downloads are checked against the [pinned hashes](../speechscope/corpus.py).

## Coverage

The first 256 manifest rows are the unchanged v0.1.0 sample. The next 434 rows extend it to all shared prompt IDs, using the same hash ordering. Each successive pair has one Uzbek and one English recording. The additional prompts do not overlap the original prompts. Only one reading is selected in each language. Five English prompts have no matching Uzbek prompt. No recordings were selected or rejected by model performance.

| Stage | Prompt pairs | Uzbek duration | English duration |
|---|---:|---:|---:|
| Original | 128 | 1,593.24 s | 1,283.08 s |
| Additional | 217 | 2,554.02 s | 2,121.10 s |
| Combined | 345 | 4,147.26 s | 3,404.18 s |

The [recording index](audio-sha256.tsv) pairs original WAV basenames with SHA-256 hashes. All 690 hashes are distinct. File uniqueness does not imply speaker independence. Inference checks each local WAV against this index. Scoring rejects a prediction file that cites a different audio hash.

## Derived files

The [listening desk](../docs/index.html) includes one 16 kHz mono MP3 at 40 kb/s per selected recording. The filename pairs the short language code with the prompt ID. The 160 display values per clip use the square root of each segment's peak amplitude relative to the maximum. These peaks support navigation and carry no word timing information. Both the speech previews and references retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution to Conneau et al. Audio is public read speech. The project does not attempt speaker identification.

The [prediction file](../results/predictions.jsonl) stores a hash of the original WAV, the detected language token, two model outputs and their individual length flags. The [longer run](../results/extended/predictions.jsonl) uses the same keys. These generated strings are model predictions and can contain incorrect text, other scripts and repeated fragments. Decoding a truncated multibyte sequence uses the Unicode replacement character. The scorer treats that character as a boundary. The test references remain unchanged.
