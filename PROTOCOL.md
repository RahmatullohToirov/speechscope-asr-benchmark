# Does specifying the language help recognition?

## Design recorded before decoding

For the same recording, compare two uses of multilingual Whisper Small. In **Auto**, choose the most likely language using the model. In **Supplied**, use the recording's dataset language. Both use transcription mode, a single audio window, greedy decoding and no previous text. No translation prompt or test transcription is provided. Reuse the Auto transcript when the language tokens coincide.

The primary outcome is the **reduction in corpus word error rate on Uzbek**, in percentage points, Auto minus Supplied. English is a paired content comparison. Report character error rate, language identification, per-clip wins, ties and losses, and the effect of relaxing apostrophe spelling as descriptive checks. Evaluate both conditions on every chosen clip, including empty or repeated outputs.

## Sampling

Use the test splits of [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data) for `uz_uz` and `en_us`. The [dataset paper](https://arxiv.org/abs/2205.12446) describes the parallel prompts. One prompt may have several readings. Exclude recordings of 30 seconds or longer so no recording has to be split. Keep IDs with an eligible recording on both sides. For the first experiment, rank shared IDs by the SHA-256 digest of `ovoz-v1/{decimal ID}` and take the first 128. For each language and ID, take the lowest SHA-256 digest of the UTF-8 audio basename. The same ordering allows later expansion without changing the original sample.

This yields one pair of readings per prompt. Prompt equivalence controls some content variation. The two recordings can differ in vocabulary, duration, acoustic conditions and speaker. The Uzbek test metadata lists only one gender category. Speaker identifiers are unavailable for clustering.

## Scoring

Start from raw references. Apply Unicode NFKC and case folding, unify common apostrophe variants, keep internal apostrophes and the marks on Uzbek oʻ and gʻ, and treat punctuation including hyphens as boundaries. Keep numbers as written and retain different scripts. Split on whitespace for word error rate. Remove spaces and count Unicode code points for character error rate. Re-score after deleting the retained apostrophes for a sensitivity check.

Each rate divides total unit-cost Levenshtein edits by total reference units. Rates can exceed 100%. For a 95% paired percentile interval, draw 5,000 bootstrap samples of the prompt IDs with replacement, preserving both conditions. Recompute the ratio of sums each time. These intervals describe variability over sampled prompts, with possible dependence between recordings by the same reader.

No parameter tuning or exclusions based on recognition quality. This is a test of providing the correct language when it is known. It does not measure a production language router or establish a cause of differences between languages.
