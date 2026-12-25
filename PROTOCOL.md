# Does specifying the language help recognition?

## Design recorded before decoding

For the same recording, compare two uses of multilingual Whisper Small. In **Auto**, choose the most likely language using the model. In **Supplied**, use the recording's dataset language. Both use transcription mode, a single audio window, greedy decoding and no previous text. No translation prompt or test transcription is provided. Reuse the Auto transcript when the language tokens coincide.

The primary outcome is the **reduction in corpus word error rate on Uzbek**, in percentage points, Auto minus Supplied. English is a paired content comparison. Report character error rate, language identification, per-clip wins, ties and losses, and the effect of relaxing apostrophe spelling as descriptive checks. Evaluate both conditions on every chosen clip, including empty or repeated outputs.

## Sampling

Use the test splits of [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data) for `uz_uz` and `en_us`. The [dataset paper](https://arxiv.org/abs/2205.12446) describes the parallel prompts. One prompt may have several readings. Exclude recordings of 30 seconds or longer so no recording has to be split. Keep IDs with an eligible recording on both sides. For the first experiment, rank shared IDs by the SHA-256 digest of `ovoz-v1/{decimal ID}` and take the first 128. For each language and ID, take the lowest SHA-256 digest of the UTF-8 audio basename. The original sampling key stays fixed across software releases so the ordering and the original sample remain reproducible.

This yields one pair of readings per prompt. Prompt equivalence controls some content variation. The two recordings can differ in vocabulary, duration, acoustic conditions and speaker. The Uzbek test metadata lists only one gender category. Speaker identifiers are unavailable for clustering.

## Scoring

Start from raw references. Apply Unicode NFKC and case folding, unify common apostrophe variants, keep internal apostrophes and the marks on Uzbek oʻ and gʻ, and treat punctuation including hyphens as boundaries. Keep numbers as written and retain different scripts. Split on whitespace for word error rate. Remove spaces and count Unicode code points for character error rate. Re-score after deleting the retained apostrophes for a sensitivity check.

Each rate divides total unit-cost Levenshtein edits by total reference units. Rates can exceed 100%. For a 95% paired percentile interval, draw 5,000 bootstrap samples of the prompt IDs with replacement, preserving both conditions. Recompute the ratio of sums each time. These intervals describe variability over sampled prompts, with possible dependence between recordings by the same reader.

No parameter tuning or exclusions based on recognition quality. This is a test of providing the correct language when it is known. It does not measure a production language router or establish a cause of differences between languages.

## Implementation record after decoding

The main run used 128 generated tokens. After seeing frequent truncation, a second run used 224 with the original sample, weights, hardware and batch size. The limit was an implementation choice. The initial design did not fix a numeric limit. The second result is exploratory. All recordings remain in both analyses.

The verification code applies Unicode quote mapping before NFKC and case folding, preserves marks after Uzbek o and g even at word ends, and scores combining marks as code points. An apostrophe serving as a closing quote immediately after an Uzbek o or g may be retained. The relaxed rule drops retained apostrophes. The primary word alignment breaks edit ties in diagonal, deletion, insertion order. Other valid minimum paths may change the breakdown of edits while preserving the total. The paired interval uses seed 601 and linear interpolation at the 2.5th and 97.5th percentiles.

The browser shows representative prompt 1897 on first load for its short, legible output and visible script change. It was selected for explanation after scoring. All 128 prompts remain searchable, including examples where the supplied tag produced more errors.

## Expansion plan recorded before decoding the remaining prompts

Keep the v0.1.0 sample and predictions intact as the first 128 prompt pairs. Continue the original SHA-256 ordering through **all 345 eligible prompt pairs**. The additional 217 prompts have no prompt ID in common with the first 128. They may share readers. No new selection by difficulty or language recognition is allowed.

The main question for the additional sample is whether supplying Uzbek reduces corpus WER at 128 generated tokens. Report the paired word and character error reductions in percentage points, with the same 5,000 prompt draws and seed 601. Keep the 224-token limit as a sensitivity check. Greedy decoding has no look-ahead. Collect both limits in the same run by stopping each token sequence at its first end marker or the specified limit, before converting bytes to text. Keep the original 128 pairs' two previously recorded runs unchanged.

Report the original, additional and combined estimates separately. The combined estimate includes all prompts observed in both stages. For this finite set, the bootstrap is a description of prompt variability under resampling. It cannot measure variation across unseen speakers. As a diagnostic, count per-clip disagreements between the direction of word and character edits. A tie in either metric stays separate from a reversal. Same-token cases remain in every aggregate.
