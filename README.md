# Nyaya Search

Can a small parallel question set help Hindi readers search English constitutional text? A kernel ridge model placed the target in the top five for **24 of 47 Hindi questions**, compared with 19 for nearest-question transfer and one for direct matching.

![Top-five hit rates for six retrieval methods](comparison.svg)

## Try a search

After setup, use the saved validation setting to return five ranked excerpts.

```bash
python benchmark.py --query "Right to education"
python benchmark.py --lang hi --query "शिक्षा का अधिकार"
```

The English example returns Article 21A first. The short Hindi phrase returns Article 350A first, which refers to instruction in the mother tongue. This illustrates a failure on a related topic. Scores are ranking values, not probabilities. This research demo does not provide legal advice.

## Data and evaluation

[Vikhram Labs IndicConBench](https://huggingface.co/datasets/vikhram-labs/IndicConBench) provides constitutional excerpts and templated tasks. This adaptation indexes the English premise of each positive entailment example. The parser strips the hypothesis and adds no title or article identifier to the passage. All 465 entries, including the preamble, remain searchable. Two entries share a passage. Each query has one designated target.

The original retrieval split gives 372 training, 46 validation and 47 test article pairs. English word and character TF-IDF use the entire candidate corpus. Character features span 3–5 characters within word boundaries. The blend averages the two cosine scores. The Hindi encoder sees only training questions during fitting.

For Hindi, direct retrieval uses the English blend without translation. Nearest transfer borrows the ranking of the English question paired with the closest Hindi training question. Kernel ridge predicts an entire ranking score vector from Hindi character similarities. It solves the regularized training Gram system and combines paired English rankings. Validation mean reciprocal rank selected a penalty of 0.01 from five values. No test labels enter that choice.

## Held-out results

| Method | MRR | Hit@1 | Hit@5 |
| --- | --- | --- | --- |
| word | 0.530 | 0.447 | 0.660 |
| char | 0.508 | 0.340 | 0.766 |
| blend | 0.533 | 0.404 | 0.702 |
| hi_direct | 0.025 | 0.021 | 0.021 |
| hi_nearest | 0.267 | 0.149 | 0.404 |
| hi_ridge | 0.329 | 0.191 | 0.511 |

Mean reciprocal rank averages the inverse target position. Hit@k counts targets within k places using midranks for ties. A complete tie gets rank 233. The first item recorded for a tie follows corpus order. The JSON includes per-question rankings and the validation search.

The character model has the highest English top-five rate, while the word model has the highest first-place rate. Article 130 falls to rank 398 for Hindi ridge. These prompts quote titles and share templates. The small paired test set cannot establish performance on independently written citizen questions. A useful next evaluation would collect paraphrases and allow multiple relevant passages.

## Reproduce the experiment

From the repository root with Python 3.13 and curl installed, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data.py
python -m unittest -v
python benchmark.py
python report.py
```

The first download requires internet access. [data.py](data.py) verifies SHA-256 checksums and caches the source locally. Raw data stays out of Git. [benchmark.py](benchmark.py) regenerates [results.json](results.json) on CPU. [report.py](report.py) prints the Markdown table and rebuilds the figure. Values may vary slightly across numerical libraries.

## Provenance

Independent, AI-assisted implementation. The evaluation above uses a custom protocol. All reported measurements come from running the code in this repository.
