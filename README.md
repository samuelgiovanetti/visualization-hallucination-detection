# HEAT — Hallucination Entropy & Alignment Toolkit

HEAT is a zero-resource, black-box pipeline for quantifying the factual stability of LLM answers. It requires no access to model internals (logits, hidden states, or weights) — only the ability to sample multiple completions from the model through its normal API. It estimates **semantic uncertainty** by sampling several answers to the same question, decomposing each into atomic facts, cross-checking those facts against each other with an **NLI cross-encoder**, and rendering the result as an **HTML heatmap** (green = strong cross-response support, red = higher inconsistency / hallucination risk).

The pipeline doubles as an evaluation harness: it benchmarks its own fact-level judgments against a **Gold Standard** answer, calibrates classification thresholds with Precision-Recall curves, and correlates its support scores against **LLM-as-a-judge** scores to check how well the black-box signal tracks judgment quality.

This was an independent study at Carnegie Mellon University (Applied Generative AI, Dec 2025 – Apr 2026).

## Method

1. **Sampling** — for a given question, take the dataset's predicted answer as the "main" answer and sample several additional completions from the same LLM at higher temperature, producing a small population of independent answers to the same question.
2. **Claim extraction** — split the main answer into sentences and extract atomic facts from each sentence via few-shot prompting, in the style of **FActScore**.
3. **Relevance filtering** — an LLM call scores each extracted fact for relevance to the question, filtering out conversational filler.
4. **Deduplication** — near-duplicate facts are collapsed using NLI entailment.
5. **Cross-checking** — a **DeBERTa-v3 NLI cross-encoder** (`cross-encoder/nli-deberta-v3-large`) builds a support matrix between the main answer's facts and the facts extracted from each sampled alternative.
6. **Optimal alignment** — the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) computes the optimal one-to-one matching between main-answer facts and alternative-answer facts per sample, so each fact is compared against its best counterpart rather than an arbitrary one.
7. **Aggregation** — per-fact support scores are aggregated to the sentence level and projected back onto the original answer text as heatmap coloring.
8. **Calibration** — a **Prometheus-style LLM-as-a-judge** score (1-5) on the gold answer is used as the calibration target: Precision-Recall curves over the NLI support scores yield an optimal classification threshold, and Spearman/Pearson correlation is computed between NLI support and the judge score.

## Results

HEAT's fact-level support scores were validated against LLM-judge (Prometheus-style) labels on 359 "gray-zone" examples — cases the base model got approximately right or ambiguously wrong, where hallucination detection is hardest and most useful:

| Dataset | n | Spearman | Pearson | Agreement with judge |
|---|---|---|---|---|
| TriviaQA | 200 | 0.719 | 0.747 | 82.4% |
| SQuAD | 159 | 0.401 | 0.289 | 70.3% |

TriviaQA's canonical, factoid-style answers give the NLI cross-encoder a cleaner signal. SQuAD's contextual, paraphrase-sensitive answers are harder, and that subset also carries a significant class imbalance (roughly 83% of SQuAD answers were scored as contradictory by the judge), which inflates raw agreement while making correlation less informative — reported here as agreement only for that reason.

These numbers reflect agreement with an LLM judge, not agreement with human-verified ground truth (see Limitations).

## Visualizing claim-level risk

Each processed question produces a standalone HTML heatmap (see `output_heatmaps_triviaqa/` and `output_heatmaps_squad/` for the full generated sets) with:
- Sentence-level coloring based on cross-sample support scores (green = corroborated, red = unsupported/contradicted).
- Color saturation tied to the fraction of relevant facts in that sentence.
- Per-fact support scores, with `[not relevant]` tags for filtered-out facts.
- Gold-alignment labels (Match / Contradiction / Neutral) against the dataset's gold answer.
- Expandable NLI matrices showing the fact-by-fact comparison against every sampled alternative.
- The full text of the main answer plus every sampled alternative, for manual inspection.

Each run also produces an `execution_summary_*.html` rollup: total token usage and processing time, the calibrated PR-curve plot, the calibrated threshold, Spearman/Pearson correlation, NLI support accuracy, and a table of every processed question with links to its individual heatmap.

## Repository contents

- `visualize.py` — the full pipeline (generation, extraction, NLI scoring, Hungarian alignment, calibration, HTML rendering).
- `requirements.txt` — Python dependencies.
- `squad_failed_examples_requested_runs.json`, `incorrect_caliberated_first_200.json` — input datasets (gray-zone / failure-mode examples pulled from SQuAD and TriviaQA runs).
- `output_heatmaps_triviaqa/`, `output_heatmaps_squad/` — generated heatmaps and execution summaries for each dataset, including the results above.

## Requirements

- **Python 3.11+** recommended (tested with 3.11)
- Internet access for API calls and for the first-time download of the NLI weights from Hugging Face
- Sufficient disk space for the first download of the NLI model
- CPU execution is supported and currently used for the NLI cross-encoder

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Edit the following variables (lines 43-46) if needed:

```python
NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-large"
MAX_TOKENS_ANSWER = 1024
MAX_TOKENS_FACTS = 600
DATASET_PATH = "squad_failed_examples_requested_runs.json"
```

### Environment variables

The script calls **Vertex AI Gemini** (`generateContent` on `aiplatform.googleapis.com`). You must set one of the following:

```bash
export GEMINI_API_KEY="your-api-key"
```

or

```bash
export GOOGLE_API_KEY="your-api-key"
```

*Note: The code does not read `GOOGLE_PROJECT_ID`; only one of the API keys above is required.*

On first run:
- **NLTK** automatically downloads `punkt` and `punkt_tab`.
- The NLI model `cross-encoder/nli-deberta-v3-large` is downloaded from Hugging Face.
- The script disables tokenizer parallelism and limits some runtime thread settings to keep execution more stable in local runs.

### Input dataset format

The script accepts either:
- A JSON list of records, or
- A JSON object containing a `records` field.

Each record is expected to contain at least:
- `question`
- `gold_answer_canonical`
- `pred_answer`

It may also include:
- `id`
- `retrieval_score`
- `semantic_entropy`

A minimal example record looks like this:

```json
{
  "id": "1",
  "question": "Who wrote Pride and Prejudice?",
  "gold_answer_canonical": "Jane Austen",
  "pred_answer": "Jane Austen"
}
```

## Usage

Run the full dataset:

```bash
python visualize.py
```

Limit the number of processed questions:

```bash
python visualize.py 5
```

*(This processes only the first 5 questions in the dataset).*

### Output files

The script writes results to the fixed output directory:
`output_heatmaps/`

This directory contains:
- One HTML heatmap per processed record, such as `heatmap_q1.html`
- A final summary file: `execution_summary.html`
- A PR-curve image used by the summary page

### Notable settings in code

| Item | Value in `visualize.py` |
| :--- | :--- |
| **LLM** | `gemini-2.5-flash` |
| **NLI** | `cross-encoder/nli-deberta-v3-large` |
| **Sampling** | `num_answers=10` → 1 main answer + 9 alternatives |
| **Alternative generation** | `temperature=0.9`, `top_p=0.9` |
| **NLI device** | `cpu` in `CrossEncoder(...)` |

## Implementation details and fallback behavior

### Answer preprocessing
- The main answer is taken from `pred_answer` in the dataset.
- Alternative answers are newly generated by the LLM.
- Very short answers are expanded before sentence splitting and fact extraction.

### Fact extraction fallback
If fact extraction fails for a sentence, the original sentence is kept as a fallback atomic fact instead of dropping it entirely.

### Relevance filtering fallback
If the LLM does not return a valid JSON array for fact relevance, the pipeline defaults to treating all extracted facts as relevant.

### Empty-question handling
If a record has an empty question, the pipeline is bypassed for that item and a minimal HTML page is generated with all support scores forced to `0.0`.

### Vertex API retry logic
Requests to Vertex AI are retried automatically on transient failures, including:
- Timeout errors
- Connection errors
- HTTP 429
- HTTP 5xx

The retry loop uses exponential backoff and raises an error only after the maximum retry count is exceeded.

### Token accounting
The script tracks token usage from the Vertex response metadata using `usageMetadata.totalTokenCount`. These values are then reported in the final execution summary.

## Limitations

HEAT's agreement numbers above are measured against an LLM judge, not human-verified ground truth — they show how well the pipeline's black-box signal tracks a Prometheus-style judge, not objective factual accuracy. Beyond that, the underlying methodology has several known structural limitations:

* **Confidently repeated errors (the semantic entropy blind spot):** The pipeline measures internal consistency, not objective truth. If the model is wrong in a highly stable way — all sampled alternatives confidently repeat the same incorrect answer — the pipeline will assign a high support score (green) and fail to flag the hallucination.
* **Broad answer spaces & multiple valid answers:** The method struggles when a question admits multiple valid framings or non-canonical answers. Sampled alternatives may legitimately diverge into different but equally correct topics (e.g., citing "progressive taxation" vs. "social safety nets" for an economic policy question). Low cross-sample agreement here does not necessarily mean the model is hallucinating.
* **Brittleness to surface-form variation / answer aliasing:** Near-correct answers can be heavily penalized if alternatives drift toward aliases, different naming conventions, or near-miss entity references (e.g., "The Joe Strummer Foundation" vs. "Strummerville", or "halfpenny" vs. "new halfpenny"). The NLI support signal is brittle to these variations and can collapse even when the core fact is acceptable.
* **Underspecified prompts:** Context-poor questions (e.g., "Who presided over the assembly?") force the model to explore very different interpretations across samples. This prompt ambiguity produces unstable local evidence, making the heatmap less diagnostically useful.
* **Dataset sensitivity:** Performance is highly dependent on dataset characteristics. It performs well on datasets with canonical, factoid answers (TriviaQA), but correlation and agreement drop on highly contextual datasets (SQuAD) where answers are more sensitive to paraphrase, abstraction level, and discourse framing. Severe class imbalance in the gold labels (as in the SQuAD subset here) further limits how informative agreement/correlation metrics are.
