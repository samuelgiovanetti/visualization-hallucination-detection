# Semantic Entropy & Alignment Heatmap

A pipeline that estimates **semantic uncertainty** in LLM answers by sampling multiple completions, extracting atomic facts, aligning alternatives with an **NLI cross-encoder** and the **Hungarian algorithm**, and generating an **HTML heatmap** (green = strong cross-response support, red = higher inconsistency / hallucination risk).

The pipeline also serves as an evaluation tool by benchmarking the extracted facts against a **Gold Standard**, calibrating classification thresholds with Precision-Recall curves, and comparing the resulting support scores against LLM-as-a-judge scores.

## Pipeline Architecture

<img width="2708" height="1568" alt="Pipeline Architecture Diagram" src="https://github.com/user-attachments/assets/a46d54c0-41b7-40c1-9705-6ba2213d53ff" />

*The diagram illustrates the end-to-end workflow: from sampling LLM completions and extracting atomic facts, to computing NLI entailment matrices, visualizing the support heatmap, and calibrating thresholds using Prometheus validation.*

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

Edit the following variables (lines 43–46) if needed:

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

## What the pipeline does

1. **Generation:** Uses the dataset prediction as the main answer and samples several alternative answers from Gemini with different decoding randomness.
2. **Global Eval:** Evaluates the main answer against the gold standard using an LLM-as-a-judge setup inspired by Prometheus, producing a score from 1 to 5.
3. **Short-answer normalization:** Expands very short answers into a fuller form such as *The answer is ...* before downstream processing, because short spans are handled less reliably by the NLI stage.
4. **Segmentation:** Splits the main answer into sentences with NLTK and extracts atomic facts from each sentence via few-shot prompting (FActScore-style).
5. **Filtering:** Scores fact relevance to the question using the LLM, which returns a JSON boolean array to filter out conversational filler and keep only meaningful facts.
6. **Deduplication:** Removes near-duplicate facts using the NLI cross-encoder and an entailment threshold.
7. **Local Eval:** Evaluates each relevant fact against the gold answer using both:
   - An LLM-based fact judge
   - The local NLI cross-encoder
8. **Support Matrix:** Builds NLI support matrices between main-answer facts and facts extracted from each alternative answer.
9. **Matching:** Applies `scipy.optimize.linear_sum_assignment` (Hungarian algorithm) to compute optimal one-to-one matches between main facts and alternative facts.
10. **Aggregation:** Computes support scores for each fact and aggregates them into sentence-level support scores.
11. **Visualization:** Writes HTML heatmaps with sentence coloring, per-fact support, relevance labels, and expandable NLI matrices.
12. **Calibration:** Computes optimal classification thresholds with Precision-Recall curves using Prometheus >= 4 as the positive target.
13. **Benchmarking:** Computes correlation statistics between NLI support and Prometheus scores, and summarizes all processed examples in a final report.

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

## Output

### Individual Heatmaps

Each heatmap includes:
- Sentence-level colors based on support scores across sampled answers.
- Color saturation tied to the fraction of relevant facts per sentence.
- Atomic facts with per-fact support scores.
- `[not relevant]` labels for facts filtered as irrelevant.
- Gold alignment labels such as Match, Contradiction, or Neutral.
- Expandable NLI fact matrices for each alternative answer.
- A section showing the main response and all generated alternatives.

Empty questions produce a bypass HTML page explaining why the item was skipped and forcing scores to `0.0`.

### Execution Summary (`execution_summary.html`)

The final summary contains:
- Total token usage and total processing time.
- A dynamically generated Precision-Recall curve plot.
- Calibrated threshold(s) based on Prometheus >= 4.
- Spearman correlation between the NLI Support Score and the Prometheus score.
- Pearson correlation between the NLI Support Score and the Prometheus score.
- NLI Support Accuracy computed from the calibrated threshold.
- A table of all processed queries with report links and pass/fail alignment highlights.

## Limitations

While HEAT provides granular visualization of answer stability, the underlying methodology has several known structural limitations:

* **Confidently Repeated Errors (The Semantic Entropy Problem):** The pipeline measures internal consistency, not objective truth. If the model is wrong in a highly stable way—meaning all alternative samples confidently repeat the exact same incorrect answer—the pipeline will assign a high support score (green) and fail to detect the hallucination. 
* **Broad Answer Spaces & Multiple Plausible Answers:** The method struggles when a question admits multiple valid framings or non-canonical answers. In such cases, the alternative samples may legitimately diverge into different topics (e.g., citing "progressive taxation" vs. "social safety nets" for an economic policy question). Low agreement here does not necessarily mean the model is hallucinating.
* **Brittleness to Surface Form Variations:** Near-correct answers can be heavily penalized if alternative samples drift toward aliases, different naming conventions, or near-miss entity references (e.g., "The Joe Strummer Foundation" vs. "Strummerville", or "halfpenny" vs. "new halfpenny"). The support mechanism is brittle to these variations, causing the score to collapse even if the core fact is acceptable.
* **Underspecified Prompts:** Questions that are too context-poor (e.g., "Who presided over the assembly?") force the model to explore vastly different interpretations across its sampled alternatives. This prompt-ambiguity produces unstable local evidence, rendering the heatmap less diagnostically useful.
* **Dataset Sensitivity:** Pipeline performance is highly dependent on dataset characteristics. It performs well on datasets with canonical, factoid answers (like TriviaQA), but accuracy and correlation metrics drop substantially on highly contextual datasets (like SQuAD) where answers are more sensitive to paraphrase, abstraction level, and discourse framing. Performance is further penalized by severe class imbalance as the method transfers less cleanly to datasets with skewed distributions (e.g., in the SQuAD subset, 83% of the answers were classified as contradictory by the Prometheus Score).
