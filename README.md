# Semantic Entropy & Alignment Heatmap

Pipeline that estimates **semantic uncertainty** in LLM answers: sample multiple completions, extract atomic facts, align alternatives with an **NLI cross-encoder** and the **Hungarian algorithm**, then emit an **HTML heatmap** (green = strong cross-response support, red = higher inconsistency / hallucination risk). 

The pipeline also acts as an evaluation tool by benchmarking the extracted facts against a **Gold Standard**, calculating optimal classification thresholds via Precision-Recall curves, and computing Pearson correlation metrics against LLM-as-a-judge scores.

## Pipeline Architecture

<img width="2708" height="1568" alt="Pipeline Architecture Diagram" src="https://github.com/user-attachments/assets/a46d54c0-41b7-40c1-9705-6ba2213d53ff" />

*The diagram illustrates the end-to-end workflow: from sampling LLM completions and extracting atomic facts, to computing NLI entailment matrices, visualizing the support heatmap, and calibrating thresholds using Prometheus validation.*

## Requirements

- **Python 3.11+** recommended (tested with 3.11)
- Internet access for API calls and for the first-time download of the NLI weights from Hugging Face

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Edit the following variables (lines 43–46) if needed:
```bash
NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-large"
MAX_TOKENS_ANSWER = 1024
MAX_TOKENS_FACTS = 600
DATASET_PATH = "squad_failed_examples_requested_runs.json"
```

### Environment variables

The script calls **Vertex AI Gemini** (`generateContent` on `aiplatform.googleapis.com`). You must set **one** of:

```bash
export GEMINI_API_KEY="your-api-key"
```

The code does **not** read `GOOGLE_PROJECT_ID`; only the key above is required.

On first run, **NLTK** downloads `punkt` and `punkt_tab` automatically. The NLI model **`cross-encoder/nli-deberta-v3-large`** is fetched from Hugging Face the first time it is used (large download; allow disk space and time).

## Usage

```bash
python visualize.py
```

Writes HTML files in the output directory (e.g. `heatmap_q1.html`, …) for each `(question, gold answer)` pair in the target JSON dataset. The script automatically handles both dictionary-based and list-based JSON structures.

It is also possible to limit the number of dataset questions processed by passing a number as a parameter (representing the number of questions to process). For example:

```bash
python visualize.py 5
```
This processes only the first 5 questions in the dataset.


### Notable settings in code

| Item | Value in `visualize.py` |
| :--- | :--- |
| LLM | `gemini-2.5-flash` |
| NLI | `cross-encoder/nli-deberta-v3-large` |
| Sampling | `num_answers=10` → **1** main answer + **9** alternatives |
| NLI device | `cpu` in `CrossEncoder(...)` |

## What the pipeline does

1. **Generation:** Samples one main answer and several alternatives (different temperatures).
2. **Global Eval:** Evaluates the main answer against a gold standard using an LLM-as-a-judge (Prometheus scale).
3. **Segmentation:** Expands short answers, splits text with **NLTK**, and extracts **atomic facts** via few-shot prompting (FActScore-style) through the LLM.
4. **Filtering:** Scores fact relevance to the question (LLM returns a JSON boolean array) to filter out conversational noise. Deduplicates facts via NLI.
5. **Local Eval:** Evaluates each individual relevant fact against the gold standard using both an LLM Judge (`MATCH`/`CONTRADICT`/`NEUTRAL`) and the local NLI model.
6. **Support Matrix:** Builds NLI support matrices between main facts and each alternative’s facts.
7. **Matching:** Runs `scipy.optimize.linear_sum_assignment` (Hungarian algorithm) for optimal one-to-one matching between main and alternative facts.
8. **Aggregation:** Computes the final support score for each sentence.
9. **Visualization:** Writes HTML with per-sentence heat coloring, expandable NLI matrices, and per-fact scores.
10. **Calibration:** Computes optimal classification thresholds using Precision-Recall curves based on the Prometheus target, and calculates Pearson correlation between NLI Support and LLM grading. Outputs a final Execution Summary.

## Output

### Individual Heatmaps

Each heatmap includes:
- Sentence-level colors from support scores across sampled answers.
- Saturation tied to the fraction of relevant facts per sentence.
- Atomic facts with per-fact scores and `[not relevant]` tags where applicable.
- Gold alignment labels (Match / Contradiction / Neutral).
- Expandable NLI fact matrices (main × alternative) per alternative.

Empty questions produce a bypass HTML page explaining why and forcing scores to `0.0`.

### Execution Summary (`execution_summary.html`)

The final summary contains:
- Total token usage and processing time.
- A dynamically generated PR curve plot showing optimal threshold calibration.
- **Pearson Correlation** coefficient between the local NLI Support Score and the Prometheus LLM score.
- **NLI Support Accuracy** percentage based on the calibrated threshold.
- A comprehensive table of all queries with pass/fail alignment highlights.
