# Semantic Entropy Heatmap

Pipeline that estimates **semantic entropy** in LLM answers: sample multiple completions, extract atomic facts, align alternatives with an **NLI cross-encoder** and the **Hungarian algorithm**, then emit an **HTML heatmap** (green = strong cross-response support, red = higher inconsistency / hallucination risk).

## Requirements

- **Python 3.11+** recommended (tested with 3.11)
- Internet access for API calls and for the first-time download of the NLI weights from Hugging Face

## Setup

Optional virtual environment:

```bash
python3 -m venv visual
source visual/bin/activate   # macOS / Linux
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Environment variables

The script calls **Vertex AI Gemini** (`generateContent` on `aiplatform.googleapis.com`). You must set **one** of:

```bash
export GEMINI_API_KEY="your-api-key"
# or
export GOOGLE_API_KEY="your-api-key"
```

The code does **not** read `GOOGLE_PROJECT_ID`; only the key above is required.

On first run, **NLTK** downloads `punkt` and `punkt_tab` automatically. The NLI model **`cross-encoder/nli-deberta-v3-large`** is fetched from Hugging Face the first time it is used (large download; allow disk space and time).

## Usage

```bash
python visualize.py
```

Writes HTML files in the current working directory (e.g. `heatmap_q1.html`, …) for each `(question, gold answer)` pair in `TRIVIA_GOLD` inside `visualize.py`.

### Notable settings in code

| Item | Value in `visualize.py` |
|------|-------------------------|
| LLM | `gemini-2.5-flash` |
| NLI | `cross-encoder/nli-deberta-v3-large` |
| Sampling | `num_answers=10` → **1** main answer + **9** alternatives |
| NLI device | `cpu` in `CrossEncoder(...)` |

## What the pipeline does

1. Samples one main answer and several alternatives (different temperatures).
2. Splits text with **NLTK**, then extracts **atomic facts** via few-shot prompting (FActScore-style) through the LLM.
3. Scores fact **relevance** to the question (LLM returns a JSON boolean array).
4. For each relevant sentence, builds **NLI support** matrices between main facts and each alternative’s facts; runs **`scipy.optimize.linear_sum_assignment`** (Hungarian) for optimal one-to-one matching.
5. For evaluation, compares facts to the **gold** answer with an LLM judge (`MATCH` / `CONTRADICT` / `NEUTRAL`).
6. Writes **HTML** with per-sentence heat coloring, summary tables, expandable NLI matrices, and per-fact scores.

## Output

Each heatmap includes:

- Sentence-level colors from **support scores** across sampled answers
- Saturation tied to the **fraction of relevant facts** per sentence
- **Atomic facts** with per-fact scores and `[not relevant]` tags where applicable
- **Gold alignment** labels (Match / Contradiction / Neutral) when that path runs
- Expandable **NLI fact matrices** (main × alternative) per alternative
- Main answer, alternatives, and extracted facts per alternative

Empty questions produce a **bypass** HTML page explaining why and forcing scores to `0.0`.
