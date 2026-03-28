# Semantic Entropy Heatmap

Visualize semantic entropy in LLM responses through interactive heatmaps.

## Setup

Install dependencies:
```bash
pip install -r requirements.txt
```

Set environment variables:
```bash
export GOOGLE_API_KEY="your-api-key"
export GOOGLE_PROJECT_ID="your-project-id"
```

## Usage

```bash
python visualize.py
```

Generates HTML heatmap files (e.g., `heatmap_q1.html`) in the current directory.

## What it does

- Generates 9 alternative answers for each question
- Extracts atomic facts from each answer
- Compares facts using NLI (cross-encoder)
- Colors sentences by support score (green = high support, red = hallucination risk)
- Marks facts as relevant/not relevant to the question

## Output

Each heatmap shows:
- Color-coded sentences (support scores)
- Atomic facts with individual scores
- Relevance tags (`[not relevant]` for background/context)
- Detailed NLI matrices for each comparison
