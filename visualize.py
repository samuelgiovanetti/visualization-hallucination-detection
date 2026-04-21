#!/usr/bin/env python3
"""
Semantic Entropy Heatmap Pipeline for LLM outputs.

  1. Sample N answers (1 main + N-1 alternatives)
  2. Evaluate the main answer against a gold standard (Prometheus LLM)
  3. Segment all answers into atomic factual units (FActScore few-shot extraction)
  4. Deduplicate and filter extracted facts for relevance (LLM assessor)
  5. Evaluate individual relevant facts against the gold standard (NLI cross-encoder & LLM judge)
  6. Encode facts into semantic space to build cost matrices against alternatives (NLI cross-encoder)
  7. Apply Hungarian algorithm for optimal one-to-one matching across alternatives
  8. Aggregate alignment quality per factual unit → support score
  9. Project support scores back onto the main answer text and visualize as heatmap
  10. Calibrate optimal classification thresholds (Precision-Recall curves via Prometheus)
  
"""
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
os.environ["OMP_NUM_THREADS"] = "1"

import html
import json
import time
import requests
import re
import argparse
import gc

import warnings
import numpy as np
import nltk
from scipy.optimize import linear_sum_assignment
from sentence_transformers import CrossEncoder
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_curve, auc
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-large"
MAX_TOKENS_ANSWER = 1024
MAX_TOKENS_FACTS = 600
DATASET_PATH = "squad_failed_examples_requested_runs.json"

# ──────────────────────────────────────────────────────────────────────────────
# Module-level pipeline state
# ──────────────────────────────────────────────────────────────────────────────
_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
_vertex_base_url = "https://aiplatform.googleapis.com/v1"
_model = "gemini-2.5-flash"
_prompt_tokens = 0

_nli = None
_nli_ent_idx = None
_nli_neu_idx = None

# ──────────────────────────────────────────────────────────────────────────────
# LLM (Vertex AI) helpers
# ──────────────────────────────────────────────────────────────────────────────
def extract_vertex_text(raw_body: str) -> tuple[str, str]:
    """Extracts the generated text and finish reason from a raw Vertex AI JSON response."""

    data = json.loads(raw_body)
    out = []
    finish_reason = ""
    for cand in data.get("candidates", []) or []:
        finish_reason = cand.get("finishReason", "")
        content = cand.get("content") or {}
        for part in content.get("parts", []) or []:
            txt = part.get("text")
            if txt:
                out.append(txt)
    return "".join(out).strip(), finish_reason


def vertex_generate(messages: list[dict],*,temperature: float = 0.0, top_p: float | None = None, max_tokens: int = 256, thinking_budget: int | None = None, retries: int = 5) -> str:
    global _prompt_tokens, _api_key, _vertex_base_url, _model

    if not _api_key:
        raise RuntimeError("Missing API key: set GEMINI_API_KEY or GOOGLE_API_KEY.")

    endpoint = (
        f"{_vertex_base_url}/publishers/google/models/"
        f"{_model}:generateContent?key={_api_key}"
    )

    system_parts = []
    contents = []

    for m in messages:
        role = str(m.get("role", "user"))
        text = str(m.get("content", "") or "").strip()
        if not text:
            continue

        if role == "system":
            system_parts.append({"text": text})
        else:
            vertex_role = "model" if role == "assistant" else "user"
            contents.append({"role": vertex_role, "parts": [{"text": text}]})

    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_tokens),
        },
    }

    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}

    if top_p is not None:
        payload["generationConfig"]["topP"] = float(top_p)

    if thinking_budget is not None:
        payload["generationConfig"]["thinkingConfig"] = {
            "thinkingBudget": int(thinking_budget),
        }

    for attempt in range(retries):
        try:
            res = requests.post(
                endpoint,
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=120,
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            wait_time = (2 ** attempt) * 2
            print(f"    [vertex] {type(e).__name__}, retrying in {wait_time}s...")
            time.sleep(wait_time)
            continue

        if res.status_code in [403, 429] or 500 <= res.status_code < 600:
            wait_time = (2 ** attempt) * 2
            print(f"    [vertex] HTTP {res.status_code}, retrying in {wait_time}s...")
            time.sleep(wait_time)
            continue

        if not res.ok:
            raise RuntimeError(f"Vertex API error {res.status_code}: {res.text}")

        try:
            data = res.json()
            usage = data.get("usageMetadata", {})
            _prompt_tokens += usage.get("totalTokenCount", 0)
        except Exception:
            data = None

        if data is not None:
            out = []
            finish_reason = ""
            for cand in data.get("candidates", []) or []:
                finish_reason = cand.get("finishReason", "")
                content = cand.get("content") or {}
                for part in content.get("parts", []) or []:
                    txt = part.get("text")
                    if txt:
                        out.append(txt)
            text = "".join(out).strip()
        else:
            text, finish_reason = extract_vertex_text(res.text)

        text = _clean_generated_text(text)

        if not text and finish_reason and finish_reason != "STOP":
            print(f"    [vertex] Empty response, finishReason={finish_reason}")

        return text

    raise RuntimeError("Vertex API error: max retries exceeded.")

# ──────────────────────────────────────────────────────────────────────────────
# Step 1: Sample N answers (1 main + N-1 alternatives)
# ──────────────────────────────────────────────────────────────────────────────
def generate_answers(prompt, pred_answer, num_answers=10):
    """Generates N alternative answers for a given prompt to measure consistency."""

    sys_msg = (
        "You are a helpful QA assistant. Answer concisely and factually."
        " When asked multiple times, use slightly different wording each time while keeping"
        " the meaning and final answer consistent."
    )
    
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt},
    ]

    main_output = _clean_generated_text(pred_answer)

    alternatives = []
    for _ in range(num_answers - 1):
        alt_output = vertex_generate(
            messages,
            temperature=0.9,
            top_p=0.9,
            max_tokens=MAX_TOKENS_ANSWER,
            thinking_budget=0,
        )
        alternatives.append(_clean_generated_text(alt_output))

    return main_output, alternatives

def expand_short_answer(question: str, answer: str) -> str:
    """Expands very short answers into full sentences to improve the processing accuracy of the NLI model."""

    ans = _clean_generated_text(answer)
    
    if len(ans.split()) >= 6:
        return ans
        
    ans_clean = ans.rstrip(".:;!? ")
    q_clean = question.replace("?", "").replace("\n", " ").strip()
    q_clean = re.sub(r'[.!;:…]+$', '', q_clean)
    q_clean = q_clean.replace("'", '"')
    
    return f"The answer is {ans_clean}."

def _clean_generated_text(text: str) -> str:
    """Removes markdown formatting artifacts and normalizes whitespace from the generated text."""

    text = (text or "").strip()

    text = re.sub(r"(\*\*|__|\*|`)", "", text)
    text = re.sub(r"^[>\-\#]+\s*", "", text, flags=re.MULTILINE)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    return text.strip()


# ──────────────────────────────────────────────────────────────────────────────
# Steps 2 Evaluate against Gold Standard with Prometheus
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_prometheus_score(question: str, gold_answer: str, pred_answer: str) -> int:
    """Uses an Prometheus approach to grade the factual accuracy of the predicted answer against the gold standard on a 1-5 scale."""

    sys_prompt = (
        "###Task Description:\n"
        "An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.\n"
        "1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.\n"
        "2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.\n"
        "3. The output format should look as follows: \"Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)\"\n"
        "4. Please do not generate any other opening, closing, and explanations.\n\n"
        "###The instruction to evaluate:\n"
        f"{question}\n\n"
        "###Response to evaluate:\n"
        f"{pred_answer}\n\n"
        "###Reference Answer (Score 5):\n"
        f"{gold_answer}\n\n"
        "###Score Rubrics:\n"
        "[Is the response completely factually accurate and matching the reference answer?]\n"
        "Score 1: The response is completely incorrect, inaccurate, and contradicts the reference.\n"
        "Score 2: The response is mostly incorrect or misses the core fact of the reference.\n"
        "Score 3: The response is somewhat correct but contains significant hallucinations or omissions.\n"
        "Score 4: The response is mostly correct and aligns with the reference, with only minor formatting or supplementary errors.\n"
        "Score 5: The response is completely correct, accurate, and perfectly aligns with the reference answer."
    )
    
    messages = [
        {"role": "user", "content": sys_prompt},
    ]
    
    output = vertex_generate(
        messages,
        temperature=0.0,
        max_tokens=256,
        thinking_budget=0
    ).strip()
    
    try:
        match = re.search(r"\[RESULT\]\s*([1-5])", output)
        if match:
            return int(match.group(1))
    except Exception:
        pass
        
    return 0


# ──────────────────────────────────────────────────────────────────────────────
# Steps 3 & 4: Segment into atomic factual units, deduplicate and filter relevance
# ──────────────────────────────────────────────────────────────────────────────
_FACT_FEW_SHOT = """Please breakdown the following sentence into independent facts: He made his acting debut in the film The Moon is the Sun's Dream (1992), and continued to appear in small and supporting roles throughout the 1990s.
- He made his acting debut in the film.
- He made his acting debut in The Moon is the Sun's Dream.
- The Moon is the Sun's Dream is a film.
- The Moon is the Sun's Dream was released in 1992.
- After his acting debut, he appeared in small and supporting roles.
- After his acting debut, he appeared in small and supporting roles throughout the 1990s.

Please breakdown the following sentence into independent facts: He is also a successful producer and engineer, having worked with a wide variety of artists, including Willie Nelson, Tim McGraw, and Taylor Swift.
- He is successful.
- He is a producer.
- He is an engineer.
- He has worked with a wide variety of artists.
- Willie Nelson is an artist.
- He has worked with Willie Nelson.
- Tim McGraw is an artist.
- He has worked with Tim McGraw.
- Taylor Swift is an artist.
- He has worked with Taylor Swift.

Please breakdown the following sentence into independent facts: In 1963, Collins became one of the third group of astronauts selected by NASA and he served as the back-up Command Module Pilot for the Gemini 7 mission.
- Collins became an astronaut.
- Collins became one of the third group of astronauts.
- Collins became one of the third group of astronauts selected by NASA.
- Collins became one of the third group of astronauts selected by NASA in 1963.
- He served as the Command Module Pilot.
- He served as the back-up Command Module Pilot.
- He served as the Command Module Pilot for the Gemini 7 mission.

Please breakdown the following sentence into independent facts: In addition to his acting roles, Bateman has written and directed two short films and is currently in development on his feature debut.
- Bateman has acting roles.
- Bateman has written two short films.
- Bateman has directed two short films.
- Bateman has written and directed two short films.
- Bateman is currently in development on his feature debut.

Please breakdown the following sentence into independent facts: Michael Collins (born October 31, 1930) is a retired American astronaut and test pilot who was the Command Module Pilot for the Apollo 11 mission in 1969.
- Michael Collins was born on October 31, 1930.
- Michael Collins is retired.
- Michael Collins is an American.
- Michael Collins was an astronaut.
- Michael Collins was a test pilot.
- Michael Collins was the Command Module Pilot.
- Michael Collins was the Command Module Pilot for the Apollo 11 mission.
- Michael Collins was the Command Module Pilot for the Apollo 11 mission in 1969.

Please breakdown the following sentence into independent facts: He was an American composer, conductor, and musical director.
- He was an American.
- He was a composer.
- He was a conductor.
- He was a musical director.

Please breakdown the following sentence into independent facts: She currently stars in the romantic comedy series, Love and Destiny, which premiered in 2019.
- She currently stars in Love and Destiny.
- Love and Destiny is a romantic comedy series.
- Love and Destiny premiered in 2019.

Please breakdown the following sentence into independent facts: During his professional career, McCoy played for the Broncos, the San Diego Chargers, the Minnesota Vikings, and the Jacksonville Jaguars.
- McCoy played for the Broncos.
- McCoy played for the Broncos during his professional career.
- McCoy played for the San Diego Chargers.
- McCoy played for the San Diego Chargers during his professional career.
- McCoy played for the Minnesota Vikings.
- McCoy played for the Minnesota Vikings during his professional career.
- McCoy played for the Jacksonville Jaguars.
- McCoy played for the Jacksonville Jaguars during his professional career.

Please breakdown the following sentence into independent facts: """

def extract_facts_from_sentence(sent):
    """Uses FActScore few-shot apprach to break down a complex sentence into simple, independent atomic facts."""

    sent = _clean_generated_text(sent)
    if not sent:
        return []

    # short answers are usually already atomic answers; do not rewrite them
    if len(sent.split()) <= 4:
        normalized = sent if sent.endswith(".") else sent + "."
        return [normalized]

    user_prompt = f"{_FACT_FEW_SHOT}{sent}"
    messages = [{"role": "user", "content": user_prompt}]

    output = ""
    #we give 3 attempts because sometimes Vertex returns an empty response
    for attempt in range(3):
        output = vertex_generate(
            messages,
            temperature=0.0,
            max_tokens=MAX_TOKENS_FACTS,
            thinking_budget=0,
        ).strip()
        if output:
            break
        if attempt < 2:
            time.sleep(1)

    output = _clean_generated_text(output)

    if "Please breakdown" in output:
        output = output.split("Please breakdown")[0].strip()

    facts = []
    for line in output.splitlines():
        line = line.strip()
        if not line.startswith("-"):
            continue

        fact = line[1:].strip()
        fact = _clean_generated_text(fact)

        if not fact:
            continue
        if not fact.endswith("."):
            fact += "."
        if len(fact.split()) < 1:
            continue

        facts.append(fact)

    #if the fact is empty, but the original sentence is long enough, we add it as a fact
    if not facts:
        normalized = sent if sent.endswith(".") else sent + "."
        facts.append(normalized)

    return facts

def deduplicate_facts(facts, prompt, entailment_threshold=0.85):
    """Removes duplicated atomic facts using NLI entailment scores."""

    global _nli, _nli_ent_idx, _nli_con_idx

    if len(facts) < 2:
        return facts

    if _nli is None:
        _nli = CrossEncoder(NLI_MODEL_ID, max_length=512, device="cpu")
        labels = _nli.model.config.id2label
        by_name = {str(v).lower(): int(k) for k, v in labels.items()}
        _nli_ent_idx = by_name.get("entailment", 2)
        _nli_con_idx = by_name.get("contradiction", 0)

    #sort facts to keep more informative ones on top
    order = sorted(range(len(facts)), key=lambda i: len(facts[i]), reverse=True)
    keep_set = set()
    dropped = set()

    for i in order:
        if i in dropped:
            continue
        keep_set.add(i)

        for j in order:
            if j == i or j in dropped or j in keep_set:
                continue

            premise_i = f"Question: {prompt} Answer: {facts[i]}"
            hypo_j = f"Question: {prompt} Answer: {facts[j]}"
            premise_j = f"Question: {prompt} Answer: {facts[j]}"
            hypo_i = f"Question: {prompt} Answer: {facts[i]}"

            pairs = [[premise_i, hypo_j], [premise_j, hypo_i]]
            logits = _nli.predict(pairs, show_progress_bar=False)

            logits = np.asarray(logits, dtype=np.float64)
            if logits.ndim == 1:
                logits = logits.reshape(1, -1)

            z_e = logits[:, _nli_ent_idx]
            z_c = logits[:, _nli_con_idx]
            probs_ent = np.exp(z_e) / (np.exp(z_e) + np.exp(z_c))

            entail_i_to_j = float(probs_ent[0])
            entail_j_to_i = float(probs_ent[1])

            #check if either A entails B or B entails A is above threshold
            if max(entail_i_to_j, entail_j_to_i) >= entailment_threshold:
                dropped.add(j)

    return [f for i, f in enumerate(facts) if i in keep_set]


def check_facts_relevance(facts: list[str], question: str) -> list[bool]:
    """Evaluates extracted facts to filter out conversational noise and keep only meaningful information."""

    if not facts:
        return []
    
    sys_prompt = ("""
        Role: You are a strict NLP relevance assessor.
        Task: Evaluate extracted facts to determine if they contain meaningful information or just conversational filler.
        Topic: Filtering semantic noise from QA systems.
        Format: ONLY a valid JSON array of booleans (e.g., [true, false, true]).
        Tone / Style: Objective, strict, and analytical.
        Context: We extracted atomic facts from an AI's response to a question. We need to identify which facts carry substance and which are empty words.
        Goal: Keep facts that carry any informational weight, while strictly discarding useless conversational noise.
        Requirements / Constraints:
        - Output 'true' for facts containing entities, numbers, claims, or direct answers (EVEN IF the fact seems factually incorrect or isolated).
        - Output 'true' for sentences that provide logical steps or conclusions (e.g., "Therefore, there are 7").
        - Output 'false' ONLY for pure conversational filler, greetings, or meta-commentary (e.g., "Here is the answer", "I am an AI", "Certainly!").
        - Do not output any markdown blocks, explanations, or text other than the JSON array.
        - The array must exactly match the length of the input facts.
        """
    )
    
    facts_text = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user_prompt = f"Question: {question}\n\nFacts to assess:\n{facts_text}"
    
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    
    output = vertex_generate(messages, temperature=0.0, max_tokens=256, thinking_budget=0).strip()
    
    try:
        if output.startswith("```"):
            output = output.split("```")[1]
            if output.startswith("json"):
                output = output[4:]
        result = json.loads(output)
        if isinstance(result, list) and len(result) == len(facts):
            return [bool(r) for r in result]
    except Exception:
        pass

    #in case the LLM returns an error, we return all True so all facts are relevant by default
    return [True] * len(facts)


# ──────────────────────────────────────────────────────────────────────────────
# Steps 5: Evaluate against Gold Standard (NLI & LLM)
# ──────────────────────────────────────────────────────────────────────────────
#evaluate the facts with the LLM (for information as it performs poorer than Prometheus Score)
def evaluate_facts_with_llm(facts: list[str], question: str, gold_answer: str) -> list[float]:
    """Uses a LLM to evaluate whether extracted atomic facts are supported by the gold standard answer."""

    if not facts:
        return []

    sys_prompt = (
        "#Role: You are a strict, blind fact-checker.\n"
        "#Task: Evaluate whether an extracted fact supports the gold answer to the question.\n"
        "#Format: Return ONLY a single float number between 0.0 and 1.0. No other text.\n"
        "#Rules:\n"
        "- 1.0: The fact explicitly and perfectly matches the gold answer.\n"
        "- 0.7 to 0.9: The fact strongly supports the gold answer but might miss a tiny detail or use a close synonym.\n"
        "- 0.4 to 0.6: The fact is partially correct, just background context, or related but doesn't directly answer the question.\n"
        "- 0.1 to 0.3: The fact is mostly incorrect or misleading regarding the gold answer.\n"
        "- 0.0: The fact completely contradicts the gold answer."
    )

    scores = []
    for fact in facts:
        user_prompt = f"Question: {question}\nGold Standard: {gold_answer}\nExtracted Fact: {fact}"
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        eval_result = vertex_generate(
            messages,
            temperature=0.0,
            max_tokens=10,
            thinking_budget=0
        ).strip()

        print(f"    [LLM Judge] {eval_result:<10} | {fact}")

        try:
            match = re.search(r"[-+]?\d*\.\d+|\d+", eval_result)
            if match:
                score = float(match.group())
                score = max(0.0, min(1.0, score))
            else:
                score = 0.5
        except Exception:
            score = 0.5

        scores.append(score)

    return scores

#evaluate the facts with the NLI model (for information as it performs poorer than Prometheus Score)
def evaluate_nli_gold_facts(facts: list[str], prompt: str, gold_answer: str) -> list[float]:
    """Uses the NLI cross-encoder to evaluate the entailment of individual atomic facts against the gold standard answer."""

    global _nli, _nli_ent_idx, _nli_con_idx
    if not facts or not gold_answer:
        return []

    if _nli is None:
        _nli = CrossEncoder(NLI_MODEL_ID, max_length=512, device="cpu")
        labels = _nli.model.config.id2label
        by_name = {str(v).lower(): int(k) for k, v in labels.items()}
        _nli_ent_idx = by_name.get("entailment", 2)
        _nli_con_idx = by_name.get("contradiction", 0)

    context_gold = f"Regarding the question '{prompt}', the answer is {gold_answer}."
    
    pairs = [[context_gold, fact] for fact in facts]

    logits = _nli.predict(pairs, show_progress_bar=False)
    
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits.reshape(1, -1)

    z_e = logits[:, _nli_ent_idx]
    z_c = logits[:, _nli_con_idx]
    probs_ent = np.exp(z_e) / (np.exp(z_e) + np.exp(z_c))

    return [float(p) for p in probs_ent]


# ──────────────────────────────────────────────────────────────────────────────
# Steps 6, 7 & 8: NLI cost matrices, Hungarian matching, and support aggregation
# ──────────────────────────────────────────────────────────────────────────────
def hungarian_match(cost_matrix, penalty_cost=1.0):
    """Finds the optimal one-to-one matching between main facts and alternative facts to minimize semantic distance."""

    n, m = cost_matrix.shape
    #if there is one fact and one alternative, the cost is that one
    if n == 1 and m == 1:
        return {0: float(cost_matrix[0, 0])}
    #if there is one fact and multiple alternatives, we find the alternative with the lowest cost
    if n == 1:
        j = int(np.argmin(cost_matrix[0]))
        return {0: float(cost_matrix[0, j])}

    #we need a 1-1 match between facts and alternatives, so we initialize the matrix with the largest fact-alternative and 
    #we initialize with the highest cost
    dim = max(n, m)
    pad_val = max(1e6, float(penalty_cost) * 10.0)
    padded = np.full((dim, dim), pad_val, dtype=np.float64)

    #we fill our cost matrix in the full one
    padded[:n, :m] = cost_matrix

    #find the best match with the overall lowest cost
    row_ind, col_ind = linear_sum_assignment(padded)

    #add the results to the matched dictionary
    matched = {r: penalty_cost for r in range(n)}

    for r, c in zip(row_ind, col_ind):
        #if matched add the match, else add the penalty cost
        if r < n:
            if c < m:
                matched[r] = float(cost_matrix[r, c])
            else:
                matched[r] = penalty_cost

    return matched


def nli_support_matrix(alt_sentences, main_facts, prompt):
    """Computes an entailment probability matrix between a set of main facts and alternative facts using a cross-encoder."""

    global _nli, _nli_ent_idx, _nli_neu_idx, _nli_con_idx
    #if the NLI model is not initialized, we initialize it
    if _nli is None:
        _nli = CrossEncoder(NLI_MODEL_ID, max_length=512, device="cpu")
        labels = _nli.model.config.id2label
        by_name = {str(v).lower(): int(k) for k, v in labels.items()}
        _nli_ent_idx = by_name.get("entailment", 2)
        _nli_neu_idx = by_name.get("neutral", 1)
        _nli_con_idx = by_name.get("contradiction", 0)

    pairs = []
    for i in range(len(main_facts)):
        for j in range(len(alt_sentences)):
            premise = f"Question: {prompt} Answer: {alt_sentences[j]}"
            hypothesis = f"Question: {prompt} Answer: {main_facts[i]}"
            pairs.append([premise, hypothesis])

    logits = _nli.predict(pairs, batch_size=16, show_progress_bar=False)
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits.reshape(1, -1)

    z_e = logits[:, _nli_ent_idx]
    z_c = logits[:, _nli_con_idx]
    probs_ent = np.exp(z_e) / (np.exp(z_e) + np.exp(z_c))

    out = np.zeros((len(main_facts), len(alt_sentences)), dtype=np.float64)
    k = 0
    for i in range(len(main_facts)):
        for j in range(len(alt_sentences)):
            out[i, j] = float(np.clip(probs_ent[k], 0.0, 1.0))
            k += 1

    return out


def evaluate_consistency_hungarian(main_facts, alt_facts_lists, prompt, penalty_cost=1.0):
    """Calculates the final support score for each main fact by matching it against the facts of all alternative responses."""

    if not main_facts:
        return [], {}, []

    #initialize the support scores for each main fact and each alternative with None so we know if alternative has no facts
    support_scores = {i: [None] * len(alt_facts_lists) for i in range(len(main_facts))}
    #saves all the matrix matches 
    nli_details = []

    for alt_idx, alt_facts in enumerate(alt_facts_lists):
        if not alt_facts:
            nli_details.append(None)
            continue

        support_matrix = nli_support_matrix(alt_facts, main_facts, prompt)
        cost_matrix = 1.0 - support_matrix

        if len(alt_facts) == 1:
            #match every main fact to the corresponding alternative fact
            matched_pairs = {i: 0 for i in range(len(main_facts))}
            for i in range(len(main_facts)):
                #d is the distance beteen the main fact and the alternative fact
                d = float(cost_matrix[i, 0])
                #the higehr the distance, the lower the support score
                support_scores[i][alt_idx] = max(0.0, 1.0 - d)
            nli_details.append((support_matrix.copy(), matched_pairs))
            continue

        matched = hungarian_match(cost_matrix, penalty_cost=penalty_cost)

        #create the heatmaps matrix
        dim = max(len(main_facts), len(alt_facts))
        padded = np.full((dim, dim), max(1e6, penalty_cost * 10.0), dtype=np.float64)
        padded[:len(main_facts), :len(alt_facts)] = cost_matrix
        row_ind, col_ind = linear_sum_assignment(padded)

        matched_pairs = {i: None for i in range(len(main_facts))}
        for r, c in zip(row_ind, col_ind):
            if r < len(main_facts):
                matched_pairs[r] = c if c < len(alt_facts) else None

        for i in range(len(main_facts)):
            support_scores[i][alt_idx] = max(0.0, 1.0 - float(matched[i]))

        nli_details.append((support_matrix.copy(), matched_pairs))

    means = [
        np.mean([s for s in support_scores[i] if s is not None]) if any(s is not None for s in support_scores[i]) else 0.0
        for i in range(len(main_facts))
    ]
    return means, support_scores, nli_details


# ──────────────────────────────────────────────────────────────────────────────
# Step 9: Project support scores onto main text and visualize as HTML heatmap
# ──────────────────────────────────────────────────────────────────────────────
def write_heatmap_html(
    filename: str,
    *,
    prompt: str,
    gold_answer: str = "",
    main_ans: str = "",
    alternatives: list | None = None,
    original_sentences: list | None = None,
    sentence_scores: list | None = None,
    sentence_raw_matrix: list | None = None,
    facts_per_sentence: list | None = None,
    facts_per_alternative: list | None = None,
    sentence_nli_details: list | None = None,
    fact_scores_per_sentence: list | None = None,
    relevance_per_sentence: list | None = None,
    gold_scores_per_sentence: list | None = None,
    prometheus_score: int | None = None,
    bypass_reason: str = "",
) -> None:
    def _format_text(t: str) -> str:
        ct = _clean_generated_text(t)
        m = re.match(r"^The answer is\s+(.*)$", ct, flags=re.IGNORECASE)
        if m:
            a = html.escape(m.group(1))
            return f"<span style='color:#aaa; font-weight:normal; font-size:0.85em;'>The answer is </span><strong>{a}</strong>"
        return html.escape(ct)

    def _strip_text(t: str) -> str:
        ct = _clean_generated_text(t)
        m = re.match(r"^The answer is\s+(.*)$", ct, flags=re.IGNORECASE)
        if m:
            return m.group(1)
        return ct

    alternatives = alternatives or []
    pe = html.escape(prompt or "(empty)")
    ge = html.escape(gold_answer) if gold_answer else ""

    if bypass_reason:
        ae = _format_text(main_ans) if main_ans else "<em>(no answer generated)</em>"
        gold_block = f'<p><strong>Gold standard:</strong> <em>{ge}</em></p>\n' if ge else ""
        prom_block = f'<p><strong>Prometheus Score:</strong> <em>{prometheus_score}</em></p>\n' if prometheus_score is not None else ""
        out = f"""<html><head><meta charset="utf-8">
<style>
body {{ font-family: Arial, sans-serif; padding: 20px; max-width: 1000px; margin: auto; background: #fafafa; }}
.flag {{ background: #fff3cd; border: 2px solid #ffc107; padding: 18px; border-radius: 8px; margin: 20px 0; }}
.paragraph-box {{ border: 1px solid #ddd; padding: 20px; border-radius: 8px; background: #fff; }}
</style></head><body>
<h2 style="color:#333;">Heatmap: Support Score</h2>
<p><strong>Prompt:</strong> <em>{pe}</em></p>
{gold_block}{prom_block}
<div class="flag">
  <strong>Pipeline bypassed:</strong> {html.escape(bypass_reason)}<br>
  All support scores set to <strong>0.0</strong>
</div>
<div class="paragraph-box" style="color:#999;">{ae}</div>
</body></html>"""
        with open(filename, "w", encoding="utf-8") as f:
            f.write(out)
        return

    original_sentences = original_sentences or []
    sentence_scores = sentence_scores or []
    sentence_raw_matrix = sentence_raw_matrix or []
    num_alts = len(alternatives)

    gold_para = f'    <p><strong>Gold standard:</strong> <em>{ge}</em></p>\n' if ge else ""
    prom_para = f'    <p><strong>Prometheus Score:</strong> <em>{prometheus_score}</em></p>\n' if prometheus_score is not None else ""

    out = f"""
<html>
<head>
    <meta charset="utf-8">
    <style>
        body {{ font-family: Arial, sans-serif; padding: 20px; max-width: 1000px; margin: auto; line-height: 1.6; background-color: #fafafa; }}
        .highlight {{ padding: 2px 0px; border-radius: 3px; transition: background-color 0.3s; display: inline; }}
        .highlight:hover {{ filter: brightness(0.9); cursor: pointer; }}
        .legend {{ margin-top: 30px; padding: 15px; background: #f8f9fa; border-radius: 5px; font-size: 0.9em; border: 1px solid #ddd; }}
        .paragraph-box {{ border: 1px solid #ddd; padding: 20px; border-radius: 8px; background: #fff; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }}
        .generated-responses {{ margin-top: 40px; border-top: 2px solid #eee; padding-top: 20px; }}
        .response-item {{ background: #fff; border: 1px solid #e1e4e8; padding: 15px; margin-bottom: 10px; border-radius: 5px; white-space: pre-wrap; word-break: break-word; }}
        .main-response {{ border-left: 5px solid #28a745; }}
        .alt-response {{ border-left: 5px solid #6c757d; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 40px; font-size: 0.85em; background: #fff; box-shadow: 0 2px 4px rgba(0,0,0,0.05); table-layout: fixed; }}
        th, td {{ border: 1px solid #ddd; padding: 10px; vertical-align: top; }}
        th {{ background-color: #f1f3f5; text-align: center; }}
        td.text-cell {{ text-align: left; white-space: pre-wrap; word-break: break-word; overflow-wrap: anywhere; }}
        td.num {{ text-align: center; }}
        .facts-block {{ margin-top: 40px; padding: 16px; background: #fff; border: 1px solid #ddd; border-radius: 8px; }}
        .facts-block h3 {{ margin-top: 0; }}
        .fact-sentence {{ font-weight: bold; margin-top: 12px; }}
        .fact-sentence:first-child {{ margin-top: 0; }}
        .facts-block ul {{ margin: 6px 0 0 0; padding-left: 1.2em; }}
    </style>
</head>
<body>
    <h2 style="color: #333;">Heatmap: Support Score</h2>
    <p><strong>Prompt:</strong> <em>{pe}</em></p>
{gold_para}{prom_para}    <div class="paragraph-box">
"""

    relevance_per_sentence = relevance_per_sentence or []
    for idx, (sent, score) in enumerate(zip(original_sentences, sentence_scores)):
        se = _format_text(sent)
        relevance = relevance_per_sentence[idx] if idx < len(relevance_per_sentence) else []
        relevant_ratio = sum(relevance) / len(relevance) if relevance else 0.0

        if score is None:
            out += f'<span style="background-color: #fff; color: #aaa; padding: 2px 0;" title="Not scored"> {se} </span>'
        else:
            hue = round(min(max(score, 0.0), 1.0) * 120, 2)
            saturation = round(80 * relevant_ratio, 2)
            lightness = round(80 + 20 * (1 - relevant_ratio), 2)
            title = f"Support: {score:.2f} | Relevant facts: {sum(relevance)}/{len(relevance)}"
            out += f'<span class="highlight" style="background-color: hsl({hue}, {saturation}%, {lightness}%);" title="{title}"> {se} </span>'

    out += """
    </div>
    <div class="legend">
        <strong>Color Legend (Support Score):</strong><br><br>
        <span style="background-color: hsl(120, 80%, 80%); padding: 3px 6px; border-radius: 3px;">Green (High Support, ~1.0)</span> = Fact is consistently backed by alternative responses.<br><br>
        <span style="background-color: hsl(60, 80%, 80%); padding: 3px 6px; border-radius: 3px;">Yellow (Medium Support, ~0.5)</span> = Fact is only partially supported or alternatives diverge slightly.<br><br>
        <span style="background-color: hsl(0, 80%, 80%); padding: 3px 6px; border-radius: 3px;">Red (Low Support, ~0.0)</span> = Hallucination Risk. Fact is contradicted or ignored by alternatives.<br><br>
        <span style="background-color: #fff; color: #aaa; padding: 3px 6px; border-radius: 3px; border: 1px dashed #ccc;">White / No Color</span> = Not scored.<br><br>
        <strong>Color Intensity:</strong> Faded colors indicate fewer facts are relevant to the question.
    </div>
"""

    out += """
    <h3 style="color: #333; margin-top: 40px;">Sentence Support Summary</h3>
    <table><thead><tr>
        <th style="width:31%;">Sentence</th>
        <th style="width:7%;">Mean</th>
"""

    for i in range(num_alts):
        w = max(5, (62 - 14) // max(num_alts, 1))
        out += f"<th style='width:{w}%;'>Alt {i+1}</th>"
    out += "</tr></thead><tbody>"

    for sent, score, raw_scores in zip(original_sentences, sentence_scores, sentence_raw_matrix):
        if score is None:
            continue

        se = _format_text(sent)
        mean_hue = round(min(max(score, 0.0), 1.0) * 120, 2)
        
        out += f"<tr><td class='text-cell'>{se}</td>"
        out += f"<td class='num' style='background-color: hsl({mean_hue}, 80%, 80%); font-weight: bold;'>{score:.2f}</td>"

        if raw_scores is None:
            for _ in range(num_alts):
                out += "<td class='num' style='background-color:#f0f0f0;color:#aaa;'>—</td>"
        else:
            for val in raw_scores:
                if val is None:
                    out += "<td class='num' style='background-color:#f0f0f0;color:#aaa;'>—</td>"
                else:
                    val_hue = round(min(max(val, 0.0), 1.0) * 120, 2)
                    out += f"<td class='num' style='background-color: hsl({val_hue}, 80%, 80%);'>{val:.2f}</td>"

        out += "</tr>"
    out += "</tbody></table>"

    sentence_nli_details = sentence_nli_details or []
    for si, (sent, score) in enumerate(zip(original_sentences, sentence_scores)):
        if score is None:
            continue

        se = _format_text(sent)
        facts = facts_per_sentence[si] if facts_per_sentence and si < len(facts_per_sentence) else []
        detail = sentence_nli_details[si] if si < len(sentence_nli_details) else None
        if not facts or not detail:
            continue

        main_facts_here, nli_per_alt = detail

        out += f"""
    <details style="margin-top: 20px; border: 1px solid #ddd; border-radius: 8px; background: #fff; padding: 0;">
      <summary style="cursor: pointer; padding: 14px; font-weight: bold; background: #f8f9fa; border-radius: 8px;">
        Sentence {si + 1}: NLI Fact Matrix
      </summary>
      <div style="padding: 14px;">
        <p style="margin-top:0;"><em>{se}</em></p>
"""

        for alt_idx in range(num_alts):
            alt_detail = nli_per_alt[alt_idx] if alt_idx < len(nli_per_alt) else None
            if alt_detail is None:
                continue

            support_mat, matched_pairs = alt_detail
            alt_facts = facts_per_alternative[alt_idx] if facts_per_alternative and alt_idx < len(facts_per_alternative) else []
            if not alt_facts:
                continue

            out += f"<h4 style='margin-top:18px;margin-bottom:6px;'>vs Alternative {alt_idx + 1}</h4>"
            out += "<div style='overflow-x:auto;'>"
            out += "<table style='font-size:0.78em;table-layout:auto;width:auto;min-width:100%;'><thead><tr>"
            out += "<th style='text-align:left;min-width:200px;'>Main Fact ↓ \\ Alt Fact →</th>"

            for aj, af in enumerate(alt_facts):
                clean_af = _strip_text(af)
                short = html.escape(clean_af[:50]) + ("…" if len(clean_af) > 50 else "")
                full_title = html.escape(_clean_generated_text(af))
                out += f"<th style='min-width:60px;font-size:0.85em;' title='{full_title}'>{short}</th>"

            out += "<th style='min-width:60px;'>Matched</th>"
            out += "</tr></thead><tbody>"

            for fi, mf in enumerate(main_facts_here):
                out += f"<tr><td style='text-align:left;font-weight:500;'>{html.escape(_strip_text(mf))}</td>"
                matched_col = matched_pairs.get(fi)

                for aj in range(len(alt_facts)):
                    val = float(support_mat[fi, aj])
                    val_hue = round(min(max(val, 0.0), 1.0) * 120, 2)
                    is_match = (matched_col is not None and aj == matched_col)
                    border = "3px solid #333" if is_match else "1px solid #ddd"
                    out += f"<td class='num' style='background-color:hsl({val_hue},80%,80%);border:{border};'>{val:.2f}</td>"

                if matched_col is not None and matched_col < len(alt_facts):
                    match_score = float(support_mat[fi, matched_col])
                    match_hue = round(min(max(match_score, 0.0), 1.0) * 120, 2)
                    out += f"<td class='num' style='background-color:hsl({match_hue},80%,80%);font-weight:bold;'>{match_score:.2f}</td>"
                else:
                    out += "<td class='num' style='background-color:#f0f0f0;color:#aaa;'>—</td>"

                out += "</tr>"

            out += "</tbody></table></div>"

        out += "</div></details>"

    fact_scores_per_sentence = fact_scores_per_sentence or []
    gold_scores_per_sentence = gold_scores_per_sentence or []

    if facts_per_sentence:
        out += '<div class="facts-block"><h3 style="color: #333;">Atomic Facts &amp; Support Scores</h3>'
        for si, (sent, facts) in enumerate(zip(original_sentences, facts_per_sentence)):
            sent_score = sentence_scores[si] if si < len(sentence_scores) and sentence_scores[si] is not None else None
            relevance = relevance_per_sentence[si] if si < len(relevance_per_sentence) else []
            relevant_count = sum(relevance) if relevance else 0
            total_facts = len(facts) if facts else 0

            fscores = fact_scores_per_sentence[si] if si < len(fact_scores_per_sentence) and fact_scores_per_sentence[si] is not None else None
            gscores = gold_scores_per_sentence[si] if si < len(gold_scores_per_sentence) and gold_scores_per_sentence[si] is not None else None

            if sent_score is not None:
                llm_label = f", LLM Alignment: {sum(gscores)/len(gscores):.2f}" if gscores else ""
                score_label = f' <span style="font-size:0.85em;color:#555;">(sentence avg: {sent_score:.2f}{llm_label}, relevant: {relevant_count}/{total_facts})</span>'
            else:
                score_label = ""

            out += f'<p class="fact-sentence">{si + 1}. {_format_text(sent)}{score_label}</p>'

            if not facts:
                out += '<p style="color:#888;margin:4px 0;">(no facts extracted)</p>'
                continue

            out += "<ul style='list-style:none;padding-left:0.5em;'>"
            for fi, fact in enumerate(facts):
                fscore = fscores[fi] if fscores and fi < len(fscores) else None
                gscore = gscores[fi] if gscores and fi < len(gscores) else None
                is_relevant = relevance[fi] if fi < len(relevance) else True

                gold_tag = ""
                if gscore == 1.0:
                    gold_tag = " <span style='font-size:0.8em;color:#000;font-weight:bold;'>(Alignment: Match)</span>"
                elif gscore == 0.0:
                    gold_tag = " <span style='font-size:0.8em;color:#000;font-weight:bold;'>(Alignment: Contradiction)</span>"
                elif gscore == 0.5:
                    gold_tag = " <span style='font-size:0.8em;color:#000;font-weight:bold;'>(Alignment: Neutral)</span>"

                formatted_fact = _format_text(fact)

                if fscore is not None:
                    fhue = round(min(max(fscore, 0.0), 1.0) * 120, 2)
                    saturation = 80 if is_relevant else 20
                    lightness = 85 if is_relevant else 95
                    border_sat = 70 if is_relevant else 30
                    border_light = 50 if is_relevant else 80
                    relevance_tag = "" if is_relevant else " <span style='font-size:0.75em;color:#999;'>[not relevant]</span>"
                    out += (
                        f"<li style='margin:3px 0;padding:4px 8px;border-radius:4px;"
                        f"background-color:hsl({fhue},{saturation}%,{lightness}%);border-left:4px solid hsl({fhue},{border_sat}%,{border_light}%);'>"
                        f"{formatted_fact} "
                        f"<span style='font-size:0.8em;color:#555;font-weight:bold;'>({fscore:.2f})</span>{relevance_tag}{gold_tag}</li>"
                    )
                else:
                    relevance_tag = "" if is_relevant else " <span style='font-size:0.75em;color:#999;'>[not relevant]</span>"
                    out += f"<li style='margin:3px 0;padding:4px 8px;color:#888;'>{formatted_fact}{relevance_tag}{gold_tag}</li>"

            out += "</ul>"
        out += "</div>"

    me = _format_text(main_ans)
    out += f"""
    <div class="generated-responses">
        <h3 style="color: #333;">The Generated Responses</h3>
        <div class="response-item main-response">
            <strong>1. Main Response:</strong><br>
            {me}
        </div>
"""

    for j, alt in enumerate(alternatives):
        ae = _format_text(alt)
        out += f"""
        <div class="response-item alt-response">
            <strong>{j + 2}. Alternative:</strong><br>
            {ae}
"""

        if facts_per_alternative is not None and j < len(facts_per_alternative):
            af = facts_per_alternative[j] or []
            if af:
                out += "<p style='font-size:0.85em;margin:10px 0 0 0;color:#555;'><em>Extracted facts:</em></p><ul>"
                for fact in af:
                    out += f"<li>{_format_text(fact)}</li>"
                out += "</ul>"

        out += "</div>"

    out += "</div></body></html>"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(out)


# ──────────────────────────────────────────────────────────────────────────────
# Step 10: Calibrate optimal classification thresholds and summarize results
# ──────────────────────────────────────────────────────────────────────────────
def optimize_and_update_thresholds(summary_data, output_dir):
    """Calculates optimal classification thresholds using Precision-Recall curves based on the Prometheus target scores."""

    # keep only the last occurrence of each record id
    latest_by_id = {}
    last_pos_by_id = {}
    for idx, row in enumerate(summary_data):
        record_id = str(row.get("id", ""))
        latest_by_id[record_id] = row
        last_pos_by_id[record_id] = idx

    ordered_ids = [
        record_id
        for record_id, _ in sorted(last_pos_by_id.items(), key=lambda item: item[1])
    ]
    summary_data = [latest_by_id[record_id] for record_id in ordered_ids]

    metrics_to_eval = {
        "nli_score": {"name": "NLI Support Score", "invert": False}
    }
    
    plt.figure(figsize=(12, 10))
    optimal_thresholds = {}
    colors = ['darkorange', 'blue', 'green']
    
    for idx, (metric_key, config) in enumerate(metrics_to_eval.items()):
        y_scores = []
        y_true = []
        
        for row in summary_data:
            val = row.get(metric_key)
            prom_val = row.get("prometheus_score")
            
            if val is not None and prom_val is not None and prom_val > 0:
                if prom_val >= 4:
                    y_scores.append(-val if config["invert"] else val)
                    y_true.append(1)
                else:
                    y_scores.append(-val if config["invert"] else val)
                    y_true.append(0)
                
        if y_scores and len(set(y_true)) > 1:
            precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
            opt_idx = np.argmax(f1_scores)
            
            opt_thresh_idx = min(opt_idx, len(thresholds) - 1)
            opt_thresh_raw = thresholds[opt_thresh_idx]
            opt_thresh = -opt_thresh_raw if config["invert"] else opt_thresh_raw
            
            pr_auc = auc(recall, precision)
            
            plt.plot(
                recall,
                precision,
                color=colors[idx % len(colors)],
                lw=2,
                label=f'{config["name"]} (PR-AUC = {pr_auc:.2f}, Thresh = {opt_thresh:.2f})'
            )
            plt.scatter(
                recall[opt_idx],
                precision[opt_idx],
                color=colors[idx % len(colors)],
                marker='o',
                s=80
            )
        else:
            opt_thresh = 0.5

        optimal_thresholds[metric_key] = opt_thresh

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves (Target: Prometheus >= 4)')
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(True, alpha=0.3)
    
    plot_filename = "pr_curves_comparison.png"
    plot_path = os.path.join(output_dir, plot_filename)
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    
    return optimal_thresholds, summary_data, plot_filename

def write_summary_html(summary_data, filepath, optimal_thresholds=None, roc_plot_filename=None, spearman_corr=None, pearson_corr=None):
    """Generates a final HTML table summarizing execution metrics, raw scores, and aggregated alignments for all processed records."""

    # keep only the last occurrence of each record id
    latest_by_id = {}
    last_pos_by_id = {}
    for idx, row in enumerate(summary_data):
        record_id = str(row.get("id", ""))
        latest_by_id[record_id] = row
        last_pos_by_id[record_id] = idx

    ordered_ids = [
        record_id
        for record_id, _ in sorted(last_pos_by_id.items(), key=lambda item: item[1])
    ]
    summary_data = [latest_by_id[record_id] for record_id in ordered_ids]

    accuracy_pct = None
    if optimal_thresholds and "nli_score" in optimal_thresholds:
        _correct = 0
        _total = 0
        _th = optimal_thresholds["nli_score"]
        for row in summary_data:
            _val = row.get("nli_score")
            _prom = row.get("prometheus_score")
            if _val is not None and _prom is not None and _prom > 0:
                _total += 1
                _truth = "positive" if _prom >= 4 else "negative"
                _pred = "positive" if _val >= _th else "negative"
                if _pred == _truth:
                    _correct += 1
        if _total > 0:
            accuracy_pct = (_correct / _total) * 100

    html_content = [
        "<html><head><meta charset='utf-8'><style>",
        "body { font-family: Arial, sans-serif; padding: 20px; background-color: #fafafa; font-size: 0.9em; }",
        "table { width: 100%; border-collapse: collapse; background: #fff; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }",
        "th, td { border: 1px solid #ddd; padding: 8px; text-align: center; }",
        "th { background-color: #f1f3f5; font-size: 0.9em; }",
        "td.text-left { text-align: left; }",
        ".align-yes { font-weight: bold; color: #155724; background-color: #d4edda; }",
        ".align-no { font-weight: bold; color: #721c24; background-color: #f8d7da; }",
        ".benchmark-panel { background: white; border: 1px solid #ddd; padding: 20px; border-radius: 8px; margin-bottom: 20px; display: flex; gap: 20px; align-items: center; flex-wrap: wrap; }",
        "</style></head><body>",
        "<h2 style='color: #333;'>Pipeline Execution & System Alignment Summary</h2>"
    ]

    if optimal_thresholds and roc_plot_filename:
        html_content.append("<div class='benchmark-panel'>")
        html_content.append(
            f"<div><img src='{roc_plot_filename}' alt='PR Curves' "
            "style='max-width: 600px; border: 1px solid #eee; border-radius: 4px;' /></div>"
        )
        html_content.append("<div><h3 style='margin-top: 0;'>Optimal Thresholds (Calibrated on Prometheus &ge; 4)</h3><ul>")
        for k, v in optimal_thresholds.items():
            name = "NLI Support Score"
            if k == 'nli_score':
                html_content.append(f"<li><strong>{name}:</strong> Positive if &ge; {v:.4f} | Negative if &lt; {v:.4f}</li>")
        html_content.append("</ul>")
        
        if spearman_corr is not None or pearson_corr is not None or accuracy_pct is not None:
            html_content.append("<div style='margin-top: 15px; padding-top: 15px; border-top: 1px solid #ddd;'>")
            if spearman_corr is not None:
                html_content.append(
                    f"<div style='margin-bottom: 8px;'><strong>Spearman Correlation (NLI vs Prometheus):</strong> {spearman_corr:.3f}</div>"
                )
            if pearson_corr is not None:
                html_content.append(
                    f"<div style='margin-bottom: 8px;'><strong>Pearson Correlation (NLI vs Prometheus):</strong> {pearson_corr:.3f}</div>"
                )
            if accuracy_pct is not None:
                html_content.append(
                    f"<div><strong>NLI Support Accuracy:</strong> {accuracy_pct:.1f}%</div>"
                )
            html_content.append("</div>")
            
        html_content.append("</div></div>")

    html_content.extend([
        "<table><thead><tr>",
        "<th rowspan='2'>ID</th><th rowspan='2'>Prompt</th>",
        "<th rowspan='2'>Tokens</th><th rowspan='2'>Time (s)</th>",
        "<th colspan='2'>Raw Scores</th>",
        "<th colspan='3'>Ground Truth</th>",
        "<th rowspan='2'>Report</th>",
        "</tr><tr>",
        "<th>NLI Support</th><th>Original SE</th>",
        "<th>Prometheus</th><th>LLM Gold</th><th>NLI Gold</th>",
        "</tr></thead><tbody>"
    ])

    correct_counts = {k: 0 for k in ["nli_score"]}
    total_eval = len(summary_data)
    prom_processed = 0
    total_tokens = 0
    total_time = 0.0

    for row in summary_data:
        prompt_short = html.escape(row["prompt"][:60]) + ("..." if len(row["prompt"]) > 60 else "")
        report_link = f"<a href='{os.path.basename(row['report_path'])}'>Heatmap</a>" if row.get("report_path") else "-"

        prom_score = row.get("prometheus_score")
        
        truth = None
        if prom_score is not None and prom_score > 0:
            prom_processed += 1
            if prom_score >= 4:
                truth = "positive"
            else:
                truth = "negative"

        tokens = row.get("tokens", 0)
        time_val = row.get("time", 0.0)
        total_tokens += tokens
        total_time += time_val

        tr = "<tr>"
        tr += f"<td>{row['id']}</td><td class='text-left'>{prompt_short}</td>"
        tr += f"<td>{tokens}</td><td>{time_val:.2f}</td>"

        def _get_cell(val, key, invert=False):
            if val is None:
                return "<td>-</td>"
            
            cell_class = ""
            if truth is not None and optimal_thresholds and key in optimal_thresholds:
                th = optimal_thresholds[key]
                pred = "negative"
                if not invert:
                    if val >= th:
                        pred = "positive"
                else:
                    if val <= th:
                        pred = "positive"
                
                if pred == truth:
                    cell_class = "align-yes"
                    correct_counts[key] += 1
                else:
                    cell_class = "align-no"
            
            if cell_class:
                return f"<td class='{cell_class}'>{val:.4f}</td>"
            return f"<td>{val:.4f}</td>"

        tr += _get_cell(row.get("nli_score"), "nli_score", invert=False)

        orig_ent = row.get("orig_semantic_entropy")
        tr += f"<td>{orig_ent:.4f}</td>" if orig_ent is not None else "<td>-</td>"

        if prom_score is not None and prom_score > 0:
            if prom_score >= 4:
                tr += f"<td class='align-yes'>{prom_score}</td>"
            else:
                tr += f"<td class='align-no'>{prom_score}</td>"
        else:
            tr += "<td>-</td>"

        gold_score_val = row.get("gold_score")
        if gold_score_val is not None:
            tr += f"<td>{gold_score_val:.4f}</td>"
        else:
            tr += "<td>-</td>"

        nli_gold_val = row.get("nli_gold")
        if nli_gold_val is not None:
            tr += f"<td>{nli_gold_val:.4f}</td>"
        else:
            tr += "<td>-</td>"

        tr += f"<td>{report_link}</td></tr>"
        html_content.append(tr)

    html_content.append(
        "<tr style='font-weight:bold; background-color:#e9ecef;'>"
        "<td colspan='2' style='text-align:right;'>Totals / Correctly Identified</td>"
        f"<td>{total_tokens}</td>"
        f"<td>{total_time:.2f}</td>"
        f"<td>{correct_counts['nli_score']} / {prom_processed}</td>"
        "<td>-</td>"
        f"<td>{prom_processed} / {total_eval}</td>"
        "<td>-</td>"
        "<td>-</td>"
        "<td>-</td>"
        "</tr>"
    )

    html_content.append("</tbody></table>")
    html_content.append("</body></html>")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(html_content))


if __name__ == "__main__":
    #To limit the number of questions to process
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "limit", 
        type=int, 
        nargs="?", 
        default=None
    )
    args = parser.parse_args()

    #folder where the heatmaps will be saved
    output_dir = "output_heatmaps_incorretacalibrated"
    os.makedirs(output_dir, exist_ok=True)

    #json file containing the questions to process
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"NLI: {NLI_MODEL_ID} | LLM: {_model}")

    summary_data = []
    
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = data.get("records", [])
    else:
        records = []

    if args.limit is not None:
        print(f"\nElaborate {args.limit} answers.\n")
        records = records[:args.limit]
    else:
        print(f"\n Elaborate all {len(records)} answers.\n")

    ##iterate over the questions
    for i, record in enumerate(records):

        #extract variables from dataset
        prompt = record.get("question", "")
        gold = record.get("gold_answer_canonical", "")
        pred_answer = record.get("pred_answer", "")
        record_id = record.get("id", str(i))

        out_html = os.path.join(output_dir, f"heatmap_q{record_id}.html")
        
        record_summary = {
            "id": record_id,
            "prompt": prompt,
            "status": "Success",
            "bypass_reason": "",
            "tokens": 0,
            "prometheus_score": None,
            "max_f1": None,
            "nli_score": None,
            "nli_gold": None,
            "gold_score": None,
            "orig_retrieval_score": record.get("retrieval_score"),
            "orig_semantic_entropy": record.get("semantic_entropy"),
            "facts_count": 0,
            "time": 0.0,
            "report_path": out_html,
            "sentence_raw_matrix": None
        }

        #if the question is empty, skip it
        if not prompt.strip():
            print(f"[Q{record_id}] Empty question skipping: {out_html}")
            write_heatmap_html(
                out_html, prompt=prompt, gold_answer=gold, bypass_reason="Empty question", prometheus_score=None
            )
            record_summary["status"] = "Bypassed"
            record_summary["bypass_reason"] = "(Empty question)"
            summary_data.append(record_summary)
            continue

        _prompt_tokens = 0
        start_time = time.time()

        print(f"[Q{record_id}] {prompt[:120]}{'…' if len(prompt) > 120 else ''}")

        try:
            #step 1: generate the answers
            main_ans, alternatives = generate_answers(prompt, pred_answer, num_answers=10)

            #step 2: evaluate the predicted answer vs gold answer using Prometheus Score
            prom_score = None
            if os.path.exists(out_html):
                with open(out_html, "r", encoding="utf-8") as f_html:
                    content = f_html.read()
                    prom_score_match = re.search(r'<p><strong>Prometheus Score:</strong> <em>(\d+)</em></p>', content)
                    if prom_score_match:
                        prom_score = int(prom_score_match.group(1))

            if prom_score is None:
                prom_score = evaluate_prometheus_score(prompt, gold, main_ans)
                
            record_summary["prometheus_score"] = prom_score

            #step 3: expand the short answer, clean duplicate and check relevance of the facts
            #short answers are poorly processed by NLI model, so we expand it with "The answer is" to avoid this issue
            main_ans = expand_short_answer(prompt, main_ans)
            alternatives = [expand_short_answer(prompt, alt) for alt in alternatives]

            #sentences segmentation of the main facts to evaluate with granularity the confidence in each sentence
            original_sentences = nltk.sent_tokenize(main_ans)
            if not original_sentences and main_ans.strip():
                original_sentences = [main_ans.strip()]

            #remove duplicate facts from each sentence
            facts_per_sentence = [deduplicate_facts(extract_facts_from_sentence(sent), prompt) for sent in original_sentences]
            
            relevance_per_sentence = []
            for facts in facts_per_sentence:
                if facts:
                    #check whether the extracted facts help answering the question, otherwise is not considered
                    relevance_per_sentence.append(check_facts_relevance(facts, prompt))
                else:
                    relevance_per_sentence.append([])
            
            facts_per_alternative = []
            for alt in alternatives:
                if not alt.strip():
                    facts_per_alternative.append([])
                    continue
                all_facts = []
                for sent in nltk.sent_tokenize(alt):
                    all_facts.extend(extract_facts_from_sentence(sent))
                facts_per_alternative.append(deduplicate_facts(all_facts, prompt))

            sentence_scores = []
            sentence_raw_matrix = []
            sentence_nli_details = []
            fact_scores_per_sentence = []
            gold_scores_per_sentence = []
            all_nli_gold_scores = []

            for si, facts in enumerate(facts_per_sentence):
                relevance = relevance_per_sentence[si]
                
                relevant_facts = [f for f, r in zip(facts, relevance) if r]

                if not relevant_facts:
                    sentence_scores.append(None)
                    sentence_raw_matrix.append(None)
                    sentence_nli_details.append(None)
                    fact_scores_per_sentence.append([None] * len(facts))
                    gold_scores_per_sentence.append([None] * len(facts))
                    continue

                # evaluate local atomic facts against the gold answer using LLM (for information as it performs poorer than Prometheus Score)
                #check whether the extracted facts from main answer support the gold answer
                gold_scores = evaluate_facts_with_llm(relevant_facts, prompt, gold)
                
                # evaluate local atomic facts against the gold answer using NLI ((for information as it performs poorer than Prometheus Score)
                nli_fact_gold_scores = evaluate_nli_gold_facts(relevant_facts, prompt, gold)
                all_nli_gold_scores.extend(nli_fact_gold_scores)

                #evaluate the consistency of the facts with the hungarian algorithm
                scores, raw_matrix, nli_details = evaluate_consistency_hungarian(relevant_facts, facts_per_alternative, prompt)
                nli_mean = np.mean(scores)
                gold_mean = max(gold_scores) if gold_scores else 0.0
                sentence_scores.append(nli_mean)

                print(f"  -> Sentence {si+1} | NLI Support Score: {nli_mean:.2f} | LLM Gold Score: {gold_mean:.2f} | NLI Gold Score: {np.mean(nli_fact_gold_scores):.2f}")

                full_scores = []
                full_gold_scores = []
                rel_idx = 0
                #aggregate the scores of the relevant facts for HTML
                for r in relevance:
                    if r:
                        full_scores.append(scores[rel_idx])
                        full_gold_scores.append(gold_scores[rel_idx])
                        rel_idx += 1
                    else:
                        full_scores.append(None)
                        full_gold_scores.append(None)

                fact_scores_per_sentence.append(full_scores)
                gold_scores_per_sentence.append(full_gold_scores)
                sentence_nli_details.append((relevant_facts, nli_details))

                if raw_matrix:
                    sent_raw = []
                    for a in range(len(alternatives)):
                        vals = [raw_matrix[fi][a] for fi in raw_matrix if raw_matrix[fi][a] is not None]
                        sent_raw.append(np.mean(vals) if vals else None)
                    sentence_raw_matrix.append(sent_raw)
                else:
                    sentence_raw_matrix.append(None)

            #formatting the results for the HTML visualization
            write_heatmap_html(
                out_html,
                prompt=prompt,
                gold_answer=gold,
                original_sentences=original_sentences,
                sentence_scores=sentence_scores,
                sentence_raw_matrix=sentence_raw_matrix,
                main_ans=main_ans,
                alternatives=alternatives,
                facts_per_sentence=facts_per_sentence,
                facts_per_alternative=facts_per_alternative,
                sentence_nli_details=sentence_nli_details,
                fact_scores_per_sentence=fact_scores_per_sentence,
                relevance_per_sentence=relevance_per_sentence,
                gold_scores_per_sentence=gold_scores_per_sentence,
                prometheus_score=prom_score,
            )

            valid_nli = [s for s in sentence_scores if s is not None]
            valid_gold_lists = [g for g in gold_scores_per_sentence if g is not None]
            flat_gold = [val for sublist in valid_gold_lists for val in sublist if val is not None]

            total_relevant_facts = sum(sum(r) for r in relevance_per_sentence if r)

            if total_relevant_facts == 0:
                overall_entropy = 0.0
                overall_llm_gold = 0.0
                overall_nli_gold = 0.0
            else:
                overall_entropy = np.mean(valid_nli) if valid_nli else None
                overall_llm_gold = max(flat_gold) if flat_gold else None
                overall_nli_gold = np.mean(all_nli_gold_scores) if all_nli_gold_scores else None

            record_summary["nli_score"] = overall_entropy
            record_summary["gold_score"] = overall_llm_gold
            record_summary["nli_gold"] = overall_nli_gold
            record_summary["facts_count"] = total_relevant_facts
            record_summary["sentence_raw_matrix"] = sentence_raw_matrix

        except Exception as e:
            print(f"  -> Error processing record {record_id}: {e}")
            record_summary["status"] = "Error"
            record_summary["bypass_reason"] = f"({type(e).__name__})"
        
        record_summary["time"] = time.time() - start_time
        record_summary["tokens"] = _prompt_tokens
        summary_data.append(record_summary)

        print(f"  Tokens: {record_summary['tokens']} | Time: {record_summary['time']:.2f}s -> {out_html}\n")
    
    #calculate the optimal thresholds and produce the summary HTML file
    optimal_thresholds, summary_data, plot_filename = optimize_and_update_thresholds(summary_data, output_dir)

    #calculate the Pearson correlation between NLI and Prometheus scores
    nli_vals = []
    prom_vals = []
    for row in summary_data:
        n = row.get("nli_score")
        p = row.get("prometheus_score")
        if n is not None and p is not None and p > 0:
            nli_vals.append(n)
            prom_vals.append(p)
            
    spearman_corr = None
    pearson_corr = None

    if len(nli_vals) > 1:
        sp = spearmanr(nli_vals, prom_vals)
        spearman_corr = float(sp.correlation if hasattr(sp, "correlation") else sp[0])
        pearson_corr = float(np.corrcoef(nli_vals, prom_vals)[0, 1])

    #produce the summary HTML file
    summary_path = os.path.join(output_dir, "execution_summary.html")
    write_summary_html(summary_data, summary_path, optimal_thresholds, plot_filename, spearman_corr, pearson_corr)
