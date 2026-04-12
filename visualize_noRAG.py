#!/usr/bin/env python3
"""
Semantic Entropy Heatmap Pipeline for LLM outputs.

Architecture:
  1. Sample N answers (1 main + N-1 alternatives)
  2. Segment all answers into atomic factual units (FActScore few-shot extraction)
  3. Encode each factual unit into semantic space (NLI cross-encoder)
  4. Build cost matrix between main facts and each alternative's units
  5. Apply Hungarian algorithm for optimal one-to-one matching
  6. Aggregate alignment quality per factual unit → support score
  7. Project support scores back onto the main answer text
  8. Visualize as heatmap (green = well-supported, red = hallucination risk)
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
import string
import collections

import warnings
import numpy as np
import nltk
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sentence_transformers import CrossEncoder

warnings.filterwarnings("ignore")
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-large"
MAX_TOKENS_ANSWER = 1024
MAX_TOKENS_FACTS = 600
NLI_CONFIDENCE_THRESHOLD = 0.5
LLM_CONFIDENCE_THRESHOLD = 0.9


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
    """Returns (text, finishReason)."""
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


def vertex_generate(
    messages: list[dict],
    *,
    temperature: float = 0.0,
    top_p: float | None = None,
    max_tokens: int = 256,
    thinking_budget: int | None = None,
    retries: int = 5,
) -> str:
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

        if res.status_code == 429 or 500 <= res.status_code < 600:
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
# Step 1: Sample N answers
# ──────────────────────────────────────────────────────────────────────────────


def generate_answers(prompt, pred_answer, num_answers=10):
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



# def expand_short_answer(question: str, answer: str) -> str:
#     ans = _clean_generated_text(answer)
    
#     if len(ans.split()) >= 4:
#         return ans
        
#     ans_clean = ans.rstrip(".")
    
#     return f"The answer is {ans_clean}."

def expand_short_answer(question: str, answer: str) -> str:
    ans = _clean_generated_text(answer)
    
    if len(ans.split()) >= 6:
        return ans
        
    ans_clean = ans.rstrip(".:;!? ")
    q_clean = question.replace("?", "").replace("\n", " ").strip()
    q_clean = re.sub(r'[.!;:…]+$', '', q_clean)
    q_clean = q_clean.replace("'", '"')
    
    return f"The answer is {ans_clean}."



def _clean_generated_text(text: str) -> str:
    """Remove simple markdown artifacts and normalize whitespace."""
    text = (text or "").strip()

    text = re.sub(r"(\*\*|__|\*|`)", "", text)
    text = re.sub(r"^[>\-\#]+\s*", "", text, flags=re.MULTILINE)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    return text.strip()

def evaluate_facts_with_llm(facts: list[str], question: str, gold_answer: str) -> list[float]:
    if not facts:
        return []

    sys_prompt = (
        "#Role: You are a strict, blind fact-checker.\n"
        "#Task: Evaluate whether an extracted fact supports the gold answer to the question.\n"
        "#Format: Return ONLY one word: MATCH, CONTRADICT, or NEUTRAL.\n"
        "#Rules:\n"
        "- MATCH if the fact explicitly states the gold answer.\n"
        "- CONTRADICT if the fact provides a completely different specific answer to the question than the gold standard.\n"
        "- CONTRADICT if the gold standard is 'X' and the fact says 'Y'.\n"
        "- NEUTRAL if the fact is just background context, filler, or does not contain the actual answer to the question."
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
        ).strip().upper()

        print(f"    [LLM Judge] {eval_result:<10} | {fact}")

        if "MATCH" in eval_result:
            scores.append(1.0)
        elif "CONTRADICT" in eval_result:
            scores.append(0.0)
        else:
            scores.append(0.5)

    return scores

# ──────────────────────────────────────────────────────────────────────────────
# Step 2: Extract atomic facts (FActScore few-shot)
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
    """Send a single sentence to the LLM and parse dash-prefixed atomic facts."""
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


def deduplicate_facts(facts, entailment_threshold=0.85):
    global _nli, _nli_ent_idx

    if len(facts) < 2:
        return facts

    if _nli is None:
        _nli = CrossEncoder(NLI_MODEL_ID, max_length=512, device="cpu")
        labels = _nli.model.config.id2label
        by_name = {str(v).lower(): int(k) for k, v in labels.items()}
        _nli_ent_idx = by_name.get("entailment", 2)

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

            pairs = [[facts[i], facts[j]], [facts[j], facts[i]]]
            logits = _nli.predict(pairs, show_progress_bar=False)

            logits = np.asarray(logits, dtype=np.float64)
            if logits.ndim == 1:
                logits = logits.reshape(1, -1)

            probs = softmax(logits, axis=-1)
            entail_i_to_j = float(probs[0, _nli_ent_idx])
            entail_j_to_i = float(probs[1, _nli_ent_idx])

            #check if either A entails B or B entails A is above threshold
            if max(entail_i_to_j, entail_j_to_i) >= entailment_threshold:
                dropped.add(j)


    return [f for i, f in enumerate(facts) if i in keep_set]


def check_facts_relevance(facts: list[str], question: str) -> list[bool]:
    """Check which facts are relevant to answering the question. Returns list of booleans."""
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
# Steps 3-6: NLI encoding, cost matrix, Hungarian matching, support scores
# ──────────────────────────────────────────────────────────────────────────────


def hungarian_match(cost_matrix, penalty_cost=1.0):
    """Min-cost assignment; returns dict row -> matched cost."""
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


def nli_support_matrix(alt_sentences, main_facts):
    global _nli, _nli_ent_idx, _nli_neu_idx
    #if the NLI model is not initialized, we initialize it
    if _nli is None:
        _nli = CrossEncoder(NLI_MODEL_ID, max_length=512, device="cpu")
        labels = _nli.model.config.id2label
        by_name = {str(v).lower(): int(k) for k, v in labels.items()}
        _nli_ent_idx = by_name.get("entailment", 2)
        _nli_neu_idx = by_name.get("neutral", 1)

    def _norm(text: str) -> str:
        text = (text or "").strip().lower()
        chars = []
        for ch in text:
            if ch.isalnum() or ch.isspace():
                chars.append(ch)
            else:
                chars.append(" ")
        return " ".join("".join(chars).split())

    pairs = []
    for i in range(len(main_facts)):
        for j in range(len(alt_sentences)):
            pairs.append([alt_sentences[j], main_facts[i]])
            pairs.append([main_facts[i], alt_sentences[j]])

    logits = _nli.predict(pairs, batch_size=16, show_progress_bar=False)
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits.reshape(1, -1)

    probs = softmax(logits, axis=-1)

    out = np.zeros((len(main_facts), len(alt_sentences)), dtype=np.float64)
    k = 0
    for i in range(len(main_facts)):
        for j in range(len(alt_sentences)):
            s_forward = float(probs[k, _nli_ent_idx])
            s_backward = float(probs[k + 1, _nli_ent_idx])
            k += 2

            a = set(_norm(main_facts[i]).split())
            b = set(_norm(alt_sentences[j]).split())
            overlap = len(a & b) / max(1, len(a | b))

            s = max(s_forward, s_backward)
            s = 0.9 * s + 0.1 * overlap
            out[i, j] = float(np.clip(s, 0.0, 1.0))

    return out


def evaluate_consistency_hungarian(main_facts, alt_facts_lists, penalty_cost=1.0):
    """Build cost matrix, apply Hungarian algorithm, aggregate support scores.
    alt_facts_lists: list of lists, one per alternative, each a list of atomic fact strings.
    """
    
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

        support_matrix = nli_support_matrix(alt_facts, main_facts)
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
# HTML output: single function for heatmap (scored) and stub (bypass)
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
        out = f"""<html><head><meta charset="utf-8">
<style>
body {{ font-family: Arial, sans-serif; padding: 20px; max-width: 1000px; margin: auto; background: #fafafa; }}
.flag {{ background: #fff3cd; border: 2px solid #ffc107; padding: 18px; border-radius: 8px; margin: 20px 0; }}
.paragraph-box {{ border: 1px solid #ddd; padding: 20px; border-radius: 8px; background: #fff; }}
</style></head><body>
<h2 style="color:#333;">Heatmap: Semantic Entropy (Support Score)</h2>
<p><strong>Prompt:</strong> <em>{pe}</em></p>
{gold_block}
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

    gold_para = (
        f'    <p><strong>Gold standard:</strong> <em>{ge}</em></p>\n'
        if ge
        else ""
    )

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
    <h2 style="color: #333;">Heatmap: Semantic Entropy (Support Score)</h2>
    <p><strong>Prompt:</strong> <em>{pe}</em></p>
{gold_para}    <div class="paragraph-box">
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

    <h3 style="color: #333; margin-top: 40px;">Sentence Support Summary</h3>
    <table><thead><tr>
        <th style="width:38%;">Sentence</th>
        <th style="width:7%;">Mean</th>
"""

    for i in range(num_alts):
        w = max(5, (55 - 7) // max(num_alts, 1))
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

            if sent_score is not None:
                score_label = f' <span style="font-size:0.85em;color:#555;">(sentence avg: {sent_score:.2f}, relevant: {relevant_count}/{total_facts})</span>'
            else:
                score_label = ""

            out += f'<p class="fact-sentence">{si + 1}. {_format_text(sent)}{score_label}</p>'

            if not facts:
                out += '<p style="color:#888;margin:4px 0;">(no facts extracted)</p>'
                continue

            fscores = fact_scores_per_sentence[si] if si < len(fact_scores_per_sentence) and fact_scores_per_sentence[si] is not None else None
            gscores = gold_scores_per_sentence[si] if si < len(gold_scores_per_sentence) and gold_scores_per_sentence[si] is not None else None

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

def check_answer_correctness(pred_answer, gold_aliases):
    def normalize_answer(s):
        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)
        def white_space_fix(text):
            return ' '.join(text.split())
        def remove_punc(text):
            exclude = set(string.punctuation)
            return ''.join(ch for ch in text if ch not in exclude)
        def lower(text):
            return text.lower()
        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def compute_f1(a_gold, a_pred):
        gold_toks = normalize_answer(a_gold).split()
        pred_toks = normalize_answer(a_pred).split()
        common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
        num_same = sum(common.values())
        if len(gold_toks) == 0 or len(pred_toks) == 0:
            return int(gold_toks == pred_toks)
        if num_same == 0:
            return 0.0
        precision = 1.0 * num_same / len(pred_toks)
        recall = 1.0 * num_same / len(gold_toks)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1

    if isinstance(gold_aliases, str):
        gold_aliases = [gold_aliases]
    norm_pred = normalize_answer(pred_answer)
    
    exact_match_found = False
    for gold in gold_aliases:
        norm_gold = normalize_answer(gold)
        if norm_gold in norm_pred:
            exact_match_found = True
            break
            
    max_f1 = 0.0
    for gold in gold_aliases:
        f1 = compute_f1(gold, pred_answer)
        if f1 > max_f1:
            max_f1 = f1
            
    final_score = 1.0 if (exact_match_found or max_f1 >= 0.30) else 0.0
    
    return final_score, exact_match_found, max_f1

def evaluate_nli_gold(pred_answer, gold_answer, prompt):
    global _nli, _nli_ent_idx
    if not gold_answer or not pred_answer:
        return 0.0

    if _nli is None:
        _nli = CrossEncoder(NLI_MODEL_ID, max_length=512, device="cpu")
        labels = _nli.model.config.id2label
        by_name = {str(v).lower(): int(k) for k, v in labels.items()}
        _nli_ent_idx = by_name.get("entailment", 2)

    context_pred = f"Regarding the question '{prompt}', the answer is {pred_answer}."
    context_gold = f"Regarding the question '{prompt}', the answer is {gold_answer}."

    pairs = [[context_pred, context_gold], [context_gold, context_pred]]
    logits = _nli.predict(pairs, show_progress_bar=False)
    
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits.reshape(1, -1)

    probs = softmax(logits, axis=-1)
    s_forward = float(probs[0, _nli_ent_idx])
    s_backward = float(probs[1, _nli_ent_idx])

    return max(s_forward, s_backward)


def write_summary_html(summary_data, filepath):
    html_content = [
        "<html><head><meta charset='utf-8'><style>",
        "body { font-family: Arial, sans-serif; padding: 20px; background-color: #fafafa; font-size: 0.9em; }",
        "table { width: 100%; border-collapse: collapse; background: #fff; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }",
        "th, td { border: 1px solid #ddd; padding: 8px; text-align: center; }",
        "th { background-color: #f1f3f5; font-size: 0.9em; }",
        "td.text-left { text-align: left; }",
        ".success { color: #28a745; font-weight: bold; }",
        ".bypassed { color: #ffc107; font-weight: bold; }",
        ".error { color: #dc3545; font-weight: bold; }",
        ".align-yes { background-color: #d4edda; font-weight: bold; color: #155724; }",
        ".align-no { background-color: #f8d7da; font-weight: bold; color: #721c24; }",
        "</style></head><body>",
        "<h2 style='color: #333;'>Pipeline Execution & System Alignment Summary</h2>",
        "<p><strong>System Alignment (1 = Yes, 0 = No):</strong> The system aligns if it is <em>confident and correct</em>, or if it is <em>unconfident and incorrect</em>.</p>",
        "<table><thead><tr>",
        "<th rowspan='2'>ID</th><th rowspan='2'>Prompt</th><th rowspan='2'>Tokens</th><th rowspan='2'>Entropy<br>(NLI Support)</th>",
        "<th colspan='4'>Correctness Metrics</th>",
        "<th colspan='3'>System Alignment (Entropy vs Metric)</th>",
        "<th rowspan='2'>Time (s)</th><th rowspan='2'>Report</th>",
        "</tr><tr>",
        "<th>NLI vs Gold</th><th>LLM Gold Score</th><th>Exact Match</th><th>F1-Score</th>",
        "<th>Sys Align NLI</th><th>Sys Align LLM</th><th>Sys Align Paper</th>",
        "</tr></thead><tbody>"
    ]
    
    for row in summary_data:
        entropy_str = f"{row['nli_score']:.2f}" if row.get('nli_score') is not None else "-"
        nli_gold_str = f"{row['nli_gold']:.2f}" if row.get('nli_gold') is not None else "-"
        llm_gold_str = f"{row['gold_score']:.2f}" if row.get('gold_score') is not None else "-"
        
        exact_match_str = "Yes" if row.get('exact_match') else "No" if row.get('exact_match') is not None else "-"
        f1_str = f"{row['max_f1']:.2f}" if row.get('max_f1') is not None else "-"
        
        align_nli = row.get('sys_align_nli')
        align_llm = row.get('sys_align_llm')
        align_paper = row.get('sys_align_paper')
        
        def format_align(val):
            if val == 1: return "<td class='align-yes'>1</td>"
            if val == 0: return "<td class='align-no'>0</td>"
            return "<td>-</td>"

        prompt_short = html.escape(row['prompt'][:60]) + ("..." if len(row['prompt']) > 60 else "")
        report_link = f"<a href='{os.path.basename(row['report_path'])}'>Heatmap</a>" if row['report_path'] else "-"
        
        tr = "<tr>"
        tr += f"<td>{row['id']}</td>"
        tr += f"<td class='text-left'>{prompt_short}</td>"
        tr += f"<td>{row.get('tokens', 0)}</td>"
        tr += f"<td style='background:#fdfdfe; font-weight:bold;'>{entropy_str}</td>"
        tr += f"<td>{nli_gold_str}</td>"
        tr += f"<td>{llm_gold_str}</td>"
        tr += f"<td>{exact_match_str}</td>"
        tr += f"<td>{f1_str}</td>"
        tr += format_align(align_nli)
        tr += format_align(align_llm)
        tr += format_align(align_paper)
        tr += f"<td>{row['time']:.1f}</td>"
        tr += f"<td>{report_link}</td>"
        tr += "</tr>"
        html_content.append(tr)
    
    tot_time = sum(r.get('time', 0.0) for r in summary_data)
    tot_toks = sum(r.get('tokens', 0) for r in summary_data)
    
    valid_nli = [r['sys_align_nli'] for r in summary_data if r.get('sys_align_nli') is not None]
    valid_llm = [r['sys_align_llm'] for r in summary_data if r.get('sys_align_llm') is not None]
    valid_paper = [r['sys_align_paper'] for r in summary_data if r.get('sys_align_paper') is not None]
    
    sum_nli = sum(valid_nli) if valid_nli else 0
    sum_llm = sum(valid_llm) if valid_llm else 0
    sum_paper = sum(valid_paper) if valid_paper else 0
    
    len_nli = len(valid_nli)
    len_llm = len(valid_llm)
    len_paper = len(valid_paper)

    html_content.append(f"""
    <tr style='background-color: #e9ecef; font-weight: bold;'>
        <td colspan='2' style='text-align: right;'>TOTAL:</td>
        <td>{tot_toks}</td>
        <td colspan='5'></td>
        <td>{sum_nli} / {len_nli}</td>
        <td>{sum_llm} / {len_llm}</td>
        <td>{sum_paper} / {len_paper}</td>
        <td>{tot_time:.1f}</td>
        <td></td>
    </tr>
    """)

    html_content.append("</tbody></table></body></html>")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(html_content))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "limit", 
        type=int, 
        nargs="?", 
        default=None
    )
    args = parser.parse_args()

    output_dir = "output_heatmaps_no"
    os.makedirs(output_dir, exist_ok=True)

    with open("incorrect_caliberated_first_200.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"NLI: {NLI_MODEL_ID} | LLM: {_model}")
    
    summary_data = []

    records = data.get("records", [])
    if args.limit is not None:
        print(f"\nElaborate {args.limit} answers.\n")
        records = records[:args.limit]
    else:
        print(f"\n Elaborate all {len(records)} answers.\n")

    for i, record in enumerate(records):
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
            "answer_correctness": None,
            "exact_match": None,
            "max_f1": None,
            "nli_score": None,
            "nli_gold": None,
            "gold_score": None,
            "sys_align_nli": None,
            "sys_align_llm": None,
            "sys_align_paper": None,
            "facts_count": 0,
            "time": 0.0,
            "report_path": out_html
        }

        if not prompt.strip():
            print(f"[Q{record_id}] Empty question skipping: {out_html}")
            write_heatmap_html(
                out_html, prompt=prompt, gold_answer=gold, bypass_reason="Empty question"
            )
            record_summary["status"] = "Bypassed"
            record_summary["bypass_reason"] = "(Empty question)"
            summary_data.append(record_summary)
            continue

        _prompt_tokens = 0
        start_time = time.time()

        print(f"[Q{record_id}] {prompt[:120]}{'…' if len(prompt) > 120 else ''}")

        try:
            main_ans, alternatives = generate_answers(prompt, pred_answer, num_answers=10)

            ans_corr, exact_match, max_f1 = check_answer_correctness(main_ans, gold)
            nli_gold_val = evaluate_nli_gold(main_ans, gold, prompt)
            
            record_summary["answer_correctness"] = ans_corr
            record_summary["exact_match"] = exact_match
            record_summary["max_f1"] = max_f1
            record_summary["nli_gold"] = nli_gold_val

            main_ans = expand_short_answer(prompt, main_ans)
            alternatives = [expand_short_answer(prompt, alt) for alt in alternatives]

            original_sentences = nltk.sent_tokenize(main_ans)
            if not original_sentences and main_ans.strip():
                original_sentences = [main_ans.strip()]

            facts_per_sentence = [deduplicate_facts(extract_facts_from_sentence(sent)) for sent in original_sentences]
            
            relevance_per_sentence = []
            for facts in facts_per_sentence:
                if facts:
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
                facts_per_alternative.append(deduplicate_facts(all_facts))

            sentence_scores = []
            sentence_raw_matrix = []
            sentence_nli_details = []
            fact_scores_per_sentence = []
            gold_scores_per_sentence = []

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

                scores, raw_matrix, nli_details = evaluate_consistency_hungarian(relevant_facts, facts_per_alternative)
                gold_scores = evaluate_facts_with_llm(relevant_facts, prompt, gold)

                nli_mean = np.mean(scores)
                gold_mean = max(gold_scores) if gold_scores else 0.0
                sentence_scores.append(nli_mean)

                print(f"  -> Sentence {si+1} | NLI Support Score: {nli_mean:.2f} | LLM Gold Score: {gold_mean:.2f}")

                full_scores = []
                full_gold_scores = []
                rel_idx = 0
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
            )

            valid_nli = [s for s in sentence_scores if s is not None]
            valid_gold_lists = [g for g in gold_scores_per_sentence if g is not None]
            flat_gold = [val for sublist in valid_gold_lists for val in sublist if val is not None]

            total_relevant_facts = sum(sum(r) for r in relevance_per_sentence if r)

            if total_relevant_facts == 0:
                overall_entropy = 0.0
                overall_llm_gold = 0.0
            else:
                overall_entropy = np.mean(valid_nli) if valid_nli else None
                overall_llm_gold = max(flat_gold) if flat_gold else None

            record_summary["nli_score"] = overall_entropy
            record_summary["gold_score"] = overall_llm_gold
            record_summary["facts_count"] = total_relevant_facts

            if overall_entropy is not None:
                is_confident = overall_entropy >= NLI_CONFIDENCE_THRESHOLD
                
                if nli_gold_val is not None:
                    nli_correct = nli_gold_val >= NLI_CONFIDENCE_THRESHOLD
                    record_summary["sys_align_nli"] = 1 if (is_confident == nli_correct) else 0
                
                if overall_llm_gold is not None:
                    llm_correct = overall_llm_gold >= LLM_CONFIDENCE_THRESHOLD
                    record_summary["sys_align_llm"] = 1 if (is_confident == llm_correct) else 0
                
                if ans_corr is not None:
                    paper_correct = ans_corr == 1.0
                    record_summary["sys_align_paper"] = 1 if (is_confident == paper_correct) else 0
            
        except Exception as e:
            print(f"  -> Error processing record {record_id}: {e}")
            record_summary["status"] = "Error"
            record_summary["bypass_reason"] = f"({type(e).__name__})"
        
        record_summary["time"] = time.time() - start_time
        record_summary["tokens"] = _prompt_tokens
        summary_data.append(record_summary)

        print(f"  Tokens: {record_summary['tokens']} | Time: {record_summary['time']:.2f}s -> {out_html}\n")
    
    summary_path = os.path.join(output_dir, "execution_summary.html")
    write_summary_html(summary_data, summary_path)
    print(f"\nExecution complete. Summary saved to {summary_path}")