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

# ──────────────────────────────────────────────────────────────────────────────
# Trivia questions with gold-standard reference answers (for evaluation / display)
# ──────────────────────────────────────────────────────────────────────────────

TRIVIA_GOLD: list[tuple[str, str]] = [
    (
        "What are the two main ingredients of a Cuba Libre?",
        "rum coca cola",
    ),
    (
        "In January 1986 US politician Bill Nelson was aboard which space shuttle when he became the second sitting member of the United States Congress to fly in space?",
        "columbia",
    ),
    (
        "Rodney Skinner was an invisible thief in which 2003 superhero movie?",
        "league of extraordinary gentlemen",
    ),
    (
        "Minh Mng, Emperor of Vietnam 1820-1841, was deeply opposed to western involvement in his country and in 1825 outlawed what?",
        "christian missionaries",
    ),
    (
        "The characters 11 in the binary numeral system equate to what number?",
        "three",
    ),
    (
        "Sailor Jack and Bingo are the mascots for what prize awarding snack food, now produced by Frito Lay?",
        "cracker jack",
    ),
    (
        "What type of shop did Jack Taylor the referee of the 1974 Football World Cup Final run?",
        "butcher shop",
    ),
    (
        "During which year did the UK television series 'Emmerdale Farm' change its title to 'Emmerdale'?",
        "1989",
    ),
    (
        "In which industry would you use Neroli oil?",
        "perfumery",
    ),
    (
        "In January 1936, the England rugby union team celebrated it's first ever win over which national team?",
        "all blacks new zealand",
    ),
    (
        "The international car number plate GBZ represents where?",
        "gibraltar",
    ),
    (
        "Which Football League Two side are known as the Railwaymen?",
        "crewe alexandra",
    ),
    (
        "What are given ESRB ratings? The categories are; eC, E, E10+, T, M and AO.",
        "computer video games",
    ),
    (
        "Who wrote the novel A Ruthless Need (1995)",
        "catherine cookson",
    ),
    (
        "How many times has cricket been an Olympic sport?",
        "1",
    ),
    (
        "Valentino Rossi, Jorge Lorenzo, Dani Pedrosa & Andrea Dovizioso compete in what sport?",
        "motorcycling",
    ),
    (
        "Who is the Greek Goddess of the Rainbow?",
        "iris",
    ),
    (
        'Which 19th century Austrian composer is famous for his waltzes such as "The Blue Danube" and "Tales of the Vienna Woods", and the operetta "Die Fledermaus"?',
        "johann strauss",
    ),
    (
        "The Camel Cup, first held in 1970 in the dry bed of a river, is held where?",
        "alice springs australia",
    ),
    (
        "Which member of the 'Archer' family was killed on the night that ITV opened in 1955?",
        "grace",
    ),
    (
        "What is the name of the spicy, curry-flavoured soup the name of which when translated from Tamil means 'pepper water'?",
        "mulligatawny",
    ),
    (
        "What is the name of the famous rock on the bank of the Rhine near St. Goarshausen, Germany that soars 120 meters above the water line and appears in several tales of German folklore?",
        "lorelei",
    ),
    (
        "What communication aid also refers metaphorically to the limits of a concept or set of protocols?",
        "envelope",
    ),
    (
        "Which legendary Scottish town appears for just one day every 100 years?",
        "brigadoon",
    ),
    (
        "What sporting rules were written by John Chambers in 1865 and published in 1867 superseding the Revised London Prize Ring rules of 1853?",
        "queensberry rules for boxing",
    ),
]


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


def generate_answers(prompt, num_answers=10):
    # sys_msg = (
    #     "#Role: You are a knowledgeable trivia expert and fact-checker.\n"
    #     "#Task: Answer the following trivia / knowledge question.\n"
    #     "#Topic: General knowledge, history, science, culture, and trivia.\n"
    #     "#Format: One continuous paragraph of plain text, no more than 150 words.\n"
    #     "#Tone / Style: Direct, confident, and factual.\n"
    #     "#Context: The user is asking a factual trivia question that requires "
    #     "a precise, well-supported answer.\n"
    #     "#Goal: Provide the most accurate and complete answer possible.\n"
    #     "#Requirements / Constraints:\n"
    #     "- Start IMMEDIATELY with the direct answer to the question. Do not repeat or rephrase the question.\n"
    #     "- Do not begin with background context or preamble (e.g., 'X was a Y who...'). State the answer first.\n"
    #     "- After stating the answer, you may add 1-2 sentences of supporting context if relevant.\n"
    #     "- Do not use bullet points, lists, line breaks, or conversational filler.\n"
    #     "- Do not sound desperate or uncertain.\n"
    #     "\n"
    #     "Example:\n"
    #     "Question: 'What did Emperor X outlaw in 1825?'\n"
    #     "Good: 'In 1825, Emperor X outlawed Christianity. This decree...'\n"
    #     "Bad: 'Emperor X, who ruled from 1820-1841, was opposed to Western influence. In 1825, he outlawed...'"
    # )
    
    sys_msg = (
        "You are a helpful QA assistant. Answer concisely and factually."
        " When asked multiple times, use slightly different wording each time while keeping"
        " the meaning and final answer consistent."
    )
    
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt},
    ]

    main_output = ""
    attempts = 3
    #give 3 attempts because sometimes the Vertex returns an empty response
    while not main_output.strip() and attempts > 0:
        main_output = vertex_generate(
            messages,
            temperature=0.9,
            max_tokens=MAX_TOKENS_ANSWER,
            thinking_budget=0,
        )
        main_output = _clean_generated_text(main_output)
        attempts -= 1

    alternatives = []
    for _ in range(num_answers - 1):
        alt_output = vertex_generate(
            messages,
            temperature=0.5,
            top_p=0.9,
            max_tokens=MAX_TOKENS_ANSWER,
            thinking_budget=0,
        )
        alternatives.append(_clean_generated_text(alt_output))

    return _clean_generated_text(main_output), alternatives



def expand_short_answer(question: str, answer: str) -> str:
    ans = _clean_generated_text(answer)
    
    if len(ans.split()) >= 6:
        return ans
        
    q_clean = question.strip().rstrip("?")
    ans_clean = ans.rstrip(".")
    
    return f"Regarding the question '{q_clean}', the answer is {ans_clean}."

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

def evaluate_facts_with_nli(facts: list[str], gold_answer: str) -> list[float]:
    global _nli, _nli_ent_idx

    if not facts:
        return []

    if _nli is None:
        _nli = CrossEncoder(NLI_MODEL_ID, max_length=512, device="cpu")
        labels = _nli.model.config.id2label
        by_name = {str(v).lower(): int(k) for k, v in labels.items()}
        _nli_ent_idx = by_name.get("entailment", 2)

    def _norm(text: str) -> str:
        text = (text or "").strip().lower()
        chars = []
        for ch in text:
            if ch.isalnum() or ch.isspace():
                chars.append(ch)
            else:
                chars.append(" ")
        return " ".join("".join(chars).split())

    def _gold_hypothesis(gold: str) -> str:
        g = (gold or "").strip()
        if not g:
            return ""
        if len(g.split()) <= 4:
            return f"The answer is {g}."
        return g if g.endswith(".") else g + "."

    g_norm = _norm(gold_answer)
    g_hyp = _gold_hypothesis(gold_answer)

    scores = []
    for fact in facts:
        f_norm = _norm(fact)

        if not g_norm or not f_norm:
            scores.append(0.0)
            continue

        if g_norm == f_norm or g_norm in f_norm:
            scores.append(1.0)
            continue

        gold_toks = set(g_norm.split())
        fact_toks = set(f_norm.split())
        overlap = len(gold_toks & fact_toks) / max(1, len(gold_toks | fact_toks))

        if len(gold_toks) <= 2 and overlap > 0.0:
            scores.append(float(np.clip(0.85 + 0.15 * overlap, 0.0, 1.0)))
            continue

        pairs = [[g_hyp, fact], [fact, g_hyp]]
        logits = _nli.predict(pairs, show_progress_bar=False)

        logits = np.asarray(logits, dtype=np.float64)
        if logits.ndim == 1:
            logits = logits.reshape(1, -1)

        probs = softmax(logits, axis=-1)
        s1 = float(probs[0, _nli_ent_idx])
        s2 = float(probs[1, _nli_ent_idx])

        score = 0.85 * max(s1, s2) + 0.15 * overlap
        scores.append(float(np.clip(score, 0.0, 1.0)))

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
    
    sys_prompt = (
        "#Role: You are a relevance assessor for question-answering systems.\n"
        "#Task: Determine if each fact helps answer the given question.\n"
        "#Format: Return ONLY a JSON array of booleans, one per fact. Example: [true, false, true]\n"
        "#Criteria for relevance:\n"
        "- true: The fact directly contributes to answering the question (names, dates, key details).\n"
        "- false: The fact is background, filler, or unrelated to what the question asks.\n"
        "#Requirements:\n"
        "- Output ONLY the JSON array, no explanation.\n"
        "- The array must have exactly the same length as the number of facts provided."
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
        m = re.match(r"^Regarding the question '(.*?)', the answer is (.*)$", ct)
        if m:
            q = html.escape(m.group(1))
            a = html.escape(m.group(2))
            return f"<span style='color:#aaa; font-weight:normal; font-size:0.85em;'>Regarding the question '{q}', the answer is </span><strong>{a}</strong>"
        return html.escape(ct)

    def _strip_text(t: str) -> str:
        ct = _clean_generated_text(t)
        m = re.match(r"^Regarding the question '.*?', the answer is (.*)$", ct)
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

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"NLI: {NLI_MODEL_ID} | LLM: {_model}")

    for i, (prompt, gold) in enumerate(TRIVIA_GOLD):
        out_html = f"heatmap_q{i+1}.html"

        if not prompt.strip():
            print(f"[Q{i+1}] Empty question skipping: {out_html}")
            write_heatmap_html(
                out_html, prompt=prompt, gold_answer=gold, bypass_reason="Empty question"
            )
            continue

        _prompt_tokens = 0
        start_time = time.time()

        print(f"[Q{i+1}] {prompt[:120]}{'…' if len(prompt) > 120 else ''}")

        main_ans, alternatives = generate_answers(prompt, num_answers=10)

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
                fact_scores_per_sentence.append(None)
                gold_scores_per_sentence.append(None)
                continue

            scores, raw_matrix, nli_details = evaluate_consistency_hungarian(relevant_facts, facts_per_alternative)
            gold_scores = evaluate_facts_with_llm(relevant_facts, prompt, gold)

            nli_mean = np.mean(scores)
            gold_mean = np.mean(gold_scores)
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

        print(f"  Tokens: {_prompt_tokens} | Time: {time.time() - start_time:.2f}s -> {out_html}\n")
