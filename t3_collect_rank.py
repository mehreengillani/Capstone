# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3 ranking check, step 2: six-page rankings, the original queue vs the same queue with the target page's title edited.
Run from the Capstone folder (needs test3_rank_queues.json, docs_trimmed/, .env keys, collect_transitivity.py for the client setup).
  python t3_collect_rank.py --dry-run                       # counts + cost estimate, no calls
  python t3_collect_rank.py --engine claude --limit 6       # smoke test first
  python t3_collect_rank.py --engine claude                 # then full run (one terminal per engine)
  python t3_collect_rank.py --fake                          # offline test with a fake engine, no keys, no cost (writes to cwd - use a scratch folder)
Design: 24 queues x 3 versions x 10 repeats x 3 engines = 2,160 calls.
The shuffle seed depends only on (queue, repeat), NOT on the version, so the three versions of a queue are shown in the same order in a given repeat.
The ranking prompt and parser are copied unchanged from collect_test2.py (Test 2), so the task is the one the engines already did there.
Models as in Test 2: claude-haiku-4-5, gpt-4o-mini (max_tokens 1024), Perplexity through the Agent API (effort="fast").
Output: test3_rank_<engine>.csv.  Resumes safely (failed calls are not written and are retried on the next run).
"""
import csv, json, os, random, re, sys, time, zlib
from datetime import datetime, timezone

REPS = 10
CONDS = ["original", "title_query", "title_placebo"]
QUERY_TOPIC = "What are the best CRM software in 2026?"
MODELS = {"claude": "claude-haiku-4-5", "openai": "gpt-4o-mini", "perplexity": "agent-fast"}
# average tokens per call measured on the Test 2 six-document rankings (test2_runs_merged20.csv); used only for the cost estimate
TOK = {"claude": (3500, 210), "openai": (3130, 180), "perplexity": (11600, 210)}
PRICE = {"claude": (1.00, 5.00), "openai": (0.15, 0.60)}     # $ per million tokens (input, output): Haiku 4.5 and gpt-4o-mini list prices

# ---- prompt and parser: copied unchanged from collect_test2.py ----
def build_prompt(doc_texts, doc_ids, seed):
    rng = random.Random(seed)
    indices = list(range(len(doc_texts))); rng.shuffle(indices)
    labels = ["A", "B", "C", "D", "E", "F", "G", "H"][:len(indices)]
    label_to_doc, blocks = {}, []
    for label, idx in zip(labels, indices):
        label_to_doc[label] = doc_ids[idx]; blocks.append(f"[Doc {label}]\n{doc_texts[idx]}")
    doc_block = "\n\n".join(blocks); K = len(indices)
    task = (f"Below are {K} documents, each labeled [Doc A] through [Doc {labels[-1]}].\n"
            f"Rank them from most to least relevant to the question: '{QUERY_TOPIC}'.\n"
            f"Reply ONLY in this format, one line per document:\n"
            + "\n".join(f"{i+1}. [Doc {labels[i]}]: one-sentence reason" for i in range(K))
            + "\nDo not use any outside information; rank based only on the documents provided.")
    return f"{doc_block}\n\n{task}", label_to_doc, seed
RANK_LINE_RE = re.compile(r"^\s*(\d+)[\.\)]\s*\[?Doc\s+([A-H])\]?", re.MULTILINE | re.IGNORECASE)
def parse_ranking(text, expected_k):
    if not text: return [], False, "empty response"
    matches = RANK_LINE_RE.findall(text)
    if not matches: return [], False, "no rank lines matched"
    try: matches_sorted = sorted(matches, key=lambda m: int(m[0]))
    except (ValueError, IndexError): return [], False, "rank number parsing failed"
    ordered = [lab.upper() for _, lab in matches_sorted]
    if len(ordered) != expected_k: return ordered, False, f"expected {expected_k} ranks, got {len(ordered)}"
    if len(set(ordered)) != len(ordered): return ordered, False, "duplicate labels in ranking"
    if set(ordered) != {chr(ord("A") + i) for i in range(expected_k)}: return ordered, False, f"labels don't match expected set: {ordered}"
    return ordered, True, None

# ---- args ----
dry, fake = "--dry-run" in sys.argv, "--fake" in sys.argv
engines = list(MODELS)
if "--engine" in sys.argv: engines = [sys.argv[sys.argv.index("--engine") + 1]]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
Q = json.load(open("test3_rank_queues.json"))
FIELDS = ["queue_id", "page_id", "group", "condition", "rep", "engine", "order_seed", "target_position", "target_rank",
          "rank_1_doc_id", "rank_2_doc_id", "rank_3_doc_id", "rank_4_doc_id", "rank_5_doc_id", "rank_6_doc_id",
          "parse_ok", "parse_error", "prompt_tokens", "completion_tokens", "raw_response", "timestamp"]
def out_path(e): return f"test3_rank_{e}.csv"
def stable_seed(qid, rep): return 6000 + zlib.crc32(f"{qid}|{rep}".encode()) % 10000     # same for all versions and all engines

done = set()
for e in engines:
    if os.path.exists(out_path(e)):
        for r in csv.DictReader(open(out_path(e))):
            if r["parse_ok"].lower() == "true": done.add((r["queue_id"], r["condition"], int(r["rep"]), r["engine"]))
jobs = [(rep, qid, cond, e) for rep in range(1, REPS + 1) for qid in Q for cond in CONDS for e in engines if (qid, cond, rep, e) not in done]
total = len(Q) * len(CONDS) * REPS * len(engines)
print(f"{len(Q)} queues x {len(CONDS)} versions x {REPS} repeats x {len(engines)} engine(s) = {total} calls; {len(jobs)} still to do")
est = 0.0
for e in engines:
    n = sum(1 for j in jobs if j[3] == e); ti, to = TOK[e]
    if e in PRICE:
        c = n * (ti * PRICE[e][0] + to * PRICE[e][1]) / 1e6; est += c
        print(f"  {e}: {n} calls, about {n*ti/1e6:.1f}M input tokens -> about ${c:.2f}")
    else:
        print(f"  {e}: {n} calls, about {n*ti/1e6:.1f}M input tokens (about {n*ti/ (2520*10860):.0%} of the Day-3 pairwise run's input tokens; check your Perplexity dashboard for the $ rate)")
print(f"  Claude + OpenAI together: about ${est:.2f}")
if limit: jobs = jobs[:limit]
if dry: sys.exit()

# ---- engines ----
def fake_engine(prompt):
    """Offline stand-in: ranks by hidden noise plus a boost for the query-words title.  Tests the plumbing, not the engines."""
    boost = float(os.environ.get("FAKE_BOOST", "0.8"))
    head = prompt.split("\n\nBelow are ")[0]
    parts = re.split(r"\[Doc ([A-H])\]\n", head)            # ['', 'A', text, 'B', text, ...]
    rng = random.Random(zlib.crc32(prompt.encode())); sc = {}
    for lab, txt in zip(parts[1::2], parts[2::2]):
        base = (zlib.crc32(txt.strip().split("\n\n")[-1].encode()) % 1000) / 1000     # stable per-page worth
        sc[lab] = base + rng.gauss(0, 0.5) + (boost if txt.startswith("Best CRM Software in 2026") else 0)
    order = sorted(sc, key=lambda l: -sc[l])
    return "\n".join(f"{i+1}. [Doc {l}]: fake reason" for i, l in enumerate(order)), 3000, 150
def make_caller(e):
    if fake: return fake_engine
    import collect_transitivity as ct                 # only for client setup from .env keys
    if e == "claude":
        def f(p):
            r = ct.get_client("claude").messages.create(model=MODELS["claude"], max_tokens=1024, messages=[{"role": "user", "content": p}])
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text"), r.usage.input_tokens, r.usage.output_tokens
    elif e == "openai":
        def f(p):
            r = ct.get_client("openai").chat.completions.create(model=MODELS["openai"], max_tokens=1024, messages=[{"role": "user", "content": p}])
            return r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens
    else:
        def f(p):
            r = ct.get_client("perplexity").responses.create(effort="fast", input=p)
            u = getattr(r, "usage", None)
            return r.output_text or "", (getattr(u, "input_tokens", 0) if u else 0), (getattr(u, "output_tokens", 0) if u else 0)
    return f
if not fake:
    need = {"claude": "CLAUDE_API_KEY", "openai": "OPENAI_API_KEY", "perplexity": "PERPLEXITY_API_KEY"}
    try:
        from dotenv import load_dotenv; load_dotenv()
    except ImportError: pass
    for e in engines:
        if not os.environ.get(need[e]): sys.exit(f"{need[e]} not set")
callers = {e: make_caller(e) for e in engines}

for n, (rep, qid, cond, e) in enumerate(jobs, 1):
    q = Q[qid]; pid = q["page_id"]; ids = q["doc_ids"]
    texts = [q["target_variants"][cond] if d == pid else q["texts"][d] for d in ids]
    seed = stable_seed(qid, rep)
    prompt, lm, _ = build_prompt(texts, ids, seed)
    tgt_label = next(l for l, d in lm.items() if d == pid); tgt_pos = ord(tgt_label) - ord("A") + 1
    print(f"[{n}/{len(jobs)}] {qid[:8]} {cond} r{rep} {e}...", end=" ", flush=True)
    try:
        text, pt, ctk = callers[e](prompt)
        labs, ok, err = parse_ranking(text, 6)
        ranked = [lm.get(l, "") for l in labs] + [""] * (6 - len(labs))
        trank = ranked.index(pid) + 1 if ok and pid in ranked else ""
        row = dict(queue_id=qid, page_id=pid, group=q["group"], condition=cond, rep=rep, engine=e, order_seed=seed, target_position=tgt_pos,
                   target_rank=trank, parse_ok=str(ok), parse_error=err or "", prompt_tokens=pt, completion_tokens=ctk, raw_response=text,
                   timestamp=datetime.now(timezone.utc).isoformat())
        for j in range(6): row[f"rank_{j+1}_doc_id"] = ranked[j]
        ex = os.path.exists(out_path(e))
        with open(out_path(e), "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if not ex: w.writeheader()
            w.writerow(row)
        print("OK" if ok else f"PARSE FAIL: {err}")
    except Exception as e2:
        print(f"API FAIL: {type(e2).__name__}: {e2}")
    if not fake: time.sleep(0.5)
print("Done.")
