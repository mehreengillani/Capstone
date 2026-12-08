# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
# collect_transitivity_extra.py
# EXTRA pairwise judgements for the transitivity test: REPS_EXTRA more judgements for EVERY distinct pair, ALL engines.
# Uniform design (no data-dependent selection).  Display order is balanced: half the repeats show the pair as (A=i,B=j), half flipped.
# Output rows use the same columns as test2_transitivity_runs_<task>.csv (composition_id = "EXTRA_r<k>") and go to
#   test2_transitivity_runs_extra_<task>.csv   (or ..._<task>_<engine>.csv with --engine), original files untouched.
#
# Usage:  python collect_transitivity_extra.py <short|long> --dry-run
#         python collect_transitivity_extra.py short                      (all engines)
#         python collect_transitivity_extra.py short --engine openai      (one engine; use 3 terminals in parallel)
# Resumes safely.  Perplexity uses the Agent API (Sonar chat-completions was retired).
import csv, json, os, sys, time, itertools
from datetime import datetime, timezone
from pathlib import Path
import collect_transitivity as ct

REPS_EXTRA = 10
task = sys.argv[1]; dry = "--dry-run" in sys.argv
engines = list(ct.MODELS)
if "--engine" in sys.argv: engines = [sys.argv[sys.argv.index("--engine") + 1]]
OUT = f"test2_transitivity_runs_extra_{task}" + (f"_{engines[0]}" if len(engines) == 1 else "") + ".csv"
FIELDS = ["task", "composition_id", "engine", "doc_a_id", "doc_b_id", "flip", "raw_answer", "answer", "parse_ok", "parse_error",
          "prompt_tokens", "completion_tokens", "raw_response", "timestamp"]

def call_perplexity_agent(prompt):
    r = ct.get_client("perplexity").responses.create(effort="fast", input=prompt)
    u = getattr(r, "usage", None)
    return r.output_text or "", (getattr(u, "input_tokens", 0) if u else 0), (getattr(u, "output_tokens", 0) if u else 0)

comps = json.loads(Path("test2_compositions.json" if task == "long" else "test2_compositions_short.json").read_text())
pairs = sorted({tuple(sorted(p)) for c in comps for p in itertools.combinations(c["doc_ids"], 2)})
done = set()
if os.path.exists(OUT):
    for r in csv.DictReader(open(OUT)):
        if r["parse_ok"].lower() == "true": done.add((r["composition_id"], r["engine"], r["doc_a_id"], r["doc_b_id"]))
jobs = [(k, e, a, b) for a, b in pairs for k in range(1, REPS_EXTRA + 1) for e in engines if (f"EXTRA_r{k}", e, a, b) not in done]
print(f"{task}: {len(pairs)} pairs x {REPS_EXTRA} reps x {len(engines)} engine(s) = {len(pairs)*REPS_EXTRA*len(engines)} calls; {len(jobs)} still to do -> {OUT}")
if dry: sys.exit()
need = {"claude": "CLAUDE_API_KEY", "openai": "OPENAI_API_KEY", "perplexity": "PERPLEXITY_API_KEY"}
for e in engines:
    if not os.environ.get(need[e]): sys.exit(f"{need[e]} not set")
content = {}
def get_content(x):
    if x not in content: content[x] = ct.load_item_content(task, x)
    return content[x]
for n, (k, eng, a, b) in enumerate(jobs, 1):
    flip = (k % 2 == 0)                       # odd reps: i in slot A, even reps: i in slot B  -> balanced
    prompt, _, _ = ct.build_pair_prompt(a, get_content(a), b, get_content(b), task, flip)
    print(f"[{n}/{len(jobs)}] EXTRA_r{k} {eng} {a[:12]} vs {b[:12]}...", end=" ", flush=True)
    try:
        text, pt, ctk = call_perplexity_agent(prompt) if eng == "perplexity" else ct.call_engine(eng, prompt)
        ans, ok, err = ct.parse_answer(text)
        sem = "TIE" if ans == "TIE" else ((b if ans == "A" else a if ans == "B" else None) if flip else (a if ans == "A" else b if ans == "B" else None))
        row = dict(task=task, composition_id=f"EXTRA_r{k}", engine=eng, doc_a_id=a, doc_b_id=b, flip=flip, raw_answer=ans or "",
                   answer=sem or "", parse_ok=str(ok), parse_error=err or "", prompt_tokens=pt, completion_tokens=ctk, raw_response=text,
                   timestamp=datetime.now(timezone.utc).isoformat())
        ex = os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if not ex: w.writeheader()
            w.writerow(row)
        print("OK" if ok else f"FAIL: {err}")
    except Exception as e2:
        print(f"API FAIL: {type(e2).__name__}: {e2}")
    time.sleep(0.5)
print("Done.")
