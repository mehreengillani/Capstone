# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
# claude_search_characterization.py
import os, json, time
import pandas as pd
import anthropic
from dotenv import load_dotenv
from prompts import PROMPTS

load_dotenv()


CLAUDE_API_KEY = os.environ["CLAUDE_API_KEY"]  # from .env

claude_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)

df = pd.read_csv("sanity_check.csv")
cl_combos = (df[df.engine == "claude"][["prompt", "run"]]
             .drop_duplicates().sort_values(["prompt", "run"]).reset_index(drop=True))

OUT = "claude_search_characterization.csv"
rows = []
if os.path.exists(OUT):
    rows = pd.read_csv(OUT).to_dict("records")
done = {(r["prompt"], r["run"]) for r in rows}

for i, r in cl_combos.iterrows():
    if (r["prompt"], r["run"]) in done:
        continue
    try:
        resp = claude_client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=1024,
            messages=[{"role": "user", "content": r["prompt"]}],
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
        )
        block_types = [b.type for b in resp.content]
        search_invoked = "web_search_tool_result" in block_types
        n_urls_in_results = 0
        for b in resp.content:
            if b.type == "web_search_tool_result":
                n_urls_in_results += len(getattr(b, "content", None) or [])
        rows.append({
            "prompt": r["prompt"], "run": int(r["run"]),
            "search_invoked": search_invoked,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "block_types": "|".join(block_types),
            "n_urls_in_results": n_urls_in_results,
        })
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"[{i+1}/{len(cl_combos)}] {r['prompt'][:50]!r} run {r['run']} "
              f"-> search={search_invoked} in_tok={resp.usage.input_tokens} "
              f"n_urls={n_urls_in_results}")
        time.sleep(1)
    except Exception as e:
        print(f"  ERROR {r['prompt'][:50]!r} run {r['run']}: {e}")