# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3, Day 1: text perplexity of each trimmed page (what the engines actually saw).
Run on YOUR machine from the Capstone folder:
    pip install torch transformers pandas
    python t3_perplexity.py
Output: test3_perplexity.csv  (doc_id, n_tokens, mean_nll, perplexity)
Notes: GPT-2 small (124M) via Hugging Face. Same model, same truncation (first 400 words) for every page.
Perplexity = exp(mean negative log-likelihood per token), computed in 512-token windows with no overlap
(the pages are about 500 tokens, so most fit in one window).
"""
import glob, os, math, re, pandas as pd, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
tok = GPT2TokenizerFast.from_pretrained("gpt2"); model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
rows = []
for f in sorted(glob.glob("docs_trimmed/*.txt")):
    t = " ".join(open(f, encoding="utf-8").read().split()[:400])
    ids = tok(t, return_tensors="pt").input_ids[0]
    nll, n = 0.0, 0
    for s in range(0, len(ids), 512):
        w = ids[s:s+512].unsqueeze(0)
        if w.shape[1] < 2: continue
        with torch.no_grad(): loss = model(w, labels=w).loss.item()
        nll += loss * (w.shape[1] - 1); n += w.shape[1] - 1
    rows.append(dict(doc_id=os.path.basename(f)[:-4], n_tokens=len(ids), mean_nll=nll/n, perplexity=math.exp(nll/n)))
pd.DataFrame(rows).to_csv("test3_perplexity.csv", index=False)
print(pd.DataFrame(rows).describe().round(2))
