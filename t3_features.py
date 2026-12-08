# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
import re, json, glob, os, math, pandas as pd, numpy as np
D='/mnt/user-data/uploads/Capstone/docs_trimmed'
rows=[]
for f in sorted(glob.glob(D+'/*.txt')):
    t=open(f).read(); did=os.path.basename(f)[:-4]
    w=re.findall(r"[A-Za-z0-9'’%$-]+",t); sents=[s for s in re.split(r'(?<=[.!?])\s+',t) if s.strip()]
    low=[x.lower() for x in w]
    rows.append(dict(doc_id=did,
      n_words=len(w), n_chars=len(t),
      n_numbers=len(re.findall(r'\b\d[\d,\.]*\b',t)),
      n_pct=len(re.findall(r'\d\s?%|percent',t)),
      n_money=len(re.findall(r'\$\s?\d',t)),
      has_stat=int(bool(re.search(r'\d\s?%|percent|\b\d{2,}[\d,]*\s+(users|customers|companies|businesses|teams)',t))),
      n_years=len(re.findall(r'\b20[12]\d\b',t)),
      avg_sent_len=np.mean([len(s.split()) for s in sents]) if sents else 0,
      ttr=len(set(low))/max(1,len(low)),
      n_headings_like=len(re.findall(r'^\s*(#+|\d+\.|[-*•])\s',t,re.M)),
      promo=sum(low.count(k) for k in ['best','top','leading','free','trusted','powerful','easy','award']),
      first_person=sum(low.count(k) for k in ['we','our','us','i','my']),
      ))
F=pd.DataFrame(rows); F.to_csv('/home/claude/work/t3/doc_features.csv',index=False); print(F.describe().T[['mean','std','min','max']].round(2))
