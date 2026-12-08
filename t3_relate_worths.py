# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
import json, pandas as pd, numpy as np, scipy.stats as st, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
U='/mnt/user-data/uploads/Capstone/'
F=pd.read_csv('doc_features.csv'); R=pd.read_csv(U+'test2_runs_merged20.csv'); R=R[R.parse_ok==True]
CJ=json.load(open(U+'test2_compositions_long_all.json'))
tier={}; 
for c in CJ:
    for d,t in zip(c['doc_ids'],c['doc_tiers']): tier[d]=t
rk=[f'rank_{i}_doc_id' for i in range(1,7)]
rows=[]
for _,r in R.iterrows():
    ids=[r[k] for k in rk if isinstance(r[k],str)]; n=len(ids)
    for p,d in enumerate(ids): rows.append((r.engine,r.composition_id,d,(n-1-p)/(n-1)))
L=pd.DataFrame(rows,columns=['engine','comp','doc_id','score'])  # 1=ranked first
L=L.merge(F,on='doc_id'); L['tier']=L.doc_id.map(tier)
print('docs',L.doc_id.nunique(),'rows',len(L))
feats=['has_stat','n_numbers','n_pct','promo','ttr','avg_sent_len','first_person','n_words']
D=L.groupby(['engine','doc_id']).agg(score=('score','mean'),n=('score','size'),**{f:(f,'first') for f in feats},tier=('tier','first')).reset_index()
print('\nSpearman across docs (mean rank score vs feature); n docs per engine:',D.groupby('engine').size().to_dict())
out=[]
for e,g in D.groupby('engine'):
    for f in feats:
        rho,p=st.spearmanr(g[f],g.score); out.append((e,f,round(rho,2),round(p,3)))
O=pd.DataFrame(out,columns=['engine','feature','rho','p']); print(O.pivot(index='feature',columns='engine',values='rho'))
print(O.pivot(index='feature',columns='engine',values='p'))
print('\nMean score by tier'); print(D.pivot_table(index='tier',columns='engine',values='score',aggfunc='mean').round(3)); print(D.groupby('tier').size())
print('\nAgreement between engines on doc scores (Spearman)'); P=D.pivot(index='doc_id',columns='engine',values='score'); print(P.corr(method='spearman').round(2))
# ranking-level regression, FE for composition, cluster by doc
print('\nRanking-level OLS (score ~ has_stat + z(promo) + z(ttr) + z(avg_sent_len)), comp FE, doc-clustered SE')
for f in ['promo','ttr','avg_sent_len','first_person','n_numbers']: L['z_'+f]=(L[f]-L[f].mean())/L[f].std()
for e,g in L.groupby('engine'):
    m=smf.ols('score ~ has_stat + z_promo + z_ttr + z_avg_sent_len + z_n_numbers + C(comp)',g).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(g.doc_id)[0]})
    t=pd.DataFrame({'b':m.params,'se':m.bse,'p':m.pvalues}).loc[['has_stat','z_promo','z_ttr','z_avg_sent_len','z_n_numbers']].round(3); print(e); print(t)
D.to_csv('doc_scores.csv',index=False)
