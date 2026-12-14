"""Question-level analyses to run on the pipeline output (preguntas_ranking_fusion.csv).
Usage: python question_level_analysis.py preguntas_ranking_fusion.csv [outdir]
Produces: summary.json + Fig_hist_scores.pdf + Fig_kpi_vs_top1.pdf + Fig_weight_sensitivity.pdf
Reports: mean score_claude / score_bert / score_final; bootstrap 95% CIs (by conversation);
within-conversation Spearman between evaluators; top-1 agreement; sensitivity of the rank-1
question to the fusion weight w_C; share of questions with strong evaluator divergence."""
import sys, json, os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype']=42
f=sys.argv[1]; out=sys.argv[2] if len(sys.argv)>2 else 'outputs/question_level'; os.makedirs(out,exist_ok=True)
d=pd.read_csv(f,dtype={'codigo':str}); R={}
R['n_questions']=len(d); R['n_conversations']=d.codigo.nunique()
for c in ['score_claude','score_bert','score_final']: R['mean_'+c]=float(d[c].mean())
top=d[d.es_recomendada.astype(str).str.lower().isin(['true','1'])]
R['mean_top1']=float(top.score_final.mean()); R['n_top1']=len(top)
rng=np.random.default_rng(0); codes=d.codigo.unique(); g={k:v for k,v in d.groupby('codigo')}
def boot(fn,B=2000):
    v=[fn(rng.choice(codes,len(codes))) for _ in range(B)]; return [float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
R['ci_S_F']=boot(lambda cs: np.mean(np.concatenate([g[c].score_final.values for c in cs])))
R['ci_S_R']=boot(lambda cs: np.mean([g[c].score_final.max() for c in cs]))
rho=[]; agree=[]; diverge=0
for c,x in g.items():
    if len(x)>=3 and x.score_claude.nunique()>1 and x.score_bert.nunique()>1: rho.append(stats.spearmanr(x.score_claude,x.score_bert).statistic)
    agree.append(int(x.score_claude.values.argmax()==x.score_bert.values.argmax()))
R['mean_spearman_claude_vs_bert']=float(np.nanmean(rho)); R['top1_agreement_claude_bert']=float(np.mean(agree))
R['share_divergent_gt_0.5']=float((abs(d.score_claude-d.score_bert)>0.5).mean())
# weight sensitivity: how often does the rank-1 question change vs published w_C=.65
base={c:x.score_final.values.argmax() for c,x in g.items()}
ws=np.linspace(0,1,21); chg=[]; S=[]
for w in ws:
    ch=0; sr=[]
    for c,x in g.items():
        s=w*x.score_claude.values+(1-w)*x.score_bert.values; ch+=int(s.argmax()!=base[c]); sr.append(s.max())
    chg.append(ch/len(g)); S.append(np.mean(sr))
R['weight_sensitivity']={'w_C':ws.tolist(),'share_top1_changed':chg,'mean_top1_score':S}
json.dump(R,open(os.path.join(out,'summary.json'),'w'),indent=1)
f1,ax=plt.subplots(figsize=(3.5,2.3)); ax.hist(d.score_final,bins=np.arange(0,1.05,.05),color='#257de0',edgecolor='white'); ax.axvline(d.score_final.mean(),color='#f47230',ls='--'); ax.set_xlabel('Fused score'); ax.set_ylabel('Questions'); f1.savefig(os.path.join(out,'Fig_hist_scores.pdf'),bbox_inches='tight')
if 'kpi_densidad' in top: 
    f2,ax=plt.subplots(figsize=(3.5,2.3)); ax.scatter(top.kpi_densidad,top.score_final,s=8,color='#257de0'); ax.set_xlabel('KPI'); ax.set_ylabel('Rank-1 fused score'); R['spearman_kpi_top1']=float(stats.spearmanr(top.kpi_densidad,top.score_final).statistic); f2.savefig(os.path.join(out,'Fig_kpi_vs_top1.pdf'),bbox_inches='tight')
f3,ax=plt.subplots(figsize=(3.5,2.3)); ax.plot(ws,np.array(chg)*100,color='#257de0'); ax.axvline(.65,color='#f47230',ls='--'); ax.set_xlabel('Judge weight $w_C$'); ax.set_ylabel('Rank-1 question changed (%)'); f3.savefig(os.path.join(out,'Fig_weight_sensitivity.pdf'),bbox_inches='tight')
json.dump(R,open(os.path.join(out,'summary.json'),'w'),indent=1); print(json.dumps({k:v for k,v in R.items() if k!='weight_sensitivity'},indent=1))
