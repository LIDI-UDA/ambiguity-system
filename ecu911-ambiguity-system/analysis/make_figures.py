#!/usr/bin/env python
"""Regenerate paper Figures 2, 3, 4, 6, 7 and 8 as vector PDFs (fonttype 42).

Usage:
    python analysis/run_audit.py --input <private corpus.csv> --outdir outputs/audit
    python analysis/make_figures.py --audit-dir outputs/audit --outdir paper/Figures
    python analysis/make_fig5.py --outdir paper/Figures

Figs. 2-4 and 8 are computed from the audit outputs (no transcript text needed).
Figs. 6-7 plot the *evaluation* aggregates reported in the paper (Tables 8-9); they come from
the authors' LLM-judge run and cannot be recomputed from the corpus alone, so they are
hard-coded below (and can be replaced by question_level_analysis.py output).
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import detector as detect
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':8,'axes.labelsize':7.5,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.6,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'legend.frameon':False,
 'axes.grid':True,'grid.color':'#e3e3e3','grid.linewidth':0.5,'axes.axisbelow':True})
B,O,A,V,G='#257de0','#f47230','#00b894','#6a4ce2','#8a8a8a'; INK='#191919'
ap = argparse.ArgumentParser(); ap.add_argument('--audit-dir', default='outputs/audit'); ap.add_argument('--outdir', default='paper/Figures')
args = ap.parse_args(); os.makedirs(args.outdir, exist_ok=True)
OUT = args.outdir.rstrip('/') + '/'
R = json.load(open(os.path.join(args.audit_dir, 'results.json')))
c = pd.read_csv(os.path.join(args.audit_dir, 'conv.csv'), dtype={'codigo': str})
t = pd.read_csv(os.path.join(args.audit_dir, 'turns_flags.csv'), dtype={'codigo': str})
W=7.0  # full text width (in) approx; column = 3.45
def lab(ax,s): ax.text(-0.02,1.08,s,transform=ax.transAxes,fontweight='bold',fontsize=9,va='bottom',ha='right')
def save(f,n): f.savefig(OUT+n,bbox_inches='tight'); plt.close(f)
short={'Citizen Security':'Citizen\nSecurity','Health Management':'Health\nMgmt.','Traffic & Mobility':'Traffic &\nMobility','Accident Management':'Accident\nMgmt.','Municipal Services':'Municipal\nServices','Military Service':'Military\nService'}
order=['Citizen Security','Health Management','Traffic & Mobility','Accident Management','Municipal Services','Military Service']

# ---- Fig2 corpus
f,ax=plt.subplots(1,3,figsize=(W,2.3),gridspec_kw={'width_ratios':[1.1,0.85,1.2]})
ax[0].hist(c.words,bins=np.arange(165,425,15),color=B,edgecolor='white',linewidth=.6)
for x,l in [(170.83,r'$\mu$=170.8'),(413.85,r'$\mu$+2.7$\sigma$=413.9')]:
    ax[0].axvline(x,color=O,ls='--',lw=1); 
ax[0].text(178,70,'lower bound\n170.8',color=O,fontsize=6.5,va='top',ha='left'); ax[0].text(408,48,'upper bound\n413.9',color=O,fontsize=6.5,ha='right',va='top')
ax[0].set_ylim(0,72); ax[0].set_xlabel('Words per conversation (both speakers)'); ax[0].set_ylabel('Conversations'); lab(ax[0],'(a)')
vc=c.tipo.value_counts().reindex(order)
ax[1].barh(range(6),vc.values,color=B,height=.62); ax[1].set_yticks(range(6)); ax[1].set_yticklabels([s.replace('\n',' ') for s in order]); ax[1].invert_yaxis()
for i,v in enumerate(vc.values): ax[1].text(v+3,i,f'{v} ({v/357*100:.1f}%)',va='center',fontsize=6.5)
ax[1].set_xlim(0,340); ax[1].set_xlabel('Conversations'); ax[1].grid(axis='y',visible=False); lab(ax[1],'(b)')
ko=['Red','Orange','Yellow','Green']; kc=c.clave.value_counts().reindex(ko); kcol={'Red':'#c0392b','Orange':O,'Yellow':'#d9a400','Green':'#2e8b3d'}
ax[2].bar(range(4),kc.values,color=[kcol[k] for k in ko],width=.62)
for i,v in enumerate(kc.values): ax[2].text(i,v+4,f'{v}\n({v/357*100:.1f}%)',ha='center',fontsize=6)
ax[2].set_xlim(-0.7,3.7); ax[2].set_xticks(range(4)); ax[2].set_xticklabels(ko,fontsize=6.3); ax[2].set_ylim(0,260); ax[2].set_ylabel('Conversations'); ax[2].set_xlabel('Urgency key'); ax[2].grid(axis='x',visible=False); lab(ax[2],'(c)')
f.tight_layout(w_pad=0.6); save(f,'Fig2_corpus.pdf')

# ---- Fig3 KPI
f,ax=plt.subplots(1,3,figsize=(W,2.4),gridspec_kw={'width_ratios':[1,1,1.05]})
x=np.linspace(0,1,300)
for a,col,ls in [(5,A,'-'),(20,B,'-'),(80,V,'-')]:
    ax[0].plot(x,np.log1p(a*x)/np.log1p(a),color=col,lw=1.4,label=fr'$\alpha$={a}'+(' (used)' if a==20 else ''))
ax[0].plot(x,x,color=G,lw=.8,ls=':',label='identity')
ax[0].set_xlabel('Raw density $\\mathrm{KPI}_{raw}$\n(signals / caller word)'); ax[0].set_ylabel('KPI'); ax[0].legend(loc='lower right'); lab(ax[0],'(a)')
ax[1].hist(c.kpi,bins=np.arange(0.2,0.8,0.02),color=B,edgecolor='white',linewidth=.5)
for xv in [.30,.55]: ax[1].axvline(xv,color=O,ls='--',lw=1)
ym=ax[1].get_ylim()[1]; ax[1].text(.425,ym*.97,'Medium',ha='center',color=O,fontsize=6.5,va='top'); ax[1].text(.67,ym*.97,'High',ha='center',color=O,fontsize=6.5,va='top')
ax[1].set_xlabel('Conversation-level KPI'); ax[1].set_ylabel('Conversations'); lab(ax[1],'(b)')
bt=c.groupby('tipo').kpi.agg(['mean','std','size']).reindex(order); se=bt['std']/np.sqrt(bt['size'])
ax[2].barh(range(6),bt['mean'],xerr=se.fillna(0),color=B,height=.62,error_kw={'lw':.8,'capsize':2})
ax[2].set_yticks(range(6)); ax[2].set_yticklabels([s.replace('\n',' ') for s in order]); ax[2].invert_yaxis(); ax[2].set_xlim(0.3,0.65); ax[2].set_xlabel('Mean KPI ($\\pm$ s.e.)'); ax[2].grid(axis='y',visible=False)
for i,(m,n) in enumerate(zip(bt['mean'],bt['size'])): ax[2].text(0.302,i,f'n={n}',va='center',fontsize=6,color='white' if m>0.35 else INK)
lab(ax[2],'(c)'); f.tight_layout(w_pad=1.0); save(f,'Fig3_kpi.pdf')

# ---- Fig4 signals
cats=[('sint_sin_sujeto','Subject omission'),('lex_tiempo_vago','Vague time*'),('lex_deixis','Deixis'),('sint_coordinacion_ambigua','Ambiguous coord.'),('lex_vaguedad','Vagueness'),('sint_pronombre_ambiguo','Ambiguous pronoun'),('other','Other')]
oth=['lex_incertidumbre','sint_modificador_temporal','sint_preposicion_ambigua','lex_ubi_incompleta']
t['other']=t[oth].sum(axis=1)
pal=[B,O,A,V,'#f2a600','#ee7fac',G]
f,ax=plt.subplots(1,2,figsize=(W,2.6),gridspec_kw={'width_ratios':[1.5,1]})
ct=t.groupby('tipo_en')[[k for k,_ in cats]].sum().reindex(order); sh=ct.div(ct.sum(axis=1),axis=0)*100
left=np.zeros(6)
for (k,l),col in zip(cats,pal):
    ax[0].barh(range(6),sh[k],left=left,color=col,height=.66,label=l,edgecolor='white',linewidth=.6)
    for i,(v,lf) in enumerate(zip(sh[k],left)):
        if v>=9: ax[0].text(lf+v/2,i,f'{v:.0f}',ha='center',va='center',fontsize=6,color='white' if col in(B,V) else INK)
    left+=sh[k].values
ax[0].set_yticks(range(6)); ax[0].set_yticklabels([f"{s.replace(chr(10),' ')} (n={int(ct.loc[s].sum())})" for s in order]); ax[0].invert_yaxis(); ax[0].set_xlim(0,100); ax[0].set_xlabel('Share of signals (%)'); ax[0].grid(axis='y',visible=False)
ax[0].legend(ncol=4,loc='upper center',bbox_to_anchor=(0.45,-0.22),fontsize=6.3,handlelength=1,columnspacing=.8); lab(ax[0],'(a)')
ar=t[t.rol=='A'][[k for k,_ in cats]].sum(); orr=t[t.rol=='O'][[k for k,_ in cats]].sum()
y=np.arange(7); h=.38
ax[1].barh(y-h/2,ar.values,height=h,color=B,label='Caller turns'); ax[1].barh(y+h/2,orr.values,height=h,color=O,label='Operator turns',hatch='////',edgecolor='white',linewidth=0)
ax[1].set_yticks(y); ax[1].set_yticklabels([l for _,l in cats]); ax[1].invert_yaxis(); ax[1].set_xlabel('Signals detected'); ax[1].legend(loc='lower right'); ax[1].grid(axis='y',visible=False); lab(ax[1],'(b)')
f.tight_layout(w_pad=1.5); save(f,'Fig4_signals.pdf')

# ---- Fig6 recommended vs set mean (published tables)
def pair(ax,labels,s,r,title,ns):
    x=np.arange(len(labels)); w=.36
    ax.bar(x-w/2,s,w,color=G,label=r'All questions ($\bar S^F$)'); ax.bar(x+w/2,r,w,color=B,label=r'Rank-1 question ($\bar S_R$)')
    for i,(a,b) in enumerate(zip(s,r)): ax.text(i-w/2,a+.012,f'{a:.2f}',ha='center',fontsize=6); ax.text(i+w/2,b+.012,f'{b:.2f}',ha='center',fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels([f'{l}\n(n={n})' for l,n in zip(labels,ns)],fontsize=6.3); ax.set_ylim(0,1.08); ax.grid(axis='x',visible=False)
f,ax=plt.subplots(1,3,figsize=(W,2.4),gridspec_kw={'width_ratios':[1.05,0.8,1.5]},sharey=True)
pair(ax[0],['Red','Orange','Yellow','Green'],[.57,.59,.53,.55],[.88,.89,.91,.87],'',[162,104,10,32]); ax[0].set_ylabel('Mean score'); lab(ax[0],'(a)'); ax[0].set_xlabel('Urgency key')
pair(ax[1],['Low†','Medium','High'],[.52,.57,.59],[.84,.89,.87],'',[1,233,74]); lab(ax[1],'(b)'); ax[1].set_xlabel('KPI range')
pair(ax[2],['Citizen\nSec.','Health','Traffic','Accid.','Munic.','Milit.'],[.57,.59,.57,.56,.52,.47],[.88,.90,.89,.91,.81,.85],'',[190,59,45,9,3,2]); lab(ax[2],'(c)'); ax[2].set_xlabel('Incident type')
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=2,bbox_to_anchor=(0.5,-0.06))
f.tight_layout(w_pad=.8); save(f,'Fig6_scores.pdf')

# ---- Fig7 threshold profile (Table 8)
f,ax=plt.subplots(figsize=(3.5,2.3))
th=['$\\geq$0.90','$\\geq$0.80','$\\geq$0.70']; allq=[11.3,27.5,41.4]; rec=[58.9,85.4,None]
x=np.arange(2); w=.36
ax.bar(x-w/2,allq[:2],w,color=G,label='All questions (n=1,815)'); ax.bar(x+w/2,rec[:2],w,color=B,label='Rank-1 question (n=308)')
for i in range(2):
    ax.text(i-w/2,allq[i]+1.5,f'{allq[i]:.0f}%',ha='center',fontsize=6.5); ax.text(i+w/2,rec[i]+1.5,f'{rec[i]:.0f}%',ha='center',fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(['$S\\geq$0.90','$S\\geq$0.80']); ax.set_ylim(0,100); ax.set_ylabel('Share above threshold (%)'); ax.legend(loc='upper left'); ax.grid(axis='x',visible=False)
save(f,'Fig7_thresholds.pdf')

# ---- Fig8 audit
vs=R['variants']; names=['Published\nrules','"ya"\nremoved','No verbless\nfragments','Both\nrefinements','Caller-only\nsignals']
sel=[0,1,2,3,5]
base=c.copy()
import re
tt=t.copy(); ya=tt.has_ya
def kp(score):
    d=tt.assign(s=score); g=d.groupby('codigo').s.sum(); nA=d[d.rol=='A'].groupby('codigo').n_words.sum(); return pd.Series([detect.kpi(a,n) for a,n in zip(g,nA.reindex(g.index))],index=g.index)
scs=[tt.amb_score, tt.amb_score-ya, tt.amb_score-tt.sint_sin_sujeto*tt.verbless, tt.amb_score-ya-tt.sint_sin_sujeto*tt.verbless, tt.amb_score*(tt.rol=='A')]
f,ax=plt.subplots(1,2,figsize=(W,2.5),gridspec_kw={'width_ratios':[1.25,1]})
data=[kp(s).values for s in scs]
bp=ax[0].boxplot(data,orientation='vertical',widths=.55,patch_artist=True,showfliers=False,medianprops=dict(color=INK,lw=1),whiskerprops=dict(lw=.7),capprops=dict(lw=.7),boxprops=dict(lw=.7))
for p,col in zip(bp['boxes'],[B,G,G,G,O]): p.set_facecolor(col); p.set_alpha(.75)
ax[0].set_xticklabels(names,fontsize=6.3); ax[0].set_ylim(0.1,0.75)
for xv in [.30,.55]: ax[0].axhline(xv,color=O,ls='--',lw=.8)
ax[0].text(0.55,.285,'Low|Medium',fontsize=6,color=O,ha='left',va='top'); ax[0].text(0.55,.56,'Medium|High',fontsize=6,color=O,ha='left',va='bottom')
ax[0].set_ylabel('Conversation-level KPI'); ax[0].grid(axis='x',visible=False); lab(ax[0],'(a)')
al=R['alpha']; bottoms=np.zeros(len(al)); rng=[('Low',B),('Medium',A),('High',O)]
for k,col in [('Low',B),('Medium',A),('High',O),('Critical',V)]:
    v=np.array([a[k]*100 for a in al]); ax[1].bar(range(len(al)),v,bottom=bottoms,color=col,label=k,width=.62,edgecolor='white',linewidth=.6)
    for i,(vv,bb) in enumerate(zip(v,bottoms)):
        if vv>=8: ax[1].text(i,bb+vv/2,f'{vv:.0f}',ha='center',va='center',fontsize=6,color='white' if col in(B,V) else INK)
    bottoms+=v
ax[1].set_xticks(range(len(al))); ax[1].set_xticklabels([f"{a['alpha']}" for a in al]); ax[1].set_xlabel(r'Scale parameter $\alpha$'); ax[1].set_ylabel('Conversations (%)'); ax[1].legend(ncol=4,loc='upper center',bbox_to_anchor=(0.5,1.14),fontsize=6.3,handlelength=1,columnspacing=.7); ax[1].grid(axis='x',visible=False); lab(ax[1],'(b)')
f.tight_layout(w_pad=1.4); save(f,'Fig8_audit.pdf')
print('done')
