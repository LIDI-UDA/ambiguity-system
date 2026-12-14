import argparse
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
B,O,A,V,G='#257de0','#f47230','#00b894','#6a4ce2','#8a8a8a'; INK='#191919'
ap=argparse.ArgumentParser(); ap.add_argument('--outdir',default='paper/Figures'); OUTDIR=ap.parse_args().outdir
f,ax=plt.subplots(figsize=(7.0,3.0)); ax.set_xlim(0,106); ax.set_ylim(0,44); ax.axis('off')
def box(x,y,w,h,txt,fc,ec,fs=6.2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.2,rounding_size=1.0',fc=fc,ec=ec,lw=.9)); ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color=INK,linespacing=1.3)
def arr(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=.9,color=INK,shrinkA=0,shrinkB=0))
box(0.5,15,11,14,'Stored\ntranscript\n(caller +\noperator)','#f4f4f4',G)
box(15,15,13,14,'Signal\ndetector\n(spaCy +\nregex)','#eef4fd',B)
box(32,15,11,14,'KPI\n(Eq. 3)\n$\\alpha$=20\n$\\rightarrow n_q$','#eef4fd',B)
box(47,15,14,14,'Generator\nGPT-OSS 20B\n(local)\n$q_1,\\ldots,q_n$','#fdf1ea',O)
box(70,31,29,10,'LLM-as-judge (Claude Sonnet)\n$\\tilde s^{C}_i=\\frac{1}{10}(0.40A_i+0.35B_i+0.25C_i)$','#eaf8f4',A)
box(70,17,29,10,'Semantic encoder (mBERT)\ncosine to context summary,\nmin-max per conversation','#eaf8f4',A,5.8)
box(70,2,29,10,'Weighted fusion\n$S^{F}_i=0.65\\,\\tilde s^{C}_i+0.35\\,\\tilde s^{B}_i$\n$\\rightarrow$ rank-1 question','#f1eefc',V)
for a,b in [(12,14.6),(28.6,31.6),(43.6,46.6)]: arr(a,22,b,22)
ax.plot([61.2,66.5],[22,22],color=INK,lw=.9); ax.plot([66.5,66.5],[22,36],color=INK,lw=.9)
arr(66.5,36,69.6,36); arr(66.5,22,69.6,22)
# evaluators -> fusion (route on the right inside the axes)
ax.plot([99.2,102.5],[36,36],color=INK,lw=.9); ax.plot([99.2,102.5],[22,22],color=INK,lw=.9)
ax.plot([102.5,102.5],[36,7],color=INK,lw=.9); arr(102.5,7,99.4,7)
ax.text(0.5,43,'Deterministic stage',fontsize=7,color=G,fontweight='bold'); ax.text(47,43,'Generation',fontsize=7,color=G,fontweight='bold'); ax.text(70,43,'Dual evaluation and fusion',fontsize=7,color=G,fontweight='bold')
ax.text(0.5,5,'Reference-free: both evaluators score each (context, question)\npair; no gold-standard clarifying questions are required.',fontsize=6,color=G,style='italic',va='center')
import os
os.makedirs(OUTDIR,exist_ok=True); f.savefig(os.path.join(OUTDIR,'Fig5_architecture.pdf'),bbox_inches='tight')
