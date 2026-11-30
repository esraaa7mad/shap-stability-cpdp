import pandas as pd, numpy as np, re, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sys
X=pd.read_excel(sys.argv[1],sheet_name=None)
OUT=sys.argv[2].rstrip('/')+'/'
NAVY='#17375E'; COL={'RF':'#2F4F8F','XGB':'#6AA84F','LR':'#ED7D31'}; MK={'NASA':'o','AEEEM':'s','ReLink':'^'}
FAMS=['NASA','AEEEM','ReLink']; MODS=['RF','XGB','LR']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13})
def parse(s):
    m=re.match(r'(-?[\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]',str(s)); return tuple(float(v) for v in m.groups())
def style(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.grid(axis='y',alpha=.25)

# Figure 1 workflow
fig=plt.figure(figsize=(26.06/4,11.66/4),dpi=400); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,45); ax.axis('off')
ax.text(50,40.5,'Experimental workflow for explanation-stability analysis',ha='center',va='center',fontsize=11,weight='bold',color=NAVY)
boxes=[('1. Benchmark\ndata','NASA: 20 pairs\nAEEEM: 20 pairs\nReLink: 6 pairs','#E8F0FB'),
       ('2. Pairwise\npreparation','Common family metrics\nPreprocessing fitted\non source only','#E6F3E6'),
       ('3. Model\nfitting','RF and XGB: 30 seeds\nLR: deterministic\n(single fit)','#FDF2E4'),
       ('4. Target\nevaluation','MCC and AUPRC\nBaselines and\nwithin-project reference','#FBE8E7'),
       ('5. SHAP\nexplanation','Mean |SHAP| on target\nFull feature ranking\nSigned SHAP retained','#F1E8FB'),
       ('6. Stability\nanalysis','Fixed target:\nS₁→T vs S₂→T\nJaccard, union Spearman\nk = 5, 10, 15','#E1F5F8')]
w=15.4; gap=1.1; x0=(100-(6*w+5*gap))/2
for i,(t,b,c) in enumerate(boxes):
    x=x0+i*(w+gap)
    ax.add_patch(FancyBboxPatch((x,9),w,23,boxstyle='round,pad=0.3,rounding_size=1.2',fc=c,ec=NAVY,lw=1.1))
    ax.text(x+w/2,27.3,t,ha='center',va='center',fontsize=6.4,weight='bold',color=NAVY)
    ax.text(x+w/2,16.5,b,ha='center',va='center',fontsize=5.0,color='#1F2A36',linespacing=1.35)
    if i<5: ax.annotate('',xy=(x+w+gap+0.2,20.5),xytext=(x+w-0.1,20.5),arrowprops=dict(arrowstyle='-|>',color=NAVY,lw=1))
ax.text(50,3.8,'Every transformation and model is fitted on the source project; predictions and explanations are evaluated on the same target instances.',ha='center',fontsize=5.8,color='#555555')
fig.savefig(OUT+'Figure1_workflow.png',dpi=400); plt.close()

def grouped(ax,vals,ylabel,ylim=None,within=None):
    xs=np.arange(3); bw=0.26
    for j,m in enumerate(MODS):
        est=[vals[(f,m)][0] for f in FAMS]; lo=[vals[(f,m)][0]-vals[(f,m)][1] for f in FAMS]; hi=[vals[(f,m)][2]-vals[(f,m)][0] for f in FAMS]
        ax.bar(xs+(j-1)*bw,est,bw,color=COL[m],label=m,yerr=[lo,hi],capsize=3,error_kw=dict(lw=1,ecolor='#333333'))
        if within is not None and m!='LR':
            ax.scatter(xs+(j-1)*bw,[within[(f,m)] for f in FAMS],marker='D',s=34,color='white',edgecolor='black',zorder=5,
                       label='Within-configuration (seed-to-seed)' if j==0 else None)
    ax.set_xticks(xs); ax.set_xticklabels(FAMS); ax.set_ylabel(ylabel); style(ax)
    if ylim: ax.set_ylim(*ylim)
    ax.axhline(0,color='#888888',lw=.8)

# Figure 2 performance
t5=X['Table5_Summary']
fig,axs=plt.subplots(1,2,figsize=(22.21/4,8.28/4),dpi=400)
for ax,col,lab in [(axs[0],'MCC, mean [95% CI]','MCC'),(axs[1],'AUPRC, mean [95% CI]','AUPRC')]:
    grouped(ax,{(r.Family,r.Model):parse(r[col]) for _,r in t5.iterrows()},lab)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=6.5,ncol=3,loc='lower center',bbox_to_anchor=(0.5,-0.01))
for ax in axs: ax.tick_params(labelsize=7); ax.yaxis.label.set_size(8)
fig.suptitle('Predictive performance (mean, target-clustered 95% CI)',fontsize=7.5,weight='bold',color=NAVY)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig(OUT+'Figure2_predictive_performance.png',dpi=400); plt.close()

# Figure 3 stability
w=X['Within_vs_Between']; w=w[w.k==10]
wj={(r.Family,r.Model):parse(r['Within-config Jaccard'])[0] for _,r in w.iterrows()}
ws={(r.Family,r.Model):parse(r['Within-config Spearman'])[0] for _,r in w.iterrows()}
fig,axs=plt.subplots(1,2,figsize=(22.21/4,8.28/4),dpi=400)
grouped(axs[0],{(r.Family,r.Model):parse(r['Jaccard, mean [95% CI]']) for _,r in t5.iterrows()},'Top-10 Jaccard',(0,1.0),wj)
grouped(axs[1],{(r.Family,r.Model):parse(r['Spearman (union), mean [95% CI]']) for _,r in t5.iterrows()},'Union-based Spearman',(-0.6,1.0),ws)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=6.5,ncol=4,loc='lower center',bbox_to_anchor=(0.5,-0.01))
for ax in axs: ax.tick_params(labelsize=7); ax.yaxis.label.set_size(8)
fig.suptitle('Between-source stability (bars, 95% CI) vs seed-to-seed stability (◇), k = 10',fontsize=7.5,weight='bold',color=NAVY)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig(OUT+'Figure3_stability_within_vs_between.png',dpi=400); plt.close()

# Figure 4 scatter comparison-level
D=X['Comparisons_k10']
fig,axs=plt.subplots(1,2,figsize=(22.18/4,8.28/4),dpi=400)
for ax,y,lab in [(axs[0],'jaccard','Top-10 Jaccard'),(axs[1],'spearman_union','Union-based Spearman')]:
    for f in FAMS:
        for m in MODS:
            d=D[(D.family==f)&(D.model==m)]
            ax.scatter(d.mean_auprc,d[y],marker=MK[f],s=16,color=COL[m],edgecolor='black',lw=.3,alpha=.85)
    ax.set_xlabel('Mean AUPRC of the two source models',fontsize=8); ax.set_ylabel(lab,fontsize=8); ax.tick_params(labelsize=7); style(ax); ax.grid(axis='x',alpha=.25)
from matplotlib.lines import Line2D
hs=[Line2D([],[],marker=MK[f],ls='',color='#777777',markeredgecolor='black',label=f) for f in FAMS]+[Line2D([],[],marker='o',ls='',color=COL[m],label=m) for m in MODS]
fig.legend(handles=hs,frameon=False,fontsize=6.5,ncol=6,loc='lower center',bbox_to_anchor=(0.5,-0.01))
fig.suptitle('Performance vs stability for the 189 fixed-target comparisons (k = 10)',fontsize=7.5,weight='bold',color=NAVY)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig(OUT+'Figure4_performance_vs_stability.png',dpi=400); plt.close()
from PIL import Image
print('figures saved to', OUT)
