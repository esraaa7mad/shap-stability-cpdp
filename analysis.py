import pandas as pd, numpy as np, glob, json, sys, warnings
from itertools import combinations
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
R, OUT = sys.argv[1], sys.argv[2]
FAMS={"NASA":["CM1","JM1","KC1","KC2","PC1"],"AEEEM":["EQ","JDT","LC","ML","PDE"],"ReLink":["Apache","Safe","ZXing"]}
MODELS=["RF","XGB","LR"]; P={"NASA":21,"AEEEM":15,"ReLink":26}; B=2000
def rd(fam,mod,suf):
    g=glob.glob(f"{R}/{fam}_{mod}*/{fam}_{mod}_{suf}"); return pd.read_csv(g[0]) if g else None
EXP,BET,WIT,SH,BASE,WP=[],[],[],[],[],[]
for fam in FAMS:
    for m in MODELS:
        for lst,suf in [(EXP,"Experiment_Results.csv"),(BET,"FixedTarget_Stability.csv"),(WIT,"WithinConfiguration_Stability.csv"),
                        (SH,"SHAP_Full_Rankings.csv"),(BASE,"Baselines_ByPair.csv"),(WP,"WithinProject_Folds.csv")]:
            d=rd(fam,m,suf)
            if d is not None: d["family"]=fam; d["model"]=m; lst.append(d)
EXP,BET,WIT,SH,BASE,WP=[pd.concat(x,ignore_index=True) for x in (EXP,BET,WIT,SH,BASE,WP)]

def cboot(df,col,cl="target",seed=2026):
    d=df[[cl,col]].dropna()
    if d.empty: return (np.nan,)*3
    gs=[g[col].values for _,g in d.groupby(cl)]; rng=np.random.default_rng(seed)
    bs=[np.concatenate([gs[i] for i in rng.integers(0,len(gs),len(gs))]).mean() for _ in range(B)]
    return d[col].mean(),np.percentile(bs,2.5),np.percentile(bs,97.5)
fmt=lambda t,d=3: "NA" if np.isnan(t[0]) else f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"

CFG=EXP.groupby(["family","model","source","target"])[["accuracy","precision","recall","f1","mcc","auprc"]].mean().reset_index()
PERF=CFG.set_index(["family","model","source","target"])
COMP=BET.groupby(["family","model","target","source1","source2","k","k_effective"])[["jaccard","spearman_union","spearman_intersection"]].mean().reset_index()
for met in ["mcc","auprc"]:
    a=PERF[met].reindex(list(zip(COMP.family,COMP.model,COMP.source1,COMP.target))).values
    b=PERF[met].reindex(list(zip(COMP.family,COMP.model,COMP.source2,COMP.target))).values
    COMP[f"mean_{met}"]=(a+b)/2; COMP[f"gap_{met}"]=np.abs(a-b)
COMP["full_ranking"]=COMP.k_effective==COMP.family.map(P)

# Table 3
t3=[]
for fam in FAMS:
    cc=json.load(open(glob.glob(f"{R}/{fam}_LR*/{fam}_LR_Settings.json")[0]))["class_counts"]
    for p,v in cc.items(): t3.append({"Family":fam,"Project":p,"Instances":v["rows"],"Defective":v["defective"],"Defective %":round(100*v["defective"]/v["rows"],2),"Common features":P[fam]})
T3=pd.DataFrame(t3)

# Table 5
r=[]
for fam in FAMS:
    for m in MODELS:
        c=CFG[(CFG.family==fam)&(CFG.model==m)]; s=COMP[(COMP.family==fam)&(COMP.model==m)&(COMP.k==10)]
        r.append({"Family":fam,"Model":m,"N_pred":len(c),"N_stab":len(s),"Seeds":EXP[(EXP.family==fam)&(EXP.model==m)].seed.nunique(),
                  "MCC, mean [95% CI]":fmt(cboot(c,"mcc")),"AUPRC, mean [95% CI]":fmt(cboot(c,"auprc")),
                  "Jaccard, mean [95% CI]":fmt(cboot(s,"jaccard")),"Spearman (union), mean [95% CI]":fmt(cboot(s,"spearman_union")),
                  "Spearman (intersection), mean [95% CI]":fmt(cboot(s,"spearman_intersection"))})
T5=pd.DataFrame(r)

# within vs between
r=[]
for fam in FAMS:
    for m in ["RF","XGB"]:
        for k in [5,10,15]:
            w=WIT[(WIT.family==fam)&(WIT.model==m)&(WIT.k==k)].groupby(["target","source"])[["jaccard","spearman_union"]].mean().reset_index()
            b=COMP[(COMP.family==fam)&(COMP.model==m)&(COMP.k==k)]
            r.append({"Family":fam,"Model":m,"k":k,"Within-config Jaccard":fmt(cboot(w,"jaccard")),"Between-source Jaccard":fmt(cboot(b,"jaccard")),
                      "Within-config Spearman":fmt(cboot(w,"spearman_union")),"Between-source Spearman":fmt(cboot(b,"spearman_union")),
                      "Jaccard drop (within − between)":round(w.jaccard.mean()-b.jaccard.mean(),3)})
WVB=pd.DataFrame(r)

# k sensitivity
r=[]
for fam in FAMS:
    for m in MODELS:
        for meas,col in [("Jaccard","jaccard"),("Spearman (union)","spearman_union"),("Spearman (intersection)","spearman_intersection")]:
            row={"Family":fam,"Model":m,"Measure":meas}
            for k in [5,10,15]:
                s=COMP[(COMP.family==fam)&(COMP.model==m)&(COMP.k==k)]
                row[f"k={k}"]=fmt(cboot(s,col))+(" †" if s.full_ranking.any() else "")
            r.append(row)
KS=pd.DataFrame(r)

# RQ3
D=COMP[COMP.k==10].copy(); D["cluster"]=D.family+"_"+D.target
def bcorr(d,x,y,seed=2026):
    d=d[[x,y,"cluster"]].dropna()
    est=spearmanr(d[x],d[y]).correlation; gs=[g for _,g in d.groupby("cluster")]; rng=np.random.default_rng(seed); o=[]
    for _ in range(B):
        bb=pd.concat([gs[i] for i in rng.integers(0,len(gs),len(gs))])
        if bb[x].nunique()>1 and bb[y].nunique()>1: o.append(spearmanr(bb[x],bb[y]).correlation)
    return est,np.nanpercentile(o,2.5),np.nanpercentile(o,97.5)
r=[]
for (fam,m),g in list(D.groupby(["family","model"]))+[(("All","All"),D)]:
    for x in ["mean_mcc","gap_mcc","mean_auprc","gap_auprc"]:
        for y in ["jaccard","spearman_union"]:
            r.append({"Family":fam,"Model":m,"N comparisons":len(g),"Targets":g.cluster.nunique(),"Performance":x,"Stability":y,
                      "Spearman rho [95% target-clustered CI]":fmt(bcorr(g,x,y)) if len(g)>=6 else "NA (too few)"})
RQ3C=pd.DataFrame(r)
Z=D.copy()
for c in ["mean_mcc","gap_mcc","mean_auprc","gap_auprc"]: Z[c+"_z"]=(Z[c]-Z[c].mean())/Z[c].std()
r=[]
for y in ["jaccard","spearman_union"]:
    for perf in ["mcc","auprc"]:
        fit=smf.mixedlm(f"{y} ~ mean_{perf}_z + gap_{perf}_z + C(model, Treatment('LR')) + C(family, Treatment('NASA'))",Z,groups=Z["cluster"]).fit(reml=True)
        ci=fit.conf_int()
        for t in fit.params.index:
            if t=="Group Var": continue
            r.append({"Outcome":y,"Performance metric":perf.upper(),"Term":t,"Coefficient":round(fit.params[t],4),
                      "95% CI":f"[{ci.loc[t,0]:.4f}, {ci.loc[t,1]:.4f}]","p":round(fit.pvalues[t],4),"N":int(fit.nobs),"Targets (random intercept)":Z.cluster.nunique()})
RQ3M=pd.DataFrame(r)

# RQ4
S=SH.copy(); S["p"]=S.family.map(P); S["nr"]=(S["rank"]-1)/(S.p-1); S["top10"]=S["rank"]<=np.minimum(10,S.p); S["sign"]=np.sign(S.mean_signed_shap)
dc=lambda x:(lambda z: np.nan if len(z)==0 else max((z>0).mean(),(z<0).mean()))(x[x!=0])
RQ4=S.groupby(["family","model","feature"]).agg(**{"Eligible runs":("rank","size"),"Top-10 frequency":("top10","mean"),
    "Median normalized rank":("nr","median"),"Rank IQR":("nr",lambda x:x.quantile(.75)-x.quantile(.25)),"Rank SD":("nr","std"),
    "Modal direction":("sign",lambda x:"+" if (x>0).sum()>=(x<0).sum() else "−"),"Direction consistency":("sign",dc)}).reset_index()
RQ4=RQ4.sort_values(["family","model","Top-10 frequency","Median normalized rank"],ascending=[True,True,False,True]).round(3)
RQ4.columns=["Family","Model","Feature"]+list(RQ4.columns[3:])

# baselines
r=[]
for fam in FAMS:
    pb=BASE[(BASE.family==fam)&(BASE.model=="LR")&(BASE.baseline=="Source Prior Probability")].set_index(["source","target"])["auprc"]
    for m in MODELS:
        c=CFG[(CFG.family==fam)&(CFG.model==m)].copy()
        c["prior_auprc"]=pb.reindex(list(zip(c.source,c.target))).values; c["d_auprc"]=c.auprc-c.prior_auprc
        wp=WP[(WP.family==fam)&(WP.model==m)].groupby("project")[["mcc","auprc"]].mean()
        r.append({"Family":fam,"Model":m,"CPDP MCC":fmt(cboot(c,"mcc")),"Majority-class MCC":"0.000 (degenerate)",
                  "CPDP AUPRC":fmt(cboot(c,"auprc")),"Prior-probability AUPRC":fmt(cboot(c,"prior_auprc")),
                  "CPDP − Prior AUPRC":fmt(cboot(c,"d_auprc")),"Within-project MCC (reference)":round(wp.mcc.mean(),3),
                  "Within-project AUPRC (reference)":round(wp.auprc.mean(),3)})
BL=pd.DataFrame(r)

# Appendix A
g=EXP.groupby(["family","source","target","model"])
A=g.agg(Seeds=("seed","nunique"),Features=("n_features","first"),Accuracy=("accuracy","mean"),Precision=("precision","mean"),
        Recall=("recall","mean"),F1=("f1","mean"),MCC=("mcc","mean"),AUPRC=("auprc","mean"),
        a=("mcc",lambda x:x.quantile(.025)),b=("mcc",lambda x:x.quantile(.975)),c=("auprc",lambda x:x.quantile(.025)),d=("auprc",lambda x:x.quantile(.975))).reset_index()
A["MCC 95% seed interval"]=np.where(A.Seeds>1,"["+A.a.round(3).astype(str)+", "+A.b.round(3).astype(str)+"]","NA (deterministic)")
A["AUPRC 95% seed interval"]=np.where(A.Seeds>1,"["+A.c.round(3).astype(str)+", "+A.d.round(3).astype(str)+"]","NA (deterministic)")
A.insert(0,"Experiment ID",A.family+"-"+A.model+"-"+A.source+"→"+A.target)
A=A.drop(columns=list("abcd")).round(4); A.columns=["Experiment ID","Family","Source","Target","Model"]+list(A.columns[5:])

# Finding 11 check
r=[]
for fam in FAMS:
    a=PERF.loc[(fam,"RF")][["mcc","auprc"]]; b=PERF.loc[(fam,"LR")][["mcc","auprc"]].loc[a.index]
    r.append({"Family":fam,"Max |RF−LR| MCC":round((a.mcc-b.mcc).abs().max(),4),"Max |RF−LR| AUPRC":round((a.auprc-b.auprc).abs().max(),4),"Duplicated?":"No" if not np.allclose(a.values,b.values) else "YES"})
F11=pd.DataFrame(r)
notes=pd.DataFrame({"Notes":[
 "CIs: target-clustered percentile bootstrap (2,000 resamples, seed 2026); targets resampled with replacement.",
 "N_stab counts unique fixed-target source-pair comparisons after averaging over matched seeds; seeds are never counted as independent comparisons.",
 "ReLink has only 3 targets (clusters): its CIs are crude and should be read descriptively.",
 "† in k-sensitivity: k' = min(k,p) equals the full feature set (AEEEM p=15 at k=15), so Jaccard = 1 by construction.",
 "Spearman (union): absent features get tied rank k'+1. Intersection Spearman is undefined when <2 shared features (excluded, not set to 0).",
 "RQ3 mixed model: predictors standardized (z-scores) → coefficients = change in stability per 1 SD; random intercept per family-target; reference levels LR and NASA.",
 "Majority-class baseline predicts the source majority class (non-defective) for every target module → MCC = 0 (degenerate)."]})
with pd.ExcelWriter(OUT) as w:
    for name,df in [("Notes",notes),("Table3_Datasets",T3),("Table5_Summary",T5),("Within_vs_Between",WVB),("TopK_Sensitivity",KS),
                    ("RQ3_Correlations",RQ3C),("RQ3_MixedModel",RQ3M),("RQ4_Features",RQ4),("Baselines",BL),("AppendixA",A),("Finding11_Check",F11),
                    ("Comparisons_k10",D.drop(columns="cluster").round(4))]:
        df.to_excel(w,sheet_name=name,index=False)
pd.set_option("display.width",250); pd.set_option("display.max_columns",20)
print(T5.to_string()); print(WVB[WVB.k==10].to_string()); print(KS.to_string()); print(RQ3M.to_string())
print(RQ3C[RQ3C.Family=="All"].to_string()); print(BL.to_string()); print(F11.to_string())
print(RQ4.groupby(["Family","Model"]).head(3).to_string())
