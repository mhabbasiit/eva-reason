#!/usr/bin/env python3
"""CAPACITY v2 - DETERMINISTIC protocol."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"/"imagefirst"))
import train_capacity as V1
import train_r1 as R1

torch.backends.cudnn.deterministic=True          # the only change
torch.backends.cudnn.benchmark=False

CLASSES=V1.CLASSES; IDX=V1.IDX; SEED=V1.SEED; DEV=V1.DEV
R0PAN=ROOT/"data"/"imagefirst"/"pilot"/"panels"
R1PAN=ROOT/"data"/"imagefirst"/"roi_panels"

def run_fold(X,y,tr,va,te,cin):
    """Byte-for-byte the v1 loop."""
    torch.manual_seed(SEED); np.random.seed(SEED)
    class C(V1.CNN):
        def __init__(s): super().__init__(cin=cin,n=3)
    m=C().to(DEV)
    cnt=np.bincount(y[tr],minlength=3).astype(np.float64); cnt[cnt==0]=1
    w=cnt.sum()/(3*cnt); w=w/w.mean()
    lossf=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=DEV))
    opt=torch.optim.Adam(m.parameters(),lr=3e-4)
    best=(-1,None,0)
    for ep in range(40):
        m.train(); perm=np.random.permutation(tr)
        for i in range(0,len(perm),32):
            b=perm[i:i+32]
            opt.zero_grad()
            lossf(m(torch.tensor(X[b],device=DEV)),
                  torch.tensor(y[b],device=DEV,dtype=torch.long)).backward(); opt.step()
        m.eval(); pv=[]
        with torch.no_grad():
            for i in range(0,len(va),64):
                pv.append(m(torch.tensor(X[va[i:i+64]],device=DEV)).argmax(1).cpu().numpy())
        f1=V1.macro_f1(y[va],np.concatenate(pv))
        if f1>best[0]: best=(f1,{k:v.detach().clone() for k,v in m.state_dict().items()},ep)
        if ep-best[2]>=8: break
    m.load_state_dict(best[1]); m.eval(); pt=[]
    with torch.no_grad():
        for i in range(0,len(te),64):
            pt.append(m(torch.tensor(X[te[i:i+64]],device=DEV)).argmax(1).cpu().numpy())
    return np.concatenate(pt),best[0],best[2]

def load_r0(stem,down=None): return V1.load_panel(stem,down)
def load_r1(stem):
    m=json.loads((R1PAN/stem/"panel.json").read_text())
    return np.stack([np.asarray(Image.open(p).convert("L"),dtype=np.float32)/255.0
                     for p in m["tile_paths"]])

def evaluate(name,subjects,labels,X):
    y=np.array([IDX[l] for l in labels]); cin=X.shape[1]
    fold=V1.folds(y); oof=np.full(len(y),-1); fr=[]
    for k in range(5):
        te=np.where(fold==k)[0]; rest=np.where(fold!=k)[0]
        vf=V1.folds(y[rest],5,SEED+k); va=rest[vf==0]; tr=rest[vf!=0]
        p,vf1,be=run_fold(X,y,tr,va,te,cin)
        oof[te]=p
        fr.append(dict(fold=k,n_test=len(te),bal_acc=round(V1.bal_acc(y[te],p),6),
            macro_f1=round(V1.macro_f1(y[te],p),6),acc=round(float((p==y[te]).mean()),6),
            val_macro_f1=round(vf1,6),best_epoch=be))
        print(f"  fold {k}: bal_acc {fr[-1]['bal_acc']:.6f} macroF1 {fr[-1]['macro_f1']:.6f} "
              f"(val F1 {vf1:.4f} @ep{be})",flush=True)
    M=np.zeros((3,3),dtype=int)
    for a,b in zip(y,oof): M[a,b]+=1
    res=dict(name=name,n=len(y),channels=int(cin),
        per_class=dict(Counter(CLASSES[i] for i in y)),
        oof_balanced_accuracy=round(V1.bal_acc(y,oof),6),
        oof_macro_f1=round(V1.macro_f1(y,oof),6),
        oof_accuracy=round(float((oof==y).mean()),6),
        confusion=M.tolist(),
        per_class_recall={CLASSES[c]:(int(M[c,c]),int(M[c].sum())) for c in range(3)},
        folds=fr,
        oof=[dict(subject=s,fold=int(fold[i]),gold=CLASSES[y[i]],
                  oof_prediction=CLASSES[int(oof[i])],correct=bool(oof[i]==y[i]))
             for i,s in enumerate(subjects)])
    print(f"  OOF bal_acc {res['oof_balanced_accuracy']:.6f}  macroF1 {res['oof_macro_f1']:.6f}  "
          f"acc {res['oof_accuracy']:.6f}",flush=True)
    return res

def conditions():
    cap=json.loads((ROOT/"manifests"/"capacity_hcpya_v1.json").read_text())["subjects"]
    r1=json.loads((ROOT/"manifests"/"r1_representation_v1.json").read_text())["subjects"]
    out={}
    A=[r for r in r1["R1V"]]
    out["A_R1V"]=(("A  R1-V ventricular ROI"),[r["subject"] for r in A],[r["label"] for r in A],
                  np.stack([load_r1(r["panel_stem"]) for r in A]))
    B=[s for s in cap if s.get("target_A") in CLASSES]
    out["B_R0_ventricle"]=(("B  R0 whole-brain, ventricle target"),[s["subject"] for s in B],
        [s["target_A"] for s in B],np.stack([load_r0(s["panel_stem"]) for s in B]))
    out["C_R0_16_ventricle"]=(("C  R0 16x16 low-resolution control, ventricle target"),
        [s["subject"] for s in B],[s["target_A"] for s in B],
        np.stack([load_r0(s["panel_stem"],16) for s in B]))
    H=[r for r in r1["R1H"]]
    out["D_R1H"]=(("D  R1-H hippocampal ROI"),[r["subject"] for r in H],[r["label"] for r in H],
                  np.stack([load_r1(r["panel_stem"]) for r in H]))
    Bh=[s for s in cap if s.get("target_B") in CLASSES]
    out["B_R0_hippocampus"]=(("B  R0 whole-brain, hippocampus target"),[s["subject"] for s in Bh],
        [s["target_B"] for s in Bh],np.stack([load_r0(s["panel_stem"]) for s in Bh]))
    out["C_R0_16_hippocampus"]=(("C  R0 16x16 low-resolution control, hippocampus target"),
        [s["subject"] for s in Bh],[s["target_B"] for s in Bh],
        np.stack([load_r0(s["panel_stem"],16) for s in Bh]))
    return out

def icv(cap,key,tag):
    from sklearn.linear_model import LogisticRegression
    S=[s for s in cap if s.get(key) in CLASSES and s.get("icv")]
    y=np.array([IDX[s[key]] for s in S]); X=np.array([[s["icv"]] for s in S])
    X=(X-X.mean())/X.std(); fold=V1.folds(y); oof=np.full(len(S),-1)
    for k in range(5):
        te=fold==k
        oof[te]=LogisticRegression(max_iter=2000,class_weight="balanced").fit(
            X[~te],y[~te]).predict(X[te])
    M=np.zeros((3,3),dtype=int)
    for a,b in zip(y,oof): M[a,b]+=1
    return dict(name=tag,n=len(S),oof_balanced_accuracy=round(V1.bal_acc(y,oof),6),
        oof_macro_f1=round(V1.macro_f1(y,oof),6),oof_accuracy=round(float((oof==y).mean()),6),
        confusion=M.tolist(),
        oof=[dict(subject=s["subject"],fold=int(fold[i]),gold=CLASSES[y[i]],
                  oof_prediction=CLASSES[int(oof[i])],correct=bool(oof[i]==y[i]))
             for i,s in enumerate(S)])

if __name__=="__main__":
    which=sys.argv[1] if len(sys.argv)>1 else "all"
    tag=sys.argv[2] if len(sys.argv)>2 else "run1"
    print(f"CAPACITY v2 deterministic | device {DEV} | cudnn.deterministic="
          f"{torch.backends.cudnn.deterministic} benchmark={torch.backends.cudnn.benchmark}",flush=True)
    C=conditions()
    keys=["A_R1V"] if which=="repro" else list(C)
    out=dict(version="capacity v2 deterministic",device=DEV,seed=SEED,
        cudnn=dict(deterministic=True,benchmark=False),
        protocol_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        v1_protocol_sha256=hashlib.sha256((ROOT/"src/imagefirst/train_capacity.py").read_bytes()).hexdigest(),
        results={})
    for k in keys:
        nm,subs,labs,X=C[k]
        print(f"\n=== {nm}: n={len(subs)} channels={X.shape[1]}",flush=True)
        out["results"][k]=evaluate(nm,subs,labs,X)
    if which!="repro":
        cap=json.loads((ROOT/"manifests"/"capacity_hcpya_v1.json").read_text())["subjects"]
        out["results"]["E_icv_ventricle"]=icv(cap,"target_A","E  ICV-only, ventricle target")
        out["results"]["E_icv_hippocampus"]=icv(cap,"target_B","E  ICV-only, hippocampus target")
        for k in ("E_icv_ventricle","E_icv_hippocampus"):
            r=out["results"][k]
            print(f"\n{r['name']}: n={r['n']} bal_acc {r['oof_balanced_accuracy']:.6f}",flush=True)
    p=ROOT/"results"/(f"capacity_v2_{tag}.json" if which=="repro" else "capacity_v2.json")
    p.write_text(json.dumps(out,indent=2))
    print(f"\nwritten {p.relative_to(ROOT)}")
