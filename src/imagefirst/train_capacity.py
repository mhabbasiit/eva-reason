#!/usr/bin/env python3
"""Capacity check."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
SEED=1234; CLASSES=("LOW","NORMAL","HIGH"); IDX={c:i for i,c in enumerate(CLASSES)}
PAN=ROOT/"data"/"imagefirst"/"pilot"/"panels"
DEV="cuda" if torch.cuda.is_available() else "cpu"

def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(inplace=True),
                         nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))
class CNN(nn.Module):
    def __init__(s,cin=10,n=3):
        super().__init__()
        s.f=nn.Sequential(block(cin,32),block(32,64),block(64,128),block(128,256),
                          nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(0.3),nn.Linear(256,n))
    def forward(s,x): return s.f(x)

def load_panel(stem,down=None):
    d=PAN/stem; meta=json.loads((d/"panel.json").read_text())
    a=np.stack([np.asarray(Image.open(p).convert("L"),dtype=np.float32)/255.0
                for p in meta["tile_paths"]])
    if down:
        t=torch.from_numpy(a)[None]
        t=torch.nn.functional.interpolate(t,size=(down,down),mode="area")
        t=torch.nn.functional.interpolate(t,size=(256,256),mode="nearest")
        a=t[0].numpy()
    return a

def macro_f1(y,p):
    f=[]
    for c in range(3):
        tp=((p==c)&(y==c)).sum(); fp=((p==c)&(y!=c)).sum(); fn=((p!=c)&(y==c)).sum()
        pr=tp/(tp+fp) if tp+fp else 0.0; rc=tp/(tp+fn) if tp+fn else 0.0
        f.append(2*pr*rc/(pr+rc) if pr+rc else 0.0)
    return float(np.mean(f))
def bal_acc(y,p):
    r=[]
    for c in range(3):
        n=(y==c).sum()
        if n: r.append(((p==c)&(y==c)).sum()/n)
    return float(np.mean(r))

def folds(y,k=5,seed=SEED):
    rng=np.random.RandomState(seed); out=np.zeros(len(y),dtype=int)
    for c in range(3):
        idx=np.where(y==c)[0]; rng.shuffle(idx)
        for j,i in enumerate(idx): out[i]=j%k
    return out

def run_fold(X,y,tr,va,te,down=None,log=None):
    torch.manual_seed(SEED); np.random.seed(SEED)
    m=CNN().to(DEV)
    cnt=np.bincount(y[tr],minlength=3).astype(np.float64); cnt[cnt==0]=1
    w=cnt.sum()/(3*cnt); w=w/w.mean()
    lossf=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=DEV))
    opt=torch.optim.Adam(m.parameters(),lr=3e-4)
    best=(-1,None,0)
    for ep in range(40):
        m.train(); perm=np.random.permutation(tr)
        for i in range(0,len(perm),32):
            b=perm[i:i+32]
            xb=torch.tensor(X[b],device=DEV); yb=torch.tensor(y[b],device=DEV,dtype=torch.long)
            opt.zero_grad(); l=lossf(m(xb),yb); l.backward(); opt.step()
        m.eval(); pv=[]
        with torch.no_grad():
            for i in range(0,len(va),64):
                pv.append(m(torch.tensor(X[va[i:i+64]],device=DEV)).argmax(1).cpu().numpy())
        f1=macro_f1(y[va],np.concatenate(pv))
        if f1>best[0]: best=(f1,{k:v.detach().clone() for k,v in m.state_dict().items()},ep)
        if ep-best[2]>=8: break
    m.load_state_dict(best[1]); m.eval(); pt=[]
    with torch.no_grad():
        for i in range(0,len(te),64):
            pt.append(m(torch.tensor(X[te[i:i+64]],device=DEV)).argmax(1).cpu().numpy())
    return np.concatenate(pt),best[0],best[2]

def evaluate(target,subs,down=None,tag=""):
    S=[s for s in subs if s.get(f"target_{target}") in CLASSES]
    y=np.array([IDX[s[f"target_{target}"]] for s in S])
    print(f"\n=== TARGET {target}{tag}: n={len(S)}  {dict(Counter(CLASSES[i] for i in y))}",flush=True)
    X=np.stack([load_panel(s["panel_stem"],down) for s in S])
    fold=folds(y)
    oof=np.full(len(S),-1); fr=[]
    for k in range(5):
        te=np.where(fold==k)[0]; rest=np.where(fold!=k)[0]
        vf=folds(y[rest],5,SEED+k); va=rest[vf==0]; tr=rest[vf!=0]
        p,vf1,be=run_fold(X,y,tr,va,te,down)
        oof[te]=p
        fr.append(dict(fold=k,n_test=len(te),bal_acc=round(bal_acc(y[te],p),4),
                       macro_f1=round(macro_f1(y[te],p),4),
                       acc=round(float((p==y[te]).mean()),4),val_macro_f1=round(vf1,4),best_epoch=be))
        print(f"  fold {k}: n={len(te):>3} bal_acc {fr[-1]['bal_acc']:.3f} "
              f"macroF1 {fr[-1]['macro_f1']:.3f} acc {fr[-1]['acc']:.3f} "
              f"(val F1 {vf1:.3f} @ep{be})",flush=True)
    M=np.zeros((3,3),dtype=int)
    for a,b in zip(y,oof): M[a,b]+=1
    rec={CLASSES[c]:(int(M[c,c]),int(M[c].sum())) for c in range(3)}
    res=dict(target=target,tag=tag,n=len(S),per_class=dict(Counter(CLASSES[i] for i in y)),
        oof_balanced_accuracy=round(bal_acc(y,oof),4),oof_macro_f1=round(macro_f1(y,oof),4),
        oof_accuracy=round(float((oof==y).mean()),4),
        confusion=M.tolist(),per_class_recall=rec,folds=fr)
    print(f"  OOF: bal_acc {res['oof_balanced_accuracy']:.4f}  macroF1 {res['oof_macro_f1']:.4f}  "
          f"acc {res['oof_accuracy']:.4f}")
    print(f"  confusion (rows gold LOW/NORMAL/HIGH, cols predicted): {M.tolist()}")
    print(f"  per-class recall {rec}")
    return res

def icv_baseline(target,subs):
    from sklearn.linear_model import LogisticRegression
    S=[s for s in subs if s.get(f"target_{target}") in CLASSES and s.get("icv")]
    y=np.array([IDX[s[f"target_{target}"]] for s in S]); X=np.array([[s["icv"]] for s in S])
    X=(X-X.mean())/X.std()
    fold=folds(y); oof=np.full(len(S),-1)
    for k in range(5):
        te=fold==k; tr=~te
        lr=LogisticRegression(max_iter=2000,class_weight="balanced").fit(X[tr],y[tr])
        oof[te]=lr.predict(X[te])
    M=np.zeros((3,3),dtype=int)
    for a,b in zip(y,oof): M[a,b]+=1
    r=dict(target=target,n=len(S),oof_balanced_accuracy=round(bal_acc(y,oof),4),
           oof_macro_f1=round(macro_f1(y,oof),4),oof_accuracy=round(float((oof==y).mean()),4),
           confusion=M.tolist())
    print(f"\n  ICV-only baseline, target {target}: n={len(S)} bal_acc "
          f"{r['oof_balanced_accuracy']:.4f} macroF1 {r['oof_macro_f1']:.4f} acc {r['oof_accuracy']:.4f}")
    return r

if __name__=="__main__":
    man=json.loads((ROOT/"manifests"/"capacity_hcpya_v1.json").read_text())
    subs=man["subjects"]
    print(f"device {DEV} | subjects {len(subs)} | protocol frozen in the module docstring")
    out=dict(device=DEV,seed=SEED,n_subjects=len(subs),
             protocol_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             manifest_sha256=hashlib.sha256(
                 (ROOT/"manifests"/"capacity_hcpya_v1.json").read_bytes()).hexdigest())
    out["cnn"]={t:evaluate(t,subs) for t in ("A","B")}
    out["icv_only"]={t:icv_baseline(t,subs) for t in ("A","B")}
    out["lowres_control"]={t:evaluate(t,subs,down=16,tag=" [16x16 low-resolution image control]")
                           for t in ("A","B")}
    (ROOT/"results"/"capacity_check.json").write_text(json.dumps(out,indent=2))
    print("\nwritten results/capacity_check.json")
