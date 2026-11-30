#!/usr/bin/env python3
"""P2 capacity analysis on representation R1."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"/"imagefirst"))
import train_capacity as T
from PIL import Image
PAN=ROOT/"data"/"imagefirst"/"roi_panels"
CLASSES=T.CLASSES; IDX=T.IDX; SEED=T.SEED

def load(stem):
    m=json.loads((PAN/stem/"panel.json").read_text())
    return np.stack([np.asarray(Image.open(p).convert("L"),dtype=np.float32)/255.0
                     for p in m["tile_paths"]])

def evaluate(rows,tag):
    y=np.array([IDX[r["label"]] for r in rows])
    X=np.stack([load(r["panel_stem"]) for r in rows])
    cin=X.shape[1]
    print(f"\n=== {tag}: n={len(rows)} channels={cin} {dict(Counter(CLASSES[i] for i in y))}",flush=True)
    fold=T.folds(y); oof=np.full(len(rows),-1); fr=[]
    _old=T.CNN
    class CNNc(_old):
        def __init__(s): super().__init__(cin=cin,n=3)
    T.CNN=CNNc
    try:
        for k in range(5):
            te=np.where(fold==k)[0]; rest=np.where(fold!=k)[0]
            vf=T.folds(y[rest],5,SEED+k); va=rest[vf==0]; tr=rest[vf!=0]
            p,vf1,be=T.run_fold(X,y,tr,va,te)
            oof[te]=p
            fr.append(dict(fold=k,n_test=len(te),bal_acc=round(T.bal_acc(y[te],p),4),
                macro_f1=round(T.macro_f1(y[te],p),4),acc=round(float((p==y[te]).mean()),4),
                val_macro_f1=round(vf1,4),best_epoch=be))
            print(f"  fold {k}: n={len(te):>3} bal_acc {fr[-1]['bal_acc']:.3f} "
                  f"macroF1 {fr[-1]['macro_f1']:.3f} acc {fr[-1]['acc']:.3f} "
                  f"(val F1 {vf1:.3f} @ep{be})",flush=True)
    finally: T.CNN=_old
    M=np.zeros((3,3),dtype=int)
    for a,b in zip(y,oof): M[a,b]+=1
    res=dict(tag=tag,n=len(rows),channels=cin,
        per_class=dict(Counter(CLASSES[i] for i in y)),
        oof_balanced_accuracy=round(T.bal_acc(y,oof),4),oof_macro_f1=round(T.macro_f1(y,oof),4),
        oof_accuracy=round(float((oof==y).mean()),4),confusion=M.tolist(),
        per_class_recall={CLASSES[c]:(int(M[c,c]),int(M[c].sum())) for c in range(3)},folds=fr)
    print(f"  OOF: bal_acc {res['oof_balanced_accuracy']:.4f}  macroF1 {res['oof_macro_f1']:.4f}  "
          f"acc {res['oof_accuracy']:.4f}")
    print(f"  confusion {M.tolist()}   per-class recall {res['per_class_recall']}")
    return res

if __name__=="__main__":
    spec=json.loads((ROOT/"manifests"/"r1_representation_v1.json").read_text())
    print(f"device {T.DEV} | protocol identical to the R0 capacity run")
    out=dict(device=T.DEV,seed=SEED,
        representation_spec_sha256=hashlib.sha256(
            (ROOT/"manifests"/"r1_representation_v1.json").read_bytes()).hexdigest(),
        trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_protocol_sha256=hashlib.sha256(
            (ROOT/"src/imagefirst/train_capacity.py").read_bytes()).hexdigest(),
        r1={})
    out["r1"]["A"]=evaluate(spec["subjects"]["R1V"],"TARGET A on R1-V (lateral ventricles)")
    out["r1"]["B"]=evaluate(spec["subjects"]["R1H"],"TARGET B on R1-H (left hippocampus)")
    (ROOT/"results"/"capacity_r1.json").write_text(json.dumps(out,indent=2))
    print("\nwritten results/capacity_r1.json")
