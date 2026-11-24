"""Direct additive-feedback secondary experiment with independent model selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import split_data
from .native import Decoder, Policy
from .report import comparison
from .search import best, loss, allocate_sizes
from .study import metrics, save_json


def bank(config,design):
    rng=np.random.default_rng(design["seed"])
    policies=[]
    for k in (4,9):
        family=f"local{k}_additive"
        for i in range(design["candidates_per_family"]):
            w=np.zeros(k)
            if i<32:
                start=(.05,.3,.55,.8)[(i//8)%4]
                intercept=(-.04,-.12)[(i//4)%2]
                w[3]=(-.2,.1,.35,.65)[i%4]
                if k==9: w[4]=(-.2,.15)[i%2]
            else:
                start=rng.uniform(-.25,.85);intercept=rng.uniform(-.15,.15)
                w[:4]=rng.normal(0,[.12,.14,.10,.26]);w[3]+=.15
                if k==9: w[4:]=rng.normal(0,[.23,.12,.09,.12,.25])
            start=float(np.clip(start,*config["gamma_bounds"]))
            policies.append(Policy(f"{family}-{i:03d}",family,start,intercept,1.,tuple(w)))
    return policies


def fit(config,root,design):
    root=Path(root); models=bank(config,design)
    x,y=split_data(root/"data","train")
    dec=Decoder.from_directory(root/"data",config)
    u,inv=np.unique(np.packbits(x,axis=1,bitorder="little"),axis=0,return_inverse=True)
    u=np.unpackbits(u,axis=1,bitorder="little")[:,:x.shape[1]]
    errors=np.empty((len(models),len(y)),np.bool_)
    steps=np.empty((len(models),len(y)),np.uint32)
    for i,p in enumerate(models):
        out=dec.run(u,p)[inv];errors[i]=loss(out,y);steps[i]=out[:,2]
    save_json(root/"additive_policies.json",[p.config() for p in models])
    families=np.array([p.family for p in models])
    sizes=allocate_sizes(config)
    rng=np.random.default_rng(config["seeds"]["search"]+1009)
    rows=[]
    for rep in range(design["resamplings"]):
        perm=np.arange(len(y)) if rep==0 else rng.permutation(len(y))
        for n in sizes:
            idx=perm[:n];bad=errors[:,idx].sum(1);iters=steps[:,idx].sum(1)
            for fam in sorted(set(families)):
                i=best(np.where(families==fam)[0],bad,iters)
                rows.append(dict(rep=rep,n=n,family=fam,policy=i,train_fail=int(bad[i])))
    sel=pd.DataFrame(rows)
    x,y=split_data(root/"data","validation")
    val=pd.DataFrame([dict(policy=i,**metrics(dec.run(x,models[i]),y))
                      for i in sorted(sel.policy.unique())])
    cv=sel.merge(val,on="policy",suffixes=("_train","_validation"))
    cv.to_csv(root/"additive_validation.csv",index=False)
    final=cv[(cv.rep==0)&(cv.n_train==sizes[-1])].sort_values(["fail","mean_iter","policy"])
    ids={r.family:int(r.policy) for r in final.itertuples()}
    primary=int(final.iloc[0].policy)
    freeze={"winner":primary,"family":models[primary].family,"families":ids,
            "config_sha256":hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            "policies_sha256":hashlib.sha256((root/"additive_policies.json").read_bytes()).hexdigest()}
    save_json(root/"additive_freeze.json",freeze)
    print("additive validation",final[["family","policy","fail","unconverged","wrong_valid"]].to_dict("records"),flush=True)


def evaluate(config,root,split):
    root=Path(root);lock=json.loads((root/"additive_freeze.json").read_text())
    if lock["config_sha256"]!=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest() or lock["policies_sha256"]!=hashlib.sha256((root/"additive_policies.json").read_bytes()).hexdigest():
        raise ValueError("Secondary experiment differs from its freeze")
    models=[Policy(**p) for p in json.loads((root/"additive_policies.json").read_text())]
    dec=Decoder.from_directory(root/"data",config)
    x,y=split_data(root/"data",split)
    out={f:dec.run(x,models[i]) for f,i in lock["families"].items()}
    np.savez_compressed(root/f"additive_{split}_predictions.npz",**out)
    pd.DataFrame([dict(model=k,**metrics(a,y)) for k,a in out.items()]).to_csv(root/f"additive_{split}.csv",index=False)
    main=json.loads((root/"freeze.json").read_text())
    with np.load(root/(split+"_predictions.npz")) as refs:
        names=(main["primary_family"],main["relay"],"fixed","time")
        rows=[dict(primary=lock["family"],baseline=name,**comparison(out[lock["family"]],refs[name],y)) for name in names]
    pd.DataFrame(rows).to_csv(root/f"additive_{split}_paired.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","test","confirmation"));p.add_argument("--config",default="pilot.json")
    p.add_argument("--design",default="additive.json");p.add_argument("--out",default="results")
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text())
    if a.stage=="fit": fit(cfg,a.out,json.loads(Path(a.design).read_text()))
    else: evaluate(cfg,a.out,a.stage)
