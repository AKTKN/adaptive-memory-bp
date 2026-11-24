"""CLI stages: data -> train -> validate/freeze -> independent test -> report."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .data import prepare, split_data
from .native import Decoder, Policy
from .search import candidates, loss, best, allocate_sizes

FAMILIES=("bp","fixed","time","local4_instant","local4_feedback","local9_instant","local9_feedback")
RELAYS=("relay1_80","relay1_20","relay5_20")


def save_json(file, value):
    Path(file).write_text(json.dumps(value,indent=2)+"\n")


def train(config, root):
    root=Path(root)
    policies=candidates(config)
    sizes=allocate_sizes(config)
    x,y=split_data(root/"data","train")
    decoder=Decoder.from_directory(root/"data",config)
    errors=np.empty((len(policies),len(y)),np.bool_)
    steps=np.empty((len(policies),len(y)),np.uint32)
    # identical records can share inference, while preserving every shot and its weight
    u,inv=np.unique(np.packbits(x,axis=1,bitorder="little"),axis=0,return_inverse=True)
    u=np.unpackbits(u,axis=1,bitorder="little")[:,:x.shape[1]]
    start=time.perf_counter()
    for i,p in enumerate(policies):
        out=decoder.run(u,p)[inv]
        errors[i]=loss(out,y)
        steps[i]=out[:,2]
        if (i+1)%40==0:
            print(f"train policies {i+1}/{len(policies)} ({time.perf_counter()-start:.1f}s)",flush=True)
    save_json(root/"policies.json",[p.config() for p in policies])
    families=np.array([p.family for p in policies])
    unique_ids=np.arange(len(policies))
    groups={name:unique_ids[families==name] for name in FAMILIES}
    groups["adaptive"] = unique_ids[np.char.startswith(families.astype(str),"local")]
    groups["adaptive_feedback"] = unique_ids[np.char.endswith(families.astype(str),"_feedback")]
    rows=[]
    rng=np.random.default_rng(config["seeds"]["search"]+1009)
    # permutation 0 is the designated training run. The others measure sample sensitivity.
    for rep in range(config.get("resamplings",12)):
        perm=np.arange(len(y)) if rep==0 else rng.permutation(len(y))
        for n in sizes:
            sel=perm[:n]
            bad=errors[:,sel].sum(axis=1)
            iterations=steps[:,sel].sum(axis=1)
            for family,allowed in groups.items():
                idx=best(allowed,bad,iterations)
                rows.append(dict(rep=rep,n=n,family=family,policy=idx,
                                 train_fail=int(bad[idx]),train_mean_iter=iterations[idx]/n))
    pd.DataFrame(rows).to_csv(root/"train_selections.csv",index=False)
    pd.DataFrame({"policy":unique_ids,"family":families,"n":len(y),
                  "fail":errors.sum(axis=1),"iterations":steps.sum(axis=1)}).to_csv(root/"train_bank.csv",index=False)
    print(f"trained {len(policies)} policies on {len(y)} shots ({len(u)} unique syndromes)",flush=True)


def policies_from(root):
    return [Policy(**row) for row in json.loads((Path(root)/"policies.json").read_text())]


def metrics(out,y):
    valid=out[:,0].astype(bool)
    wrong=out[:,1]!=y
    return dict(n=len(y),fail=int(loss(out,y).sum()),unconverged=int((~valid).sum()),
                wrong_valid=int((valid&wrong).sum()),
                mean_iter=float(out[:,2].mean()),p95_iter=int(np.quantile(out[:,2],.95,method="higher")),
                p99_iter=int(np.quantile(out[:,2],.99,method="higher")),
                success_le_5=int((valid&(~wrong)&(out[:,2]<=5)).sum()))


def validate(config,root):
    root=Path(root)
    models=policies_from(root)
    sel=pd.read_csv(root/"train_selections.csv")
    x,y=split_data(root/"data","validation")
    dec=Decoder.from_directory(root/"data",config)
    values=[]
    for i in sorted(sel.policy.unique()):
        values.append(dict(policy=i,**metrics(dec.run(x,models[i]),y)))
    val=pd.DataFrame(values)
    val.to_csv(root/"validation_policies.csv",index=False)
    curve=sel.merge(val,on="policy",suffixes=("_train","_validation"))
    curve.to_csv(root/"validation_curve.csv",index=False)
    n=max(config["train_sizes"])
    final=curve[(curve.rep==0)&(curve.n_train==n)&curve.family.isin(FAMILIES)].copy()
    final=final.sort_values(["fail","mean_iter","policy"])
    fixed={row.family:int(row.policy) for row in final.itertuples()}
    # Primary hypothesis requires a genuinely recurrent, local memory policy.
    winner=int(final[final.family.isin(("local4_feedback","local9_feedback"))].iloc[0].policy)
    relay_scores={}
    for name in RELAYS:
        a=np.load(root/"relay"/f"{name}_validation.npz")["out"]
        relay_scores[name]=metrics(a,y)
    rel=min(RELAYS,key=lambda r:(relay_scores[r]["fail"],relay_scores[r]["mean_iter"],r))
    # Freeze the prescribed full-data policy and the curve endpoints before accessing test.
    curve_models=sel[(sel.rep==0)&(sel.family==models[winner].family)]
    freeze={"primary":winner,"primary_family":models[winner].family,"families":fixed,
            "relay":rel,"relay_validation":relay_scores,"noninferiority_pp":config["noninferiority_pp"],
            "learning_curve":{str(int(r.n)):int(r.policy) for r in curve_models.itertuples()},
            "selections_sha256":hashlib.sha256((root/"train_selections.csv").read_bytes()).hexdigest(),
            "policies_sha256":hashlib.sha256((root/"policies.json").read_bytes()).hexdigest(),
            "config_sha256":hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()}
    save_json(root/"freeze.json",freeze)
    print("frozen",models[winner],rel,"validation failures",int(final[final.policy==winner].iloc[0].fail),flush=True)


def test(config,root):
    root=Path(root)
    selected=json.loads((root/"freeze.json").read_text())
    if selected["policies_sha256"]!=hashlib.sha256((root/"policies.json").read_bytes()).hexdigest() or selected["config_sha256"]!=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest():
        raise ValueError("Frozen policy bank or experimental configuration changed")
    x,y=split_data(root/"data","test")
    dec=Decoder.from_directory(root/"data",config)
    models=policies_from(root)
    ids={**selected["families"],**{"train_"+n:i for n,i in selected["learning_curve"].items()}}
    evaluated={i:dec.run(x,models[i]) for i in set(ids.values())}
    outputs={name:evaluated[i] for name,i in ids.items()}
    for r in RELAYS:
        outputs[r]=np.load(root/"relay"/f"{r}_test.npz")["out"]
    np.savez_compressed(root/"test_predictions.npz",**outputs)
    pd.DataFrame([dict(model=k,**metrics(a,y)) for k,a in outputs.items()]).to_csv(root/"test_metrics.csv",index=False)
    from .report import report
    report(config,root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("data","train","validate","test","report"))
    parser.add_argument("--out",default="results")
    parser.add_argument("--config",default="pilot.json")
    args=parser.parse_args()
    c=json.loads(Path(args.config).read_text())
    root=Path(args.out)
    if args.stage=="data":
        root.mkdir(parents=True,exist_ok=True)
        prepare(c,root/"data")
        save_json(root/"run_config.json",c)
    elif args.stage=="report":
        from .report import report
        report(c,root)
    else:
        globals()[args.stage](c,root)


if __name__=="__main__":
    main()
