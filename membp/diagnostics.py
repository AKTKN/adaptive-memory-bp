"""Secondary diagnostics on frozen policies, never used to select a model."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .data import split_data
from .native import Decoder, FEATURES
from .report import comparison
from .study import metrics, policies_from, RELAYS


def run(config,root,ref_python,extra_relays=True):
    root=Path(root)
    freeze=json.loads((root/"freeze.json").read_text())
    p=policies_from(root)[freeze["primary"]]
    d=Decoder.from_directory(root/"data",config)
    x,y=split_data(root/"data","validation")
    base=d.run(x,p)
    ab=[]
    for idx,feat in enumerate(FEATURES[:len(p.weights)]):
        w=list(p.weights);w[idx]=0.
        a=d.run(x,replace(p,weights=w))
        ab.append(dict(removed=feat,**metrics(a,y),**comparison(a,base,y)))
    pd.DataFrame(ab).to_csv(root/"feature_ablation_validation.csv",index=False)
    if extra_relays:
        other=[r for r in RELAYS if r!=freeze["relay"]]
        subprocess.run([ref_python,"-m","membp.relay_reference","--out",str(root),"--config",str(root/"confirmation_config.json"),
                        "--splits","confirmation","--models",*other],check=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
        x,y=split_data(root/"data","confirmation")
        with np.load(root/"confirmation_predictions.npz") as f:
            primary=f[freeze["primary_family"]]
        rows=[]
        for r in other:
            a=np.load(root/"relay"/(r+"_confirmation.npz"))["out"]
            rows.append(dict(relay_model=r,**metrics(a,y),**comparison(primary,a,y)))
        pd.DataFrame(rows).to_csv(root/"secondary_relay_confirmation.csv",index=False)
    rows=[]
    for split in ("test","confirmation"):
        if not (root/(split+"_predictions.npz")).exists(): continue
        _,y=split_data(root/"data",split)
        bundles=[root/(split+"_predictions.npz"),root/("additive_"+split+"_predictions.npz")]
        if split=="confirmation" and extra_relays:
            bundles += [root/"relay"/(r+"_confirmation.npz") for r in other]
        for file in bundles:
            if not file.exists(): continue
            with np.load(file) as f:
                for key in f.files:
                    if key.startswith("train_"): continue
                    name=file.stem.replace("_confirmation","") if key=="out" else key
                    a=f[key]; valid=a[:,0].astype(bool);wrong=a[:,1]!=y
                    rows.append(dict(split=split,model=name,n=len(y),nonconverged=int((~valid).sum()),
                                     valid_wrong=int((valid & wrong).sum()),
                                     conditional_ler_pct=100*wrong[valid].mean() if valid.any() else np.nan,
                                     observable_mismatch_all_pct=100*wrong.mean()))
    pd.DataFrame(rows).to_csv(root/"outcome_breakdown.csv",index=False)
    from .report import report
    report(config,root)



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="pilot.json");p.add_argument("--out",default="results")
    p.add_argument("--reference-python",default=sys.executable)
    a=p.parse_args()
    run(json.loads(Path(a.config).read_text()),a.out,a.reference_python)
