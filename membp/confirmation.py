"""Independent, frozen-model replication. No checkpoint selection uses this split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .data import circuit_for, split_data
from .native import Decoder
from .report import comparison, wilson
from .study import policies_from, metrics, save_json


def run(config, root, design, reference_python):
    root=Path(root)
    frozen=json.loads((root/"freeze.json").read_text())
    if frozen["config_sha256"]!=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest() or frozen["policies_sha256"]!=hashlib.sha256((root/"policies.json").read_bytes()).hexdigest():
        raise ValueError("Run configuration or policies differ from the freeze")
    if design["seed"] in config["seeds"].values():
        raise ValueError("Confirmation requires a different seed")
    cfg={**config, "seeds":{**config["seeds"],"confirmation":design["seed"]},
         "shots":{**config["shots"],"confirmation":design["shots"]}}
    save_json(root/"confirmation_config.json",cfg)
    circuit=circuit_for(config)
    det,obs=circuit.compile_detector_sampler(seed=design["seed"]).sample(design["shots"],separate_observables=True)
    labels=obs[:,0].astype(np.uint8)
    save_json(root/"confirmation_design.json",{**design,
              "freeze_sha256":hashlib.sha256((root/"freeze.json").read_bytes()).hexdigest(),
              "sha256_unpacked_bytes":hashlib.sha256(det.tobytes()+labels.tobytes()).hexdigest()})
    np.savez_compressed(root/"data/confirmation.npz",packed=np.packbits(det,axis=1,bitorder="little"),y=labels)
    del det,obs
    ref=frozen["relay"]
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1"}
    subprocess.run([reference_python,"-m","membp.relay_reference","--config",str(root/"confirmation_config.json"),
                    "--out",str(root),"--splits","confirmation","--models",ref],env=env,check=True)
    x,y=split_data(root/"data","confirmation")
    decoder=Decoder.from_directory(root/"data",config)
    policies=policies_from(root)
    key=frozen["primary_family"]
    ids={key:frozen["primary"],**{b:frozen["families"][b] for b in ("fixed","time")},
         **{"train_"+n:i for n,i in frozen["learning_curve"].items()}}
    unique={i:decoder.run(x,policies[i]) for i in set(ids.values())}
    out={k:unique[i] for k,i in ids.items()}
    out[ref]=np.load(root/"relay"/f"{ref}_confirmation.npz")["out"]
    np.savez_compressed(root/"confirmation_predictions.npz",**out)
    rows=[]
    for name,a in out.items():
        m=metrics(a,y)
        low,high=wilson(m["fail"],len(y))
        rows.append(dict(model=name,**m,failure_pct=100*m["fail"]/len(y),lower95_pct=100*low,upper95_pct=100*high))
    pd.DataFrame(rows).to_csv(root/"confirmation_metrics.csv",index=False)
    diffs=[dict(primary=key,baseline=k,**comparison(out[key],v,y)) for k,v in out.items() if k!=key]
    pd.DataFrame(diffs).to_csv(root/"confirmation_paired.csv",index=False)
    print("Completed independent replication:",len(y),"shots",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="pilot.json"); p.add_argument("--out",default="results")
    p.add_argument("--design",default="confirmation.json")
    p.add_argument("--reference-python",default=sys.executable)
    args=p.parse_args()
    run(json.loads(Path(args.config).read_text()),args.out,json.loads(Path(args.design).read_text()),args.reference_python)
