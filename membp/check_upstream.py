"""Compare our constant-memory kernel with the official single-leg decoder."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy import sparse


def reference(data,out,n,budget,cap):
    from relay_bp.bp import RelayDecoderF64
    root=Path(data)
    H=sparse.load_npz(root/"checks.npz")
    with np.load(root/"graph.npz") as g, np.load(root/"train.npz") as shots:
        prior,act=g["prior"],g["action"]
        x=np.unpackbits(shots["packed"][:n],axis=1,bitorder="little")[:,g["selected"]]
    res={}
    for gm in (0.,.35):
        dec=RelayDecoderF64(check_matrix=H,error_priors=prior,gamma0=gm,alpha=1.,
                            pre_iter=budget,num_sets=0,set_max_iter=1,stop_nconv=1,max_data_value=cap,seed=0)
        rows=[]
        for s in x:
            r=dec.decode_detailed(s)
            rows.append([r.success,int(act@r.decoding)%2,r.iterations])
        res[str(gm)]=rows
    np.savez(out,**res)


def check(config,root,n,reference_python):
    from .data import split_data
    from .native import Decoder,Policy
    path=Path(root)/"data"
    x,_=split_data(path,"train");x=x[:n]
    d=Decoder.from_directory(path,config)
    with tempfile.TemporaryDirectory() as tmp:
        dest=str(Path(tmp)/"official.npz")
        subprocess.run([reference_python,"-m","membp.check_upstream","--reference",
                        str(path),dest,str(len(x)),str(config["max_iter"]),str(config["llr_clip"])],
                       check=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
        mismatches={}
        with np.load(dest) as data:
            for gm in (0.,.35):
                p=Policy("check","fixed",gm)
                out=d.run(x,p)
                mismatches[str(gm)]=np.sum(out!=data[str(gm)],axis=0).tolist()
    result={"training_shots":len(x),"compared":["valid","predicted_observable","iterations"],
            "mismatches":mismatches}
    (Path(root)/"upstream_parity.json").write_text(json.dumps(result,indent=2)+"\n")
    # Report discrepancies even when ported to another hardware / upstream version.
    print(result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",nargs=5);p.add_argument("--reference-python",default=sys.executable)
    p.add_argument("--out",default="results");p.add_argument("--config",default="pilot.json")
    p.add_argument("--shots",type=int,default=2048)
    a=p.parse_args()
    if a.reference:
        dr,out,n,t,cap=a.reference
        reference(dr,out,int(n),int(t),float(cap))
    else:
        check(json.loads(Path(a.config).read_text()),a.out,a.shots,a.reference_python)
