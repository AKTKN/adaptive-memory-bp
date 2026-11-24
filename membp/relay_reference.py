"""Run the upstream Rust implementation. Can use a separate Python installation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import importlib.metadata

import numpy as np
from scipy import sparse

RECIPES = {"relay1_80":(80,60,1), "relay1_20":(20,20,1), "relay5_20":(20,20,5)}


def worker(task):
    from relay_bp.bp import RelayDecoderF64
    path, name, split, start, end, config = task
    path = Path(path)
    H = sparse.load_npz(path/"data/checks.npz")
    with np.load(path/"data/graph.npz") as g, np.load(path/"data"/(split+".npz")) as data:
        A, p, selected = g["action"], g["prior"], g["selected"]
        syndromes = np.ascontiguousarray(np.unpackbits(data["packed"][start:end],axis=1, bitorder="little")[:,selected])
    pre, leg, wanted = RECIPES[name]
    budget = int(config["max_iter"])
    pre = min(pre,budget)
    blocks = (budget-pre)//leg
    # Fixed shard boundaries make results independent of the number of workers.
    seed = config["seeds"][split]+start
    dec = RelayDecoderF64(check_matrix=H, error_priors=p, alpha=1.0, gamma0=0.35,
                          max_data_value=config["llr_clip"], pre_iter=pre, num_sets=blocks, set_max_iter=leg,
                          gamma_dist_interval=(-0.254,0.985), stop_nconv=wanted, seed=seed)
    ans = np.zeros((len(syndromes),3),np.int32)
    for k,syndrome in enumerate(syndromes):
        res=dec.decode_detailed(syndrome)
        x=res.decoding
        actual = np.array_equal(np.asarray(H@x).ravel()%2,syndrome)
        if bool(res.success)!=actual or res.iterations>budget:
            raise RuntimeError("Upstream correction or iteration count failed verification")
        ans[k] = (res.success,int(A@x)%2,res.iterations)
    return start,ans


def run(config, root, names, splits):
    root=Path(root)
    (root/"relay").mkdir(exist_ok=True)
    for name in names:
        for split in splits:
            n=config["shots"][split]
            data=np.empty((n,3),np.int32)
            tasks=[(str(root),name,split,i,min(i+256,n),config) for i in range(0,n,256)]
            with ProcessPoolExecutor(max_workers=config["threads"], mp_context=mp.get_context("spawn")) as pool:
                for i,values in pool.map(worker,tasks):
                    data[i:i+len(values)]=values
            np.savez_compressed(root/"relay"/f"{name}_{split}.npz",out=data)
            print(name,split,n,flush=True)
    (root/"relay/version.json").write_text(json.dumps(
        {"relay-bp":importlib.metadata.version("relay-bp"),"numpy":np.__version__,
         "recipes":RECIPES,"reference_gamma":0.35,"reference_interval":[-0.254,0.985],
         "alpha":1.0,"shard_size":256},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="pilot.json")
    p.add_argument("--out",default="results")
    p.add_argument("--splits",nargs="+",default=["validation","test"])
    p.add_argument("--models",nargs="+",choices=RECIPES,default=list(RECIPES))
    a=p.parse_args()
    run(json.loads(Path(a.config).read_text()),a.out,a.models,a.splits)
