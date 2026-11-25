"""Explicit parameterization of a shared, closed-loop memory controller."""
import ctypes as ct
from dataclasses import dataclass, asdict
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import sparse

FEATURES = ("B", "D", "delta", "unsatisfied", "zero", "flip_cost", "abs_post", "mean6", "flips6")


@dataclass(frozen=True)
class Policy:
    name: str
    family: str
    initial: float
    bias: float = 0.
    eta: float = 1.
    weights: tuple = ()

    def config(self):
        return asdict(self)


def library():
    src = Path(__file__).with_name("kernel.cpp")
    compiler = os.environ.get("CXX","g++")
    flags = ["-O3","-std=c++17","-shared","-fPIC","-fopenmp","-ffp-contract=off"]
    key = hashlib.sha256(src.read_bytes()+str((compiler,flags)).encode()).hexdigest()[:16]
    dest = Path(tempfile.gettempdir())/f"membp-{os.getuid()}-{key}.so"
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=dest.parent,suffix=".so") as tmp:
            subprocess.run([compiler,*flags,str(src),"-o",tmp.name],check=True)
            # An atomic replacement permits concurrent first imports.
            with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as ready:
                ready.write(Path(tmp.name).read_bytes())
            os.replace(ready.name,dest)
    lib = ct.CDLL(str(dest))
    ip = np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    bp = np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    fp = np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    lib.decode_batch.argtypes = [ct.c_int]*7+[ip]*5+[fp,np.ctypeslib.ndpointer(np.uint32,flags="C_CONTIGUOUS"),bp,fp]+[ct.c_double]*4+[ip]
    lib.decode_batch.restype = None
    return lib


class Decoder:
    def __init__(self, H, prior, action, config):
        h = sparse.csr_matrix(H).copy()
        h.sort_indices()
        if np.any(h.data!=1) or np.any(np.diff(h.indptr)==0):
            raise ValueError("Checks require nonempty binary incidence rows")
        p = np.asarray(prior, dtype=np.float64)
        if h.shape[1]!=len(p) or len(action)!=len(p) or np.any((p<=0)|(p>=1)):
            raise ValueError("Malformed graph probabilities")
        self.prior = np.ascontiguousarray(np.log((1-p)/p))
        self.scale = max(float(np.mean(np.abs(self.prior))),1e-8)
        action = np.asarray(action)
        numeric = np.issubdtype(action.dtype, np.number) or action.dtype == np.bool_
        if (not numeric or action.ndim != 1 or np.iscomplexobj(action)
                or not np.all(np.isfinite(action)) or np.any(action < 0)
                or np.any(action > 0x7fffffff) or np.any(action != np.floor(action))):
            raise ValueError("Expected one bit mask of up to 31 observables per fault")
        self.action = np.ascontiguousarray(action,dtype=np.uint32)
        rowptr = h.indptr
        check = np.repeat(np.arange(h.shape[0]),np.diff(rowptr))
        var = h.indices
        edges = np.argsort(var,kind="stable")
        colptr = np.r_[0,np.cumsum(np.bincount(var,minlength=h.shape[1]))]
        self.indices = [np.ascontiguousarray(a,dtype=np.int32) for a in
                        (rowptr,var,colptr,edges,check)]
        self.m,self.n = h.shape
        self.config = config
        self.lib = library()

    @classmethod
    def from_directory(cls, path, config):
        path=Path(path)
        h=sparse.load_npz(path/"checks.npz")
        with np.load(path/"graph.npz") as a:
            return cls(h,a["prior"],a["action"],config)

    def run(self, syndromes, policy):
        x=np.ascontiguousarray(syndromes,dtype=np.uint8)
        if x.ndim!=2 or x.shape[1]!=self.m or np.any(x>1):
            raise ValueError("Expected an array of binary syndromes")
        lo,hi=self.config["gamma_bounds"]
        budget,threads=int(self.config["max_iter"]),int(self.config["threads"])
        if not (budget>0 and threads>0 and lo<=policy.initial<=hi and 0<policy.eta<=1):
            raise ValueError("Invalid iteration budget, threads or controller bounds")
        if len(policy.weights) not in (0,4,9):
            raise ValueError("Supported feature dimensions are 0, 4, 9")
        params=np.array([policy.initial,policy.bias,policy.eta,*policy.weights],dtype=np.float64)
        out=np.empty((len(x),3),np.int32)
        self.lib.decode_batch(self.m,self.n,len(x),budget,threads,len(policy.weights),
                              int(policy.family.endswith("_additive")),
                              *self.indices,self.prior,self.action,x,params,lo,hi,
                              self.config["llr_clip"],self.scale,out)
        return out
