"""Reproducible gradient-free empirical risk minimization for shared policies."""
import numpy as np
from .native import Policy


def candidates(config):
    policies = [Policy("plain","bp",0.)]
    lo,hi = config["gamma_bounds"]
    rng = np.random.default_rng(config["seeds"]["search"])
    def add(family, start, target, eta, weights=()):
        start=float(np.clip(start,lo,hi))
        idx=len(policies)
        policies.append(Policy(f"{family}-{idx:04d}",family,start,float(target)-start,
                               float(eta),tuple(map(float,weights))))
    for x in (-.5,-.25,-.1,0,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.6,.7,.8,.9):
        add("fixed",x,x,1.)
    for start in (-.2,.15,.35,.65,.9):
        for target in (-.25,0,.25,.55,.85):
            for eta in (.08,.35):
                add("time",start,target,eta)
    # Each nested window uses this same bank. Its random directions do not use labels.
    # Positive/negative local residual feedback and signed memory are both feasible.
    for k in (4,9):
        for smooth in (False,True):
            family = ("local4" if k==4 else "local9")+("_feedback" if smooth else "_instant")
            for i in range(int(config.get("candidates_per_family",96))):
                w=np.zeros(k)
                if i<24:
                    start=.35
                    target=(.05,.25,.45,.65)[i//6]
                    w[3]=(-.8,-.35,.2,.5,.9,1.4)[i%6]
                    eta=(.25,.55,.8)[i%3] if smooth else 1.
                    if k==9:
                        w[4]=(.15,.6,-.3)[i%3]
                elif i<36:
                    start=.35; target=.2+.15*((i//3)%3)
                    w[0]=(-.12,.12,.30)[i%3]
                    w[3]=(.4,.8,1.2)[(i//3)%3]
                    eta=.45 if smooth else 1.
                    if k==9:
                        w[4]=(.25,-.25,.55)[i%3]
                        w[8]=(-.25,.25,.55)[(i//3)%3]
                else:
                    start=rng.uniform(-.15,.85); target=rng.uniform(-.25,.8)
                    eta=rng.uniform(.12,.9) if smooth else 1.
                    w[:4]=rng.normal(0,[.24,.26,.22,.65]); w[3]+=.45
                    if k==9:
                        w[4:]=rng.normal(0,[.4,.21,.18,.2,.48])
                add(family,start,target,eta,w)
    return policies


def loss(out,y):
    return (out[:,0]==0)|(out[:,1]!=y)


def best(allowed, failures, iters):
    allowed=np.asarray(allowed)
    return int(allowed[np.lexsort((allowed,iters[allowed],failures[allowed]))[0]])


def allocate_sizes(config):
    sizes=sorted(set(int(v) for v in config["train_sizes"]))
    if not sizes or sizes[0]<=0 or sizes[-1]!=config["shots"]["train"]:
        raise ValueError("Train sizes must be positive and end at the full training size")
    return sizes
