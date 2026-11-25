"""Readable single-shot decoder used as an independent oracle for the C++ kernel."""
from collections import deque
import numpy as np


def decode_one(H, prior, action, syndrome, policy, config, trace=False):
    H=np.asarray(H.toarray() if hasattr(H,"toarray") else H,dtype=np.uint8)
    prior=np.asarray(prior,float)
    p=np.log((1-prior)/prior)
    cap=config["llr_clip"]; lo,hi=config["gamma_bounds"]
    scale=max(np.abs(p).mean(),1e-8)
    syndrome=np.asarray(syndrome,dtype=np.uint8)
    neighbors=[np.flatnonzero(row) for row in H]
    checks=[np.flatnonzero(col) for col in H.T]
    mu=np.zeros_like(H,dtype=float)
    nu=H*p
    old=p.copy()
    delta=np.zeros(len(p))
    bits=(old<=0).astype(np.uint8)
    hist=deque([old.copy()],maxlen=6)
    flips=deque(maxlen=6)
    gamma=np.full(len(p),policy.initial)
    w=np.asarray(policy.weights)
    history=[]
    for t in range(1,config["max_iter"]+1):
        for a,nb in enumerate(neighbors):
            for i in nb:
                z=nu[a,nb[nb!=i]]
                negative=int(syndrome[a])^int(np.signbit(z).sum()%2)
                mu[a,i]=(-1 if negative else 1)*(min(np.abs(z)) if len(z) else 1e100)
        residual=syndrome^((H@bits)%2)
        B=p+mu.sum(axis=0);D=old-p
        clip=lambda v:np.clip(v/scale,-3.,3.)
        u=np.array([residual[ch].mean() if len(ch) else 0 for ch in checks])
        cols=[clip(B),clip(D),clip(delta),u]
        if len(w)==9:
            zero=np.zeros_like(D)
            np.divide(-B,D,where=np.abs(D)>1e-8,out=zero)
            cols += [np.clip(zero,lo,hi),clip((1-2*bits.astype(float))*p),
                     clip(abs(old)),clip(np.mean(hist,axis=0)),
                     np.mean(flips,axis=0) if flips else np.zeros(len(p))]
        base=gamma if policy.family.endswith("_additive") else policy.initial
        target=base+policy.bias+(np.stack(cols,axis=1)@w if len(w) else 0.)
        gamma=(1-policy.eta)*gamma+policy.eta*np.clip(target,lo,hi)
        bias=(1-gamma)*p+gamma*old
        new=np.clip(bias+mu.sum(axis=0),-cap,cap)
        for i,ch in enumerate(checks):
            for a in ch:
                nu[a,i]=np.clip(bias[i]+mu[ch[ch!=a],i].sum(),-cap,cap)
        newbits=(new<=0).astype(np.uint8)
        flips.append(bits!=newbits);hist.append(new.copy());delta=new-old;old=new;bits=newbits
        valid=np.array_equal((H@bits)%2,syndrome)
        if trace: history.append(dict(gamma=gamma.copy(),posterior=new.copy(),bits=bits.copy(),valid=valid))
        if valid or t==config["max_iter"]:
            logical = np.bitwise_xor.reduce(np.asarray(action, dtype=np.uint32),
                                            where=bits.astype(bool), initial=np.uint32(0))
            return np.array([int(valid), int(logical), t]), bits, history
