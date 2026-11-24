"""Paired matched-shot comparisons, Wilson intervals, and learning curves."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binomtest, norm

from .data import split_data
from .search import loss


def wilson(k,n,z=1.959963984540054):
    p=k/n
    den=1+z*z/n
    middle=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,middle-half), min(1,middle+half)


def paired_bounds(harm, rescue, n):
    """Invert the multinomial constrained score for two paired proportions."""
    diff=(harm-rescue)/n
    def score(delta):
        if delta==diff:
            return 0.
        # q is the total probability of a discordant pair under delta=p_A-p_B.
        u=harm+rescue+(harm-rescue)*delta
        constant=(harm-rescue)*delta-(n-harm-rescue)*delta**2
        q=(u+np.sqrt(max(0,u*u-4*n*constant)))/(2*n)
        q=np.clip(q,abs(delta),1.)
        return (diff-delta)/np.sqrt(max(1e-30,(q-delta**2)/n))
    def left(z):
        if diff<=-1+1e-12 or score(-1+1e-12)<=z: return -1.
        return brentq(lambda d: score(d)-z,-1+1e-12,diff)
    def right(z):
        if diff>=1-1e-12 or score(1-1e-12)>=-z: return 1.
        return brentq(lambda d: score(d)+z,diff,1-1e-12)
    return left(norm.ppf(.975)),right(norm.ppf(.975)),right(norm.ppf(.95))


def comparison(a,b,y):
    ea,eb=loss(a,y),loss(b,y)
    harm=int((ea&~eb).sum()); rescue=int((~ea&eb).sum())
    lo,hi,up=paired_bounds(harm,rescue,len(y))
    di=a[:,2].astype(float)-b[:,2]
    mid=di.mean(); half=norm.ppf(.975)*di.std(ddof=1)/np.sqrt(len(y)) if len(y)>1 else 0.
    return dict(harm=harm,rescue=rescue,delta_pp=100*(harm-rescue)/len(y),
                lo95_pp=100*lo,hi95_pp=100*hi,upper1s95_pp=100*up,
                mcnemar_p=(binomtest(harm,harm+rescue,p=.5).pvalue if harm+rescue else 1.),
                delta_iterations=mid,iter_lo95=mid-half,iter_hi95=mid+half)


def report(config,root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(root)
    freeze=json.loads((root/"freeze.json").read_text())
    primary=freeze["primary_family"]
    x,y=split_data(root/"data","test")
    del x
    met=pd.read_csv(root/"test_metrics.csv")
    intervals=np.array([wilson(row.fail,row.n) for row in met.itertuples()])
    met["failure_pct"]=100*met.fail/met.n
    met["logical_wrong_and_valid_pct"]=100*met.wrong_valid/met.n
    met["unconverged_pct"]=100*met.unconverged/met.n
    met["lower95_pct"],met["upper95_pct"]=100*intervals.T
    met.to_csv(root/"test_metrics.csv",index=False)
    with np.load(root/"test_predictions.npz") as pred:
        diffs=[dict(primary=primary,baseline=k,**comparison(pred[primary],pred[k],y))
               for k in pred.files if k!=primary]
    pd.DataFrame(diffs).to_csv(root/"paired.csv",index=False)
    curve=pd.read_csv(root/"validation_curve.csv")
    rows=[]
    for (family,n),grp in curve.groupby(["family","n_train"]):
        rates=100*grp.fail/grp.n_validation
        q=np.quantile(rates,[.25,.5,.75])
        rows.append(dict(family=family,train_shots=n,mean_val_pct=rates.mean(),q25_pct=q[0],
                         median_pct=q[1],q75_pct=q[2],rep0_val_pct=rates[grp.rep==0].iloc[0],
                         distinct_policies=grp.policy.nunique()))
    cs=pd.DataFrame(rows)
    cs.to_csv(root/"learning_curve.csv",index=False)
    fig,ax=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    grp=cs[cs.family==primary].sort_values("train_shots")
    n=grp.train_shots.to_numpy()
    ax[0].plot(n,grp.mean_val_pct,"o-",label="Validation (mean over subsets)",color="#176282")
    ax[0].fill_between(n,grp.q25_pct,grp.q75_pct,alpha=.2,color="#176282",label="Subset interquartile range")
    ax[0].plot(n,[met.loc[met.model=="train_"+str(i),"failure_pct"].iloc[0] for i in n],
               "s--",color="#a55424",label="Test (designated nested run)")
    if (root/"confirmation_metrics.csv").exists():
        confirm=pd.read_csv(root/"confirmation_metrics.csv").set_index("model")
        ax[0].plot(n,[confirm.at["train_"+str(i),"failure_pct"] for i in n],
                   "^-.",color="#287853",label="Independent replication")
    ax[0].axhline(met.loc[met.model==freeze["relay"],"failure_pct"].iloc[0],color="#777",
                  ls=":",label="Selected Relay-BP (test)")
    ax[0].set_xscale("log",base=2)
    ax[0].set_xticks(n,labels=[f"{i:,}" for i in n],rotation=20)
    ax[0].set(xlabel="Training shots",ylabel="Decoder failure (%)")
    ax[0].legend(fontsize=7)
    names=["bp","fixed","time","local4_instant","local4_feedback","local9_instant","local9_feedback","relay1_80","relay1_20","relay5_20"]
    mm=met.set_index("model").loc[names].iloc[::-1]
    ax[1].barh(mm.index,mm.logical_wrong_and_valid_pct,color="#176282",label="Wrong logical, valid syndrome")
    ax[1].barh(mm.index,mm.unconverged_pct,left=mm.logical_wrong_and_valid_pct,
               color="#dc9851",label="No valid correction")
    ax[1].set_xlabel("Test shots (%)")
    ax[1].legend(fontsize=7,loc="lower right")
    fig.savefig(root/"pilot.png",dpi=160)
    plt.close(fig)
