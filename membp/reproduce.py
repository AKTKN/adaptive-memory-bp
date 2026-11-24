"""Run the complete pipeline from one Python call or from the command line."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from . import additive, confirmation
from .check_upstream import check
from .data import prepare
from .search import allocate_sizes
from .study import train,validate,test,save_json

PACKAGE=Path(__file__).resolve().parent.parent


def run(config, output, reference_python=sys.executable, *, additive_design=None,
        confirm_design=None, data_from=None):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use a new or empty experiment directory: {output}")
    allocate_sizes(config)
    if min(config["shots"][s] for s in ("train","validation","test"))<1 or config.get("resamplings",1)<1:
        raise ValueError("Each dataset and the number of resamplings must be positive")
    if int(config.get("candidates_per_family",96))<1:
        raise ValueError("Specify a positive number of candidates")
    output.mkdir(parents=True,exist_ok=True)
    ref=shutil.which(str(reference_python))
    # Preserve virtualenv executable paths instead of resolving their symlinks.
    if ref is None:
        raise ValueError(f"Reference Python executable not found: {reference_python}")
    ref=os.path.abspath(ref)
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","PYTHONPATH":str(PACKAGE)+os.pathsep+os.environ.get("PYTHONPATH","")}
    subprocess.run([ref,"-c","from relay_bp.bp import RelayDecoderF64"],check=True,env=env,cwd=PACKAGE)
    start=time.perf_counter()
    marks={}
    def elapsed(name):
        current=time.perf_counter()-start
        marks[name]=current-sum(marks.values())
    save_json(output/"run_config.json",config)
    if data_from is None:
        prepare(config,output/"data")
    else:
        src=Path(data_from).resolve(); previous=json.loads((src.parent/"run_config.json").read_text())
        for key in ("p","distance","rounds","basis","sector","shots"):
            if config[key]!=previous[key]: raise ValueError(f"Saved shots differ on {key}")
        if any(config["seeds"][k]!=previous["seeds"][k] for k in ("train","validation","test")):
            raise ValueError("Shot seeds differ")
        (output/"data").mkdir()
        for name in ("checks.npz","graph.npz","data.json","memory.stim","memory.dem","train.npz","validation.npz","test.npz"):
            shutil.copy2(src/name,output/"data"/name)
    elapsed("sampling")
    train(config,output)
    if additive_design is not None: additive.fit(config,output,additive_design)
    elapsed("training")
    def reference(which):
        subprocess.run([ref,"-m","membp.relay_reference","--config",str(output/"run_config.json"),
                        "--out",str(output),"--splits",which],check=True,cwd=PACKAGE,env=env)
    reference("validation")
    validate(config,output)
    elapsed("validation_and_freeze")
    reference("test")
    test(config,output)
    if additive_design is not None: additive.evaluate(config,output,"test")
    elapsed("test")
    check(config,output,min(2048,config["shots"]["train"]),ref)
    elapsed("reference_check")
    if confirm_design is not None:
        confirmation.run(config,output,confirm_design,ref)
        if additive_design is not None: additive.evaluate(config,output,"confirmation")
        elapsed("replication")
    from .diagnostics import run as diagnostics
    diagnostics(config,output,ref,extra_relays=confirm_design is not None)
    elapsed("diagnostics")
    save_json(output/"timing_seconds.json",marks)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="pilot.json");p.add_argument("--out",required=True)
    p.add_argument("--reference-python",default=os.environ.get("RELAY_PYTHON",sys.executable))
    p.add_argument("--data-from");p.add_argument("--additive-design",default=str(PACKAGE/"additive.json"))
    p.add_argument("--confirmation-design",default=str(PACKAGE/"confirmation.json"))
    p.add_argument("--skip-additive",action="store_true");p.add_argument("--skip-confirmation",action="store_true")
    a=p.parse_args()
    load=lambda p:json.loads(Path(p).read_text())
    run(load(a.config),a.out,a.reference_python,
        additive_design=None if a.skip_additive else load(a.additive_design),
        confirm_design=None if a.skip_confirmation else load(a.confirmation_design),data_from=a.data_from)


if __name__=="__main__": main()
