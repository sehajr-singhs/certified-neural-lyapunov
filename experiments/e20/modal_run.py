"""E20: run run_cct.one(bus) on Modal, one CPU container per (job, bus), because Kaggle's 5-session cap was full.
usage: modal run experiments/e20/modal_run.py --jobs full,full_xd2 [--buses 1,2] [--nobis 0]
Appends each finished record to results/e20/cct_{job}.jsonl locally (same format as the Kaggle/local runner)."""
import json, os
import modal

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = ["experiments/e20/build.py", "experiments/e20/sim.py", "experiments/e20/run_cct.py",
         "experiments/e18/data/case39.m", "results/e16/cct_bus.json", "src/data.py",
         "upstream/IEEE_39bus_Kron.mat", "upstream/Sol_lossy_std_0221.mat"]
image = modal.Image.debian_slim(python_version="3.12").pip_install("andes==2.0.0")
for f in FILES:
    image = image.add_local_file(os.path.join(ROOT, f), f"/root/w/{f}")
app = modal.App("cnl-e20-andes", image=image)


@app.function(cpu=1.0, memory=2048, timeout=6 * 3600)
def run_bus(job: str, bus: int, nobis: str = "0"):
    import sys
    os.environ.update(E20_JOB=job, E20_NUMBA="0", E20_NOBIS=nobis)
    sys.path.insert(0, "/root/w/experiments/e20")
    import run_cct
    return run_cct.one(bus)


@app.local_entrypoint()
def main(jobs: str = "full", buses: str = "", nobis: str = "0"):
    rows = json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))["rows"]
    bl = [int(b) for b in buses.split(",")] if buses else [r["bus"] for r in rows]
    args = [(j, b, nobis) for j in jobs.split(",") for b in bl]
    out = os.path.join(ROOT, "results", "e20")
    for rec in run_bus.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(rec, Exception):
            print("ERROR", repr(rec), flush=True); continue
        with open(os.path.join(out, f"cct_{rec['job']}.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print("REC", rec["job"], rec["bus"], rec.get("andes_cct_s"), rec["wall_s"], flush=True)
