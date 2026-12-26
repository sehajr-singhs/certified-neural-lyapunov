"""Package an E20 job as a self-contained Kaggle script kernel (code + data embedded as base64 tar, andes from pip).
usage: python kaggle_pack.py NAME JOB [BUSES] [extra ENV=VAL ...]
Stages into C:/Users/sehaj/kaggle-stage/cnl-e20/k_NAME (outside the repo)."""
import base64, io, json, os, sys, tarfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
STAGE = os.path.join(os.path.expanduser("~"), "kaggle-stage", "cnl-e20")
FILES = ["experiments/e20/build.py", "experiments/e20/sim.py", "experiments/e20/run_cct.py",
         "experiments/e18/data/case39.m", "results/e16/cct_bus.json", "src/data.py",
         "upstream/IEEE_39bus_Kron.mat", "upstream/Sol_lossy_std_0221.mat"]

name, job = sys.argv[1], sys.argv[2]
buses = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else ""
extra = dict(a.split("=", 1) for a in sys.argv[4:])
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for f in FILES:
        tf.add(os.path.join(ROOT, f), arcname="w/" + f)
blob = base64.b64encode(buf.getvalue()).decode()
env = dict(E20_JOB=job, E20_NUMBA="0", **extra)
if buses:
    env["E20_BUSES"] = buses
main = f'''import base64, io, os, subprocess, sys, tarfile, glob, shutil
BLOB = "{blob}"
os.makedirs("/kaggle/working/run", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall("/kaggle/working/run")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "andes==2.0.0"], check=True)
w = "/kaggle/working/run/w"
env = dict(os.environ, **{json.dumps(env)})
print("cpus", os.cpu_count(), flush=True)
p = subprocess.Popen([sys.executable, "-u", w + "/experiments/e20/run_cct.py"], cwd=w, env=env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if line.startswith("REC ") or line.startswith("DONE") or "rror" in line or "cpus" in line:
        print(line, end="", flush=True)
    for f in glob.glob(w + "/results/e20/*.jsonl"):
        shutil.copy(f, "/kaggle/working/")
p.wait()
for f in glob.glob(w + "/results/e20/*.jsonl"):
    shutil.copy(f, "/kaggle/working/")
print("exit", p.returncode, flush=True)
'''
d = os.path.join(STAGE, f"k_{name}"); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "main.py"), "w").write(main)
meta = {"id": f"sehajrsingh/cnl-e20-{name}", "title": f"cnl-e20-{name}", "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"))
print(d, len(main))
