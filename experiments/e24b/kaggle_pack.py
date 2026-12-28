"""Package E24b stages as a Kaggle script kernel (same scheme as experiments/e24/kaggle_pack.py): current code + data
embedded as a base64 tar over the cnl-e16-code dataset snapshot, andes 2.0.0 from pip, stages run one after another,
results/e24b/*.jsonl copied to /kaggle/working after every line.
usage: python kaggle_pack.py NAME 'SCRIPT=x.py|ENV=VAL;SCRIPT=y.py|ENV=VAL'   (one ';'-separated group per stage;
       SCRIPT is a file in experiments/e24b)
Stages into C:/Users/sehaj/kaggle-stage/cnl-e24b/k_NAME (outside the repo)."""
import base64, io, json, os, sys, tarfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
STAGE = os.path.join(os.path.expanduser("~"), "kaggle-stage", "cnl-e24b")
FILES = ["experiments/e20/build.py", "experiments/e20/sim.py", "experiments/e18/data/case39.m", "results/e16/cct_bus.json",
         "src/data.py", "upstream/IEEE_39bus_Kron.mat", "upstream/Sol_lossy_std_0221.mat",
         "results/e22/wa_k60_d0.5_w4_K.npy", "results/e22/cct_wa_k60_d0.5_w4.json",
         "results/e22/wr_k60d07_a0.2_K.npy", "results/e22/cct_wr_k60d07_a0.2.json",
         "results/e25/kn24_q0.02_K.npy", "results/e24b/cert_exit.json", "results/e24/cct_zero.jsonl",
         "experiments/e24b/cosim.py", "experiments/e24b/cosim_pmu.py", "experiments/e24b/run_pmu.py",
         "experiments/e24b/xd2_check.py", "experiments/e24b/run_dt.py"]

name, spec = sys.argv[1], sys.argv[2]
stages = [dict(kv.split("=", 1) for kv in grp.split("|")) for grp in spec.split(";")]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for f in FILES:
        tf.add(os.path.join(ROOT, f), arcname="w/" + f)
blob = base64.b64encode(buf.getvalue()).decode()
main = f'''import base64, io, os, subprocess, sys, tarfile, glob, shutil, json
os.makedirs("/kaggle/working/run", exist_ok=True)
src = glob.glob("/kaggle/input/**/cnl_e16.tgz", recursive=True)
if src:
    tarfile.open(src[0]).extractall("/kaggle/working/run")
BLOB = "{blob}"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall("/kaggle/working/run")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "andes==2.0.0"], check=True)
w = "/kaggle/working/run/w"
print("cpus", os.cpu_count(), flush=True)
STAGES = {json.dumps(stages)}
for st in STAGES:
    st = dict(st); script = st.pop("SCRIPT")
    env = dict(os.environ, E20_NUMBA="0", **st)
    print("STAGE", script, st, flush=True)
    p = subprocess.Popen([sys.executable, "-u", w + "/experiments/e24b/" + script], cwd=w, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if line.startswith("REC ") or line.startswith("DONE") or "rror" in line or "Traceback" in line:
            print(line[:400], end="" if line[:400].endswith("\\n") else "\\n", flush=True)
        for f in glob.glob(w + "/results/e24b/*.jsonl"):
            shutil.copy(f, "/kaggle/working/")
    p.wait()
    for f in glob.glob(w + "/results/e24b/*.jsonl"):
        shutil.copy(f, "/kaggle/working/")
    print("exit", p.returncode, flush=True)
'''
d = os.path.join(STAGE, f"k_{name}"); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "main.py"), "w").write(main)
meta = {"id": f"sehajrsingh/cnl-e24b-{name}", "title": f"cnl-e24b-{name}", "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
        "dataset_sources": ["sehajrsingh/cnl-e16-code"], "competition_sources": [], "kernel_sources": []}
json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"))
print(d, len(main))
