"""Build a Kaggle kernel dir for E27: the cnl_e16.tgz snapshot (dataset sehajrsingh/cnl-e16-code) plus every E27 script and
the input arrays embedded as base64. Usage: python kaggle_pack.py <outdir> <slug> <gpu 0|1> '<json list of [env dict, script]>'
[extra files relative to the repo root, embedded too]."""
import base64, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
out, slug, gpu, runs = sys.argv[1], sys.argv[2], sys.argv[3] == "1", json.loads(sys.argv[4])
files = [f"experiments/e27/{f}" for f in ("wcert.py", "wsim.py", "run_e27.py", "train_res27.py", "eval_res27.py")]
files += ["results/e27/kn24_kaggle/wn_kn24_q0.02_K.npy", "results/e27/kn24_kaggle/wn_kn24_q0.02_P.npy"] + sys.argv[5:]
os.makedirs(out, exist_ok=True)
L = ["import os, subprocess, glob, shutil, sys, tarfile, base64",
     'src = glob.glob("/kaggle/input/**/cnl_e16.tgz", recursive=True)',
     'os.makedirs("/kaggle/working/run", exist_ok=True); tarfile.open(src[0]).extractall("/kaggle/working/run")',
     'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cvxpy", "clarabel", "mpmath"], check=True)',
     'w = "/kaggle/working/run/w"']
for f in files:
    b = base64.b64encode(open(os.path.join(ROOT, f), "rb").read()).decode()
    L.append(f'os.makedirs(os.path.dirname(f"{{w}}/{f}"), exist_ok=True); open(f"{{w}}/{f}", "wb").write(base64.b64decode("{b}"))')
L.append('def cp_out():\n    shutil.copytree(f"{w}/results/e27", "/kaggle/working/e27", dirs_exist_ok=True)')
for env, script in runs:
    L.append(f'subprocess.run([sys.executable, "-u", f"{{w}}/{script}"], cwd=w, env=dict(os.environ, **{json.dumps(env)})); cp_out()')
open(os.path.join(out, "main.py"), "w").write("\n".join(L) + "\n")
json.dump({"id": f"sehajrsingh/{slug}", "title": slug, "code_file": "main.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": gpu, "enable_internet": True, "dataset_sources": ["sehajrsingh/cnl-e16-code"],
           "competition_sources": [], "kernel_sources": []}, open(os.path.join(out, "kernel-metadata.json"), "w"))
print("packed", out, len(files), "files")
