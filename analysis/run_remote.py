"""Run a grid file on a shared server: at most --procs of this pack's trainers at once,
and a new run starts only while the 1-minute load average is under --max_load.
nice 10, one thread per run (OMP/MKL threads 1). Rows whose tag is already in the output are skipped.

    python3 analysis/run_remote.py runs/grids/s1_main.jsonl runs/new.jsonl
"""
import argparse, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def argv_of(args):
    out = []
    for k, v in args.items():
        if v is None:
            continue
        if k == "data" and "/" not in str(v):
            v = os.path.join(ROOT, "data", str(v))
        out += ["--" + k, str(v)]
    return out

ap = argparse.ArgumentParser()
ap.add_argument("grid"); ap.add_argument("out")
ap.add_argument("--procs", type=int, default=2); ap.add_argument("--max_load", type=float, default=3.0)
a = ap.parse_args()
jobs = [json.loads(l) for l in open(a.grid) if l.strip()]
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["tag"] for l in open(a.out) if l.strip()}
todo = [j for j in jobs if j["tag"] not in done]
print(f"{len(jobs)} rows, {len(todo)} to run", flush=True)
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
running = []
while todo or running:
    running = [p for p in running if p.poll() is None]
    if todo and len(running) < a.procs and os.getloadavg()[0] < a.max_load:
        j = todo.pop(0)
        cmd = ["nice", "-n", "10", sys.executable, os.path.join(ROOT, "testbed", "train.py")] + argv_of(j["args"]) + \
              ["--tag", j["tag"], "--out", a.out, "--device", "cpu", "--threads", "1"]
        running.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env))
        time.sleep(3)   # let the load average see the new run before the next start
    time.sleep(0.5)
print("done", flush=True)
