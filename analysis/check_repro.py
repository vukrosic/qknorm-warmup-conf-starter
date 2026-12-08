"""Compare a rerun of grid.jsonl with each row's expected_val_loss, within the row's tol (default --tol).

    python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl [--tol 0.003]
"""
import argparse, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("grid"); ap.add_argument("rerun"); ap.add_argument("--tol", type=float, default=0.003)
a = ap.parse_args()
grid = [json.loads(l) for l in open(a.grid) if l.strip()]
got = {}
for l in open(a.rerun):
    try:
        r = json.loads(l); got[r["tag"]] = r
    except (ValueError, KeyError):
        pass
bad = 0
for g in grid:
    r = got.get(g["tag"])
    exp = g.get("expected_val_loss")
    if r is None or r.get("val_loss") is None:
        print(f"MISSING {g['tag']}"); bad += 1; continue
    d = r["val_loss"] - exp
    tol = g.get("tol", a.tol)
    ok = abs(d) <= tol
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {g['tag']:50s} expected {exp:.4f} got {r['val_loss']:.4f} ({d:+.4f}, tolerance {tol}) {r.get('seconds', 0):.1f} s")
print(f"{len(grid) - bad}/{len(grid)} runs match within their tolerance (default {a.tol})")
sys.exit(1 if bad else 0)
