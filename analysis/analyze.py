"""Best warmup length at each learning rate, QK-norm on vs off, at matched settings.

    python3 analysis/analyze.py

Reads runs/index_rows.jsonl (QK-norm on, reused from the warmup-length pack) and runs/new.jsonl
(QK-norm off, plus QK-norm-on reruns and extra cells, run on a shared CPU server).
Writes runs/summary.json, figs/fig1_main.png, figs/fig2_gain.png, grid.jsonl.
"""
import json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
TIE = 0.01          # gaps under 0.01 loss are ties (1% lr changes move the loss by up to 0.011)
SETTINGS = {"main": (64, 200), "width32": (32, 200), "steps400": (64, 400)}
LABEL = {"main": "width 64, 200 steps", "width32": "width 32, 200 steps", "steps400": "width 64, 400 steps"}
PARAMS = {64: 238016, 32: 92384}
NOISE_LRS = {0.0099, 0.0101, 0.0297, 0.0303, 0.099, 0.101}   # 1% probes of the reused pack, not grid points

curves = collections.defaultdict(dict)    # (setting, qk, lr) -> {W: loss}
secs, src_n, reruns = {}, collections.Counter(), []


def setting_of(d, steps):
    for k, v in SETTINGS.items():
        if v == (d, steps):
            return k


def add(qk, d, steps, W, lr, loss, sec, src):
    s = setting_of(d, steps)
    if s is None or lr in NOISE_LRS:
        return
    key = (s, qk, float(lr))
    if W in curves[key]:
        reruns.append((key, W, curves[key][W], loss))
        return
    curves[key][int(W)] = loss
    secs[(s, qk, float(lr), int(W))] = sec
    src_n[src] += 1


for l in open(R("runs", "index_rows.jsonl")):
    r = json.loads(l)
    add(1, r["d"], r["steps"], r["warmup_steps"], r["lr"], r["val_loss"], r.get("seconds"), "reused")
if os.path.exists(R("runs", "new.jsonl")):
    for l in open(R("runs", "new.jsonl")):
        r = json.loads(l)
        c = r["config"]
        add(int(c["qk_norm"]), c["d"], c["steps"], int(c["warmup_steps"]), c["lr"], r["val_loss"], r["seconds"], "new")


def stats(curve, Ws):
    Ws = [w for w in Ws if w in curve]
    if 0 not in Ws or len(Ws) < 3:
        return None
    best = min(Ws, key=lambda w: curve[w])
    near = [w for w in Ws if curve[w] - curve[best] < TIE]
    return {"best_W": best, "best_loss": round(curve[best], 5), "no_warmup_cost": round(curve[0] - curve[best], 5),
            "near_best_W": [min(near), max(near)], "Ws": Ws, "edge": best == max(Ws)}


summary = {"tie": TIE, "cells": [], "best_overall": {}, "reruns": [], "n_rows": dict(src_n)}
for s in SETTINGS:
    for qk in (1, 0):
        pts = [(lr, W, L) for (ss, q, lr), c in curves.items() if ss == s and q == qk for W, L in c.items()]
        if pts:
            lr, W, L = min(pts, key=lambda p: p[2])
            summary["best_overall"][f"{s}_qk{qk}"] = {"lr": lr, "W": W, "loss": round(L, 5)}
    lrs = sorted({lr for (ss, q, lr) in curves if ss == s})
    for lr in lrs:
        on, off = curves.get((s, 1, lr), {}), curves.get((s, 0, lr), {})
        Ws = sorted(set(on) & set(off))
        a, b = stats(on, Ws), stats(off, Ws)
        if a and b:
            summary["cells"].append({"setting": s, "lr": lr, "on": a, "off": b,
                                     "same_best": a["best_W"] == b["best_W"],
                                     "best_W_ratio": (b["best_W"] + 5) / (a["best_W"] + 5),
                                     "off_best_in_on_near": a["near_best_W"][0] <= b["best_W"] <= a["near_best_W"][1],
                                     "on_best_in_off_near": b["near_best_W"][0] <= a["best_W"] <= b["near_best_W"][1],
                                     "on_loss_at_off_best": round(on[b["best_W"]] - on[a["best_W"]], 5),
                                     "off_loss_at_on_best": round(off[a["best_W"]] - off[b["best_W"]], 5)})
for key, W, old, new in reruns:
    summary["reruns"].append({"cell": list(key), "W": W, "stored": old, "rerun": new, "diff": round(new - old, 5)})
cells = summary["cells"]
summary["n_cells"] = len(cells)
summary["n_same_best"] = sum(c["same_best"] for c in cells)
summary["n_within_tie"] = sum(c["on_loss_at_off_best"] < TIE and c["off_loss_at_on_best"] < TIE for c in cells)
summary["max_swap_cost"] = max([max(c["on_loss_at_off_best"], c["off_loss_at_on_best"]) for c in cells] or [0])

# ---------------- warmup rules (baselines): loss above the best warmup of each cell, per arm
STEPS = {s: v[1] for s, v in SETTINGS.items()}
RULES = [
    ("B1 no warmup (Kosson et al. 2024; Xiong et al. 2020)", lambda s, lr, qk: 0),
    ("B2 1% of the run (Biderman et al. 2023, Pythia)", lambda s, lr, qk: 0.01 * STEPS[s]),
    ("B3 2/(1-beta2) = 40 steps for Adam beta2 0.95 (Ma and Yarats 2021)", lambda s, lr, qk: 40),
    ("B4 grows with the learning rate, W = 40 x lr/0.1 (Kalra and Barkeshli 2024)", lambda s, lr, qk: 40 * lr / 0.1),
    ("B5 length tuned at each learning rate and arm (Topollai and Choromanska 2026, upper bound)", None),
    ("No warmup with QK-norm, tuned length without it (the common belief)", None),
    ("Ours: tune the length with QK-norm on, reuse it with QK-norm off", None),
]


def loss_at(curve, W):
    """Loss at warmup W, linear in log2(W+5) between measured lengths (clamped to the measured range)."""
    Ws = sorted(curve)
    x, xs = np.log2(W + 5), np.log2(np.array(Ws) + 5)
    return float(np.interp(x, xs, [curve[w] for w in Ws]))


rule_rows = []
for name, f in RULES:
    per = {1: [], 0: []}
    for c in cells:
        s, lr = c["setting"], c["lr"]
        on = {w: curves[(s, 1, lr)][w] for w in c["on"]["Ws"]}
        off = {w: curves[(s, 0, lr)][w] for w in c["off"]["Ws"]}
        for qk, cur, st in ((1, on, c["on"]), (0, off, c["off"])):
            if name.startswith("B5"):
                W = st["best_W"]
            elif name.startswith("No warmup with"):
                W = 0 if qk else st["best_W"]
            elif name.startswith("Ours"):
                W = c["on"]["best_W"]
            else:
                W = f(s, lr, qk)
            per[qk].append(loss_at(cur, W) - st["best_loss"])
    rule_rows.append({"rule": name, "qk_on": round(float(np.mean(per[1])), 4), "qk_off": round(float(np.mean(per[0])), 4),
                      "qk_on_max": round(float(np.max(per[1])), 4), "qk_off_max": round(float(np.max(per[0])), 4)})
summary["rules"] = rule_rows
for r in rule_rows:
    print(f"{r['rule'][:75]:75s} on {r['qk_on']:.3f} (max {r['qk_on_max']:.3f})  off {r['qk_off']:.3f} (max {r['qk_off_max']:.3f})")
json.dump(summary, open(R("runs", "summary.json"), "w"), indent=1)

print(f"rows: {dict(src_n)}  reruns: {[(r['cell'], r['W'], r['diff']) for r in summary['reruns']]}")
print("setting   lr     | on: bestW cost0 near    | off: bestW cost0 near   | swap cost on/off")
for c in cells:
    a, b = c["on"], c["off"]
    print(f"{c['setting']:9s} {c['lr']:<6} | {a['best_W']:4d} {a['no_warmup_cost']:.3f} {a['near_best_W']}{'E' if a['edge'] else ' '} "
          f"| {b['best_W']:4d} {b['no_warmup_cost']:.3f} {b['near_best_W']}{'E' if b['edge'] else ' '} "
          f"| {c['on_loss_at_off_best']:.3f} {c['off_loss_at_on_best']:.3f}  Ws={a['Ws']}")
print("best overall:", summary["best_overall"])
print(f"same best W in {summary['n_same_best']}/{len(cells)} cells; each arm's best W within {TIE} of the other's best in "
      f"{summary['n_within_tie']}/{len(cells)}; max swap cost {summary['max_swap_cost']:.3f}")

# ---------------- figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {0.005: "#9ecae1", 0.01: "#2171b5", 0.03: "#31a354", 0.06: "#756bb1", 0.1: "#fd8d3c", 0.2: "#d7301f", 0.4: "#7f0000"}
xpos = lambda W: np.log2(np.asarray(W, float) + 5)    # warmup 0 sits at log2(5)
WT = [0, 5, 10, 20, 40, 80, 160]

fig, ax = plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw={"width_ratios": [1.25, 1]})
s = "main"
for lr in [0.01, 0.03, 0.06, 0.1, 0.2]:
    for qk, ls, mk in ((1, "-", "o"), (0, "--", "s")):
        c = curves.get((s, qk, lr), {})
        if not c:
            continue
        Ws = sorted(c)
        ys = [c[w] for w in Ws]
        ax[0].plot(xpos(Ws), ys, ls, marker=mk, ms=4, color=COL[lr], mfc="white" if qk == 0 else COL[lr],
                   label=f"lr {lr}, QK-norm {'on' if qk else 'off'}")
        b = min(Ws, key=lambda w: c[w])
        ax[0].plot(xpos([b]), [c[b]], marker="*", ms=12 if qk else 9, color="k" if qk else "grey", zorder=5, ls="none")
ax[0].set_xticks(xpos(WT)); ax[0].set_xticklabels([str(w) for w in WT])
ax[0].set_ylim(4.56, 4.95)
ax[0].set_xlabel("warmup length (steps of 200)"); ax[0].set_ylabel("validation loss")
ax[0].set_title("(a) width 64, 200 steps: minima line up", fontsize=9)
ax[0].legend(fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)

mk = {"main": "o", "width32": "^", "steps400": "s"}
for c in cells:
    x, y = c["on"]["best_W"], c["off"]["best_W"]
    j = 0.04 * (list(SETTINGS).index(c["setting"]) - 1)
    ax[1].errorbar(xpos([x])[0] + j, xpos([y])[0] - j,
                   xerr=[[xpos([x])[0] - xpos([c["on"]["near_best_W"][0]])[0]], [xpos([c["on"]["near_best_W"][1]])[0] - xpos([x])[0]]],
                   yerr=[[xpos([y])[0] - xpos([c["off"]["near_best_W"][0]])[0]], [xpos([c["off"]["near_best_W"][1]])[0] - xpos([y])[0]]],
                   marker=mk[c["setting"]], color=COL.get(c["lr"], "k"), ms=6, lw=0.8, capsize=2, alpha=0.9)
lim = [xpos([0])[0] - 0.3, xpos([160])[0] + 0.3]
ax[1].plot(lim, lim, ":", color="grey", lw=1)
ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xticks(xpos(WT)); ax[1].set_xticklabels([str(w) for w in WT])
ax[1].set_yticks(xpos(WT)); ax[1].set_yticklabels([str(w) for w in WT])
ax[1].set_xlabel("best warmup, QK-norm on (steps)"); ax[1].set_ylabel("best warmup, QK-norm off (steps)")
ax[1].set_title("(b) every setting and learning rate", fontsize=9)
for st in SETTINGS:
    ax[1].plot([], [], mk[st], color="grey", label=LABEL[st])
for lr in sorted({c["lr"] for c in cells}):
    ax[1].plot([], [], "o", color=COL.get(lr, "k"), label=f"lr {lr}")
ax[1].legend(fontsize=6.5, loc="upper left", frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(R("figs", "fig1_main.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
for i, st in enumerate(SETTINGS):
    for qk, ls, m in ((1, "-", "o"), (0, "--", "s")):
        cs = [c for c in cells if c["setting"] == st]
        if not cs:
            continue
        xs = [c["lr"] for c in cs]
        ys = [max(c["on" if qk else "off"]["no_warmup_cost"], 1e-3) for c in cs]
        ax[i].plot(xs, ys, ls, marker=m, color="#2171b5" if qk else "#d7301f", mfc="white" if qk == 0 else None,
                   label=f"QK-norm {'on' if qk else 'off'}")
    ax[i].axhline(TIE, color="grey", lw=0.8, ls=":")
    ax[i].set_xscale("log"); ax[i].set_yscale("log")
    ax[i].set_title(LABEL[st], fontsize=9); ax[i].set_xlabel("learning rate")
ax[0].set_ylabel("loss lost by no warmup")
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(R("figs", "fig2_gain.png"), dpi=150); plt.close(fig)

# ---------------- grid.jsonl: 12 main-setting cells, QK-norm on and off, at lr 0.1 and 0.2
base = dict(data="fineweb_v1024", d=64, layers=2, heads=2, seq=64, batch=16, steps=200, sched="cos", eval_tokens=131072)
grid = []
for lr in (0.1, 0.2):
    for qk in (1, 0):
        for W in (0, 10, 40):
            L = curves.get(("main", qk, lr), {}).get(W)
            if L is None:
                continue
            a = dict(base, qk_norm=qk, warmup_steps=W, lr=lr)
            # lr 0.2 with warmup <= 10 is the unstable corner: two CPUs gave losses up to 0.07 apart there, stable cells agree within 0.003
            tol = 0.1 if (lr == 0.2 and W <= 10) else (0.01 if lr == 0.2 else 0.003)
            grid.append({"tag": f"qk{qk}_d64_b16_T200_W{W}_lr{lr}", "args": a, "expected_val_loss": L, "tol": tol})
open(R("grid.jsonl"), "w").write("".join(json.dumps(g) + "\n" for g in grid))
print("grid.jsonl:", len(grid), "rows")

# ---------------- baselines/README.md from the rule scores
SRC = {"B1": ("No warmup", "Kosson et al. 2024 (arXiv:2410.23922); Xiong et al. 2020 for Pre-LN (arXiv:2002.04745)", "W = 0", "--warmup_steps 0"),
       "B2": ("1% of the run", "Biderman et al. 2023, Pythia (arXiv:2304.01373)", "W = 2 at 200 steps, 4 at 400", "--warmup 0.01"),
       "B3": ("2/(1 - beta2) steps", "Ma and Yarats 2021 (arXiv:1910.04209)", "W = 40 for Adam beta2 0.95", "--warmup_steps 40"),
       "B4": ("Grows in proportion to the peak learning rate", "Kalra and Barkeshli 2024 (arXiv:2406.09405)", "W = 40 x lr / 0.1 (one anchor: main setting, QK-norm on)", "--warmup_steps <40 lr/0.1>"),
       "B5": ("Length tuned at each learning rate and arm", "stands for the fitted law of Topollai and Choromanska 2026 (arXiv:2609.33041); a per-cell search bounds what a law can reach", "the best swept W", "sweep --warmup_steps")}
lines = ["# Baselines: how long to warm up, with QK-norm on and off", "",
         f"Score: loss above the best warmup of the same setting, learning rate and arm (QK-norm on or off), averaged over the {len(cells)} cells where both arms were swept (3 settings, learning rates 0.005-0.2); worst cell in brackets. A rule's warmup between two swept lengths is read off linearly in log(W + 5). Gaps under 0.01 are ties.", "",
         "```bash", "python3 analysis/analyze.py     # prints the rule table, writes runs/summary.json", "```", "",
         "| # | Rule | Source | Warmup it sets | Flags | QK-norm on | QK-norm off |", "|---|---|---|---|---|---|---|"]
for i, r in enumerate(rule_rows):
    key = r["rule"].split()[0]
    sc = f"{r['qk_on']:.3f} ({r['qk_on_max']:.3f}) | {r['qk_off']:.3f} ({r['qk_off_max']:.3f})"
    if key in SRC:
        n, s, w, fl = SRC[key]
        lines.append(f"| {key[1]} | {n} | {s} | {w} | {fl} | {sc} |")
    elif r["rule"].startswith("No warmup with"):
        lines.append(f"| | Extra: no warmup with QK-norm, tuned without it | the belief that QK-norm makes warmup unnecessary | 0 with QK-norm, best W without | | {sc} |")
    else:
        lines.append(f"| | Ours: tune the length with QK-norm on, reuse it with QK-norm off | this pack | best W of the QK-norm-on sweep | | {sc} |")
lines += ["", "B5 is zero by construction; it costs a full warmup sweep at every learning rate in each arm. The extra row is the rule this pack tests and rejects. Our rule needs the sweep in one arm only."]
open(R("baselines", "README.md"), "w").write("\n".join(lines) + "\n")
