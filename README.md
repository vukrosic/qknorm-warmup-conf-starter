<!-- starter-top:start -->
# QK-Norm Makes Skipping Warmup Cheaper, Not the Best Warmup Shorter

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** Does the best warmup length shrink to near zero once QK-norm is on, at every learning rate?

**Result:** No; the best warmup is the same with QK-norm on and off (same grid point or within 0.01 in 11 of 14 cells) and grows with the learning rate in both, while QK-norm only lowers the cost of skipping warmup at high learning rates.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/qknorm-warmup-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/qknorm-warmup-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/qknorm-warmup-conf-starter
cd qknorm-warmup-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each run below takes 3-10 s on a laptop CPU at width 64 and 200 steps. Base command (add the flags listed):

    python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 2 --heads 2 --seq 64 --batch 16 --steps 200 --sched cos --eval_tokens 131072 --out runs/new.jsonl

**Depth.** Repeat the lr 0.1 and 0.2 warmup sweeps (--warmup_steps 0 10 20 40 80 160, --qk_norm 1 and 0) at --layers 4 and 8. Attention-logit growth compounds with depth; if the two best warmups split apart there, the claim has a depth limit. Pass bar: best warmups within one grid step of each other.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "QK-Norm Makes Skipping Warmup Cheaper, Not the Best Warmup Shorter".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter with environment, code, experiments and direction by Vuk Rosić.

Switching QK-norm on does not shorten the best warmup: in 11 of 14 settings and learning rates the best length is the same with and without it, or ties within 0.01, and it grows with the learning rate in both. QK-norm lowers what skipping warmup costs at high learning rates (0.65 versus 1.23 loss at lr 0.2), so it is no reason to drop warmup. Weakest setting: 400 steps at lr 0.01, where only the QK-norm model needs a warmup.

Paper: PAPER.pdf (source PAPER.md). Rerun the main comparison: reproduce.sh (12 runs of 3-5 s on a laptop CPU).

Closest paper: Wortsman et al. 2023, Small-scale proxies for large-scale Transformer training instabilities (arXiv 2309.14322). They swept warmup only with QK-norm on; this pack crosses warmup length, learning rate and QK-norm on and off.

## What is inside

| Path | What it is |
|---|---|
| testbed/ | Decoder-only transformer (RMSNorm, RoPE, optional QK-norm, SwiGLU, no biases, untied head), Muon on block matrices and Adam on embeddings, norms and head, cosine / constant / WSD schedules with warmup as a share or a fixed number of steps. Each run appends one JSON row. |
| data/ | FineWeb-Edu token files, BPE vocabulary 1,024 (built by testbed/prepare_data, see data/README.md). |
| runs/index_rows | 118 reused runs with QK-norm on from the warmup-length pack (width 64 and 32, 200 and 400 steps, warmup 0-160, lr 0.005-0.4); 6 of them are 1% learning-rate perturbations that set the 0.01 tie level. |
| runs/new | 83 new runs: 72 with QK-norm off at the reused settings, 5 with QK-norm on at lr 0.06, and 6 reruns of stored QK-norm-on cells (matched within 0.0007). |
| runs/summary | Best warmup per setting, learning rate and arm, the cost of no warmup, and the score of each warmup rule. |
| runs/grids/ | The run lists sent to the server and the small runner used there (analysis/run_remote). |
| analysis/ | analyze (all numbers, both figures, the reproduce grid), run_grid, run_remote and check_repro. |
| baselines/README.md | 5 published warmup rules and their scores with QK-norm on and off. |
| direction/ | DIRECTION.md, IDEAS.md (open questions with commands), LITERATURE.md (closest papers). |
| PAPER.md | Source of the paper; paper/build_pdf turns it into PAPER.pdf, a two-column ICML preprint, plus the arXiv source package. |
| reproduce.sh | Reruns 12 main-setting cells (learning rates 0.1 and 0.2, warmup 0, 10 and 40 steps, QK-norm on and off) and checks each loss against the grid file. |

To use it: install requirements-train.txt, run reproduce.sh, then run analysis/analyze to rebuild the summary and figures.

Small scale: 92,384 and 238,016 parameters, 2 layers, 200 and 400 steps, CPU only, single runs, no GPU check. Runs take 3-8 s on a laptop CPU; the new runs took 13-54 s each on one thread of a shared 4-core server. The 12-run reproduce protocol matches within 0.003 except in the unstable corner (lr 0.2, warmup 0 or 10), where losses moved by up to 0.07 between two CPUs; those rows carry a wider tolerance in the grid file.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
