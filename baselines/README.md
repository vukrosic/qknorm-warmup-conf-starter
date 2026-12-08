# Baselines: how long to warm up, with QK-norm on and off

Score: loss above the best warmup of the same setting, learning rate and arm (QK-norm on or off), averaged over the 14 cells where both arms were swept (3 settings, learning rates 0.005-0.2); worst cell in brackets. A rule's warmup between two swept lengths is read off linearly in log(W + 5). Gaps under 0.01 are ties.

```bash
python3 analysis/analyze.py     # prints the rule table, writes runs/summary.json
```

| # | Rule | Source | Warmup it sets | Flags | QK-norm on | QK-norm off |
|---|---|---|---|---|---|---|
| 1 | No warmup | Kosson et al. 2024 (arXiv:2410.23922); Xiong et al. 2020 for Pre-LN (arXiv:2002.04745) | W = 0 | --warmup_steps 0 | 0.127 (0.646) | 0.262 (1.306) |
| 2 | 1% of the run | Biderman et al. 2023, Pythia (arXiv:2304.01373) | W = 2 at 200 steps, 4 at 400 | --warmup 0.01 | 0.107 (0.612) | 0.225 (1.178) |
| 3 | 2/(1 - beta2) steps | Ma and Yarats 2021 (arXiv:1910.04209) | W = 40 for Adam beta2 0.95 | --warmup_steps 40 | 0.014 (0.032) | 0.011 (0.028) |
| 4 | Grows in proportion to the peak learning rate | Kalra and Barkeshli 2024 (arXiv:2406.09405) | W = 40 x lr / 0.1 (one anchor: main setting, QK-norm on) | --warmup_steps <40 lr/0.1> | 0.006 (0.028) | 0.004 (0.022) |
| 5 | Length tuned at each learning rate and arm | stands for the fitted law of Topollai and Choromanska 2026 (arXiv:2609.33041); a per-cell search bounds what a law can reach | the best swept W | sweep --warmup_steps | 0.000 (0.000) | 0.000 (0.000) |
| | Extra: no warmup with QK-norm, tuned without it | the belief that QK-norm makes warmup unnecessary | 0 with QK-norm, best W without | | 0.127 (0.646) | 0.000 (0.000) |
| | Ours: tune the length with QK-norm on, reuse it with QK-norm off | this pack | best W of the QK-norm-on sweep | | 0.000 (0.000) | 0.003 (0.022) |

B5 is zero by construction; it costs a full warmup sweep at every learning rate in each arm. The extra row is the rule this pack tests and rejects. Our rule needs the sweep in one arm only.
