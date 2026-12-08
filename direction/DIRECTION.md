# Research direction

- Question (one sentence): Does the best warmup length shrink to near zero once QK-norm is on, at every learning rate?
- One-sentence result: No; the best warmup is the same with QK-norm on and off (same grid point or within 0.01 in 11 of 14 cells) and grows with the learning rate in both, while QK-norm only lowers the cost of skipping warmup at high learning rates.
- Findings (numbers, runs, how they were checked):
  - 14 cells (setting x learning rate) swept in both arms, 3 settings: width 64 / 200 steps, width 32 / 200 steps, width 64 / 400 steps; 112 reused QK-norm-on runs and 77 new runs, plus 6 reruns that matched within 0.0007.
  - Main setting best warmup, QK-norm off / on: lr 0.01: 0 / 5, lr 0.06: 10 / 40, lr 0.1: 40 / 40, lr 0.2: 80 / 80 (grid reaches 160).
  - Cost of no warmup at lr 0.2: 0.646 with QK-norm vs 1.229 without (main), 0.222 vs 1.306 (400 steps), 0.548 vs 0.729 (width 32); tie at width 32, lr 0.1.
  - Reusing the QK-norm-on best warmup with QK-norm off costs 0.003 on average, 0.022 at worst.
  - Exception: 400 steps, lr 0.01: QK-norm on needs 20 steps (0.057 lost at none), QK-norm off needs none; reproduced exactly.
  - Checked by: 1% learning-rate perturbations for the tie level (0.011), reruns of stored cells, a 12-run reproduce protocol on a second CPU.
- Who it is for (one sentence): Anyone adding QK-norm to a model who wants to know whether to shorten or drop the warmup, and anyone moving a tuned warmup between architectures with and without QK-norm.
- What is not shown yet: GPU check, sizes above 240,000 parameters and depth above 2 layers, runs longer than 400 steps, other data, and why the 400-step lr 0.01 cell needs warmup only with QK-norm on.
