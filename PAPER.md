# QK-Norm Makes Skipping Warmup Cheaper, Not the Best Warmup Shorter

## Abstract

Adding QK-norm does not shorten the warmup it needs; it only makes skipping warmup less costly. A common belief is that QK-norm, which bounds attention logits, makes warmup unnecessary. The closest study, Wortsman et al. (2023), varied warmup only with QK-norm on. We cross warmup length, learning rate and QK-norm on and off in small-scale language models at two widths and run lengths. In 11 of 14 settings and learning rates the best warmup is the same with and without QK-norm, or ties in loss, and with both it grows with the learning rate. At high learning rates QK-norm cuts the loss lost by skipping warmup (in 5 of 6 such cells), by about half at the highest rate, yet skipping still clearly hurts. A warmup tuned without QK-norm can be kept when it is added. One longer run at a low rate goes the other way: only the QK-norm model needs a short warmup. The main limit: 2-layer models below 240,000 parameters, single runs on CPU, and a doubling grid of warmup lengths.

![](figs/fig1_main.png)

**Figure 1.** With QK-norm on or off, the best warmup length is the same, or ties within 0.01 in loss, in 11 of 14 settings and learning rates; the weakest is 400 steps at lr 0.01 (panel b, square at 20, 0). (a) Width 64, 200 steps: final validation loss against the warmup length (steps of linear learning-rate ramp before the cosine decay), one colour per peak learning rate; solid lines with filled circles have QK-norm on, dashed lines with open squares have it off. Stars mark each curve's lowest loss (black: on, grey: off). (b) Best warmup with QK-norm off against best warmup with it on, for every setting and learning rate where both were swept. Bars span the warmups whose loss is within 0.01 of that curve's best. Points on the dotted line have the same best warmup in both arms.

## 1 Introduction

Warmup ramps the learning rate up from zero over the first steps. For example, with a peak rate of 0.1 and a 40-step warmup, step 10 uses 0.025 and step 40 the full 0.1. QK-norm divides each query and key vector by its root-mean-square size before attention, so attention logits cannot grow without bound. Both are used to keep training stable, and a common reading is that a stabilized model needs little or no warmup: Xiong et al. (2020) removed warmup for Pre-LN transformers, and Franke et al. (2025) train a normalized transformer without warmup.

The closest study, Wortsman et al. (2023), showed in small proxies that QK-norm and a longer warmup each lower how much the final loss depends on the learning rate. Their warmup sweep kept QK-norm on in every model, so it does not say whether QK-norm changes the warmup a model needs. We cross the two knobs: warmup length 0-160 steps, peak learning rate 0.005-0.2, and QK-norm on or off at otherwise identical settings; we call the two versions, QK-norm on and QK-norm off, the two arms. We find:

1. **The best warmup does not move with QK-norm.** The best length is the same in 8 of 14 cells and within the 0.01 tie level in 11 of 14; reusing the QK-norm-on best with QK-norm off costs 0.003 on average and 0.022 at worst (Figure 1b, Table 1). Weakest: width 64, 400 steps, lr 0.01, where the QK-norm-off best (no warmup) costs the QK-norm model 0.057.
2. **The best warmup grows with the learning rate, in both arms**: in the main setting from 0-5 steps at lr 0.03 or less to 40 at 0.1 and 80 at 0.2, all inside a grid that reaches 160 (Section 3.2). Weakest: with QK-norm on, the rise from 0 to 40 steps is one jump between lr 0.03 and 0.06.
3. **QK-norm lowers the cost of no warmup but does not remove it**: at lr 0.2 the loss lost at warmup 0 is 0.65 with QK-norm and 1.23 without in the main setting, and 0.22 versus 1.31 at 400 steps (Figure 2). Weakest: width 32 at lr 0.1, where the two costs tie (0.109 versus 0.104).
4. **A warmup proportional to the learning rate**, anchored once, is within 0.006 of the tuned length in both arms, while dropping warmup because QK-norm is on costs 0.127 on average and 0.646 at worst (Table 2).

Who it is for: anyone who adds QK-norm to a model and wonders whether to drop or shorten the warmup, and anyone who tunes warmup on one architecture and reuses it on another.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with 2 layers, 2 heads, RMSNorm, rotary position embeddings, a SwiGLU MLP, no biases and an untied output head. QK-norm, when on, is an RMS norm with a learned gain on each query and key head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps, update scaled by 0.2 sqrt(larger matrix side)) updates the block matrices; Adam (betas 0.9, 0.95) updates the embeddings, the output head and the norm gains, with the same peak learning rate. The schedule is a linear warmup over W steps from zero, then cosine decay to zero. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens; validation loss is measured once at the end on 131,072 held-out tokens.

**Settings.** Main: width 64 (238,016 parameters), batch 16 windows of 64 tokens, 200 steps. Two variants change one knob each: width 32 (92,384 parameters), and 400 steps. Warmup lengths are 0, 5, 10, 20, 40, 80 and 160 steps (fewer in the variants, see Table 1); peak learning rates are 0.005-0.4 on a roughly 3x grid.

**Runs.** 118 runs with QK-norm on are reused from an earlier warmup study on the same code and data; 112 enter the analysis and 6 are 1% learning-rate perturbations used only to set the tie level. 83 runs are new: 72 with QK-norm off at the reused settings, 5 with QK-norm on at a new learning rate of 0.06, and 6 reruns of stored QK-norm-on cells, which matched within 0.0007 (three exactly). The new runs used one thread of a server CPU. The 12-run reproduce protocol was then rerun on a laptop CPU: 9 of 12 losses matched within 0.003, and the 3 that did not are in the unstable corner (lr 0.2, warmup 0 or 10), off by 0.004, 0.046 and 0.070.

**Measures.** For each setting, learning rate and arm, the best warmup is the swept length with the lowest loss, compared only over lengths swept in both arms. The cost of no warmup is the loss at W = 0 minus the best loss. Changing the learning rate by 1% moves the loss by up to 0.011 in the main setting, so gaps under 0.01 are ties.

## 3 Results

**Table 1.** Every setting and learning rate swept in both arms. Best W: warmup steps with the lowest final loss, over the lengths swept in both arms (* = the longest common length). No-warmup cost: loss at W = 0 minus the lowest loss. Swap cost: loss of one arm at the other arm's best W, minus its own lowest loss (on / off). Gaps under 0.01 are ties.

| Width, steps | lr | Best W on | Best W off | No-warmup cost on | No-warmup cost off | Swap cost on / off |
|---|---|---|---|---|---|---|
| 64, 200 | 0.005 | 0 | 0 | 0.000 | 0.000 | 0.000 / 0.000 |
| 64, 200 | 0.01 | 5 | 0 | 0.006 | 0.000 | 0.006 / 0.002 |
| 64, 200 | 0.03 | 0 | 5 | 0.000 | 0.010 | 0.003 / 0.010 |
| 64, 200 | 0.06 | 40 | 10 | 0.031 | 0.039 | 0.010 / 0.002 |
| 64, 200 | 0.1 | 40 | 40 | 0.089 | 0.152 | 0.000 / 0.000 |
| 64, 200 | 0.2 | 80 | 80 | 0.646 | 1.229 | 0.000 / 0.000 |
| 32, 200 | 0.01 | 10 | 10 | 0.006 | 0.001 | 0.000 / 0.000 |
| 32, 200 | 0.03 | 80* | 80* | 0.012 | 0.010 | 0.000 / 0.000 |
| 32, 200 | 0.1 | 40 | 80 | 0.109 | 0.104 | 0.002 / 0.022 |
| 32, 200 | 0.2 | 80 | 80 | 0.548 | 0.729 | 0.000 / 0.000 |
| 64, 400 | 0.01 | 20 | 0 | 0.057 | 0.000 | 0.057 / 0.007 |
| 64, 400 | 0.03 | 0 | 0 | 0.000 | 0.000 | 0.000 / 0.000 |
| 64, 400 | 0.1 | 80* | 40 | 0.046 | 0.087 | 0.009 / 0.004 |
| 64, 400 | 0.2 | 80* | 80* | 0.222 | 1.306 | 0.000 / 0.000 |

### 3.1 The best warmup does not move with QK-norm

Figure 1(a) shows the main setting. At lr 0.1 and 0.2 the curves of the two arms differ only at warmups of 10 steps or less and lie on top of each other from 20 steps on; both arms reach their lowest loss at 40 steps (lr 0.1) and 80 steps (lr 0.2). At lr 0.01 and 0.03 every warmup up to 10 steps is within 0.01 of the best in both arms, so the best length there is a tie between 0, 5 and 10 steps.

Figure 1(b) and Table 1 give all 14 cells. Three disagree beyond the tie level. At width 32 and lr 0.1, QK-norm off prefers 80 steps to 40, a gap of 0.022 or one grid step; this is the only cell at lr 0.1 or above where QK-norm on prefers a shorter warmup. At 400 steps and lr 0.01, QK-norm on prefers 20 steps and loses 0.057 with none, while the QK-norm-off curve is flat (all lengths within 0.009); both QK-norm-on cells were rerun and matched exactly. At 200 steps and lr 0.03, QK-norm off prefers 5 steps to 0 by 0.010, at the tie level.

### 3.2 The best warmup grows with the learning rate, in both arms

In the main setting the best warmup with QK-norm off is 0, 0, 5, 10, 40 and 80 steps at lr 0.005, 0.01, 0.03, 0.06, 0.1 and 0.2; with QK-norm on it is 0, 5, 0, 40, 40 and 80 (Table 1). Both rise with the learning rate, roughly as W = 400 lr steps above lr 0.03, and the longest length, 160, is never best, so the top of the trend is inside the grid. Width 32 and 400 steps keep the order: 0-20 steps at lr 0.01-0.03 (the width-32 curve at lr 0.03 is flat from 10 to 80 steps), 40-80 at lr 0.1 and 80 at lr 0.2. Weakest points: with QK-norm on, the rise from 0 to 40 steps is one jump between lr 0.03 and 0.06, and at 400 steps the best length at lr 0.1 and 0.2 is 80, the longest length swept in both arms. The trend matches Kalra and Barkeshli (2024), for whom warmup lets training reach a larger learning rate: the higher the peak rate, the longer the ramp it needs.

### 3.3 QK-norm lowers the cost of skipping warmup

![](figs/fig2_gain.png)

**Figure 2.** QK-norm lowers the loss lost by training with no warmup at high learning rates, in every setting. Each panel is one setting. The y value is the loss at warmup 0 minus the lowest loss over warmup lengths, at that learning rate (log scale; values under 0.001 are drawn at 0.001). The dotted line is the 0.01 tie level. Blue solid: QK-norm on; red dashed: QK-norm off.

Figure 2 shows the loss lost by training with no warmup. Below lr 0.06 it is at most 0.012 in both arms in every setting but one (400 steps, lr 0.01, QK-norm on: 0.057). From lr 0.1 up it grows fast in both arms and is smaller with QK-norm on in 5 of 6 cells: 0.646 versus 1.229 in the main setting at lr 0.2, 0.548 versus 0.729 at width 32 and 0.222 versus 1.306 at 400 steps. Width 32 at lr 0.1 is a tie (0.109 versus 0.104). On the laptop CPU the QK-norm-off loss at lr 0.2 and warmup 0 came out 0.07 lower than on the server, which gives a cost of 1.16 instead of 1.23, still close to twice the QK-norm-on cost.

So QK-norm does part of warmup's job: it limits the damage of the first full-size steps. It does not make warmup free. At lr 0.2 a model with QK-norm and no warmup ends 0.22-0.65 above the same model with an 80-step warmup, far more than QK-norm changes the loss at the best warmup (Figure 1a).

### 3.4 Warmup rules with and without QK-norm

**Table 2.** Warmup rules scored by the loss above the best warmup of the same cell, averaged over the 14 cells of Table 1 (worst cell in brackets). A rule's length between two swept lengths is read off linearly in log(W + 5). The proportional rule is anchored once, at W = 40 for lr 0.1 in the main setting with QK-norm on.

| Rule | Warmup | QK-norm on | QK-norm off |
|---|---|---|---|
| No warmup (Kosson et al., 2024; Xiong et al., 2020) | W = 0 | 0.127 (0.646) | 0.262 (1.306) |
| 1% of the run (Biderman et al., 2023) | W = 2 or 4 | 0.107 (0.612) | 0.225 (1.178) |
| 2/(1 - beta2) steps (Ma and Yarats, 2021) | W = 40 | 0.014 (0.032) | 0.011 (0.028) |
| In proportion to the peak rate (Kalra and Barkeshli, 2024) | W = 400 lr | 0.006 (0.028) | 0.004 (0.022) |
| Tuned per cell, the bound for a fitted law (Topollai and Choromanska, 2026) | best swept W | 0.000 (0.000) | 0.000 (0.000) |
| No warmup with QK-norm, tuned without it (the common belief) | 0 / best W | 0.127 (0.646) | 0.000 (0.000) |
| Tune with QK-norm on, reuse with it off (ours) | best W of the on sweep | 0.000 (0.000) | 0.003 (0.022) |

Table 2 scores five published ways to choose the warmup length, and the belief this paper tests, in both arms. No warmup, and a warmup of 1% of the run, lose 0.11-0.26 on average, about twice as much without QK-norm. The fixed 40 steps of Ma and Yarats (2021) lose 0.011-0.014, and a warmup proportional to the learning rate loses 0.004-0.006, worst cell 0.028. Dropping warmup because QK-norm is on, while keeping the tuned warmup for models without it, loses 0.127 on average. Reusing the QK-norm-on best length with QK-norm off loses 0.003 on average and 0.022 at worst, so a warmup sweep in one arm serves both.

## 4 Related work

**QK-norm and warmup as stability tools.** Wortsman et al. (2023) are the closest work: they show that QK-norm removes attention-logit growth and lowers learning-rate sensitivity, and that a longer warmup lowers it too, but they sweep warmup only with QK-norm on. We cross the two and find that they do not substitute for each other in the warmup length. Henry et al. (2020) introduced QK-norm and Dehghani et al. (2023) used it to train a 22B-parameter vision transformer; Anson and Aitchison (2025) control how fast attention logits change through per-weight learning rates instead.

**Why warmup helps and how long it should be.** Kosson et al. (2024) argue that warmup limits the size of early updates and reduce its need by controlling update size. Kalra and Barkeshli (2024) show that warmup mainly lets training tolerate a larger learning rate, which matches the growth of the best warmup with the learning rate seen here. Ma and Yarats (2021) give the untuned rule of 2/(1-beta2) steps for Adam. Topollai and Choromanska (2026) fit the best warmup as a function of peak learning rate and run length, with QK-norm not varied. Xiong et al. (2020) show that Pre-LN placement removes the need for warmup that Post-LN has; our models are Pre-LN and still need warmup at high learning rates.

## 5 Limits and open questions

- **Small scale.** 2-layer models with 92,384 and 238,016 parameters, 200 and 400 steps, one data set, CPU only, no GPU check. Wortsman et al. (2023) saw attention-logit growth only in larger models, so at larger width and depth QK-norm may move the best warmup where it does not here.
- **Single runs.** A 1% change in learning rate moves the loss by up to 0.011, so gaps under 0.01 are ties. Several low-rate curves are flat within that level, and the 400-step curve at lr 0.03 with QK-norm on jumps by up to 0.03 between neighbouring lengths.
- **Coarse grid.** Warmup lengths double (0, 5, 10, 20, 40, 80, 160), so "the same best warmup" means the same grid point; a shift smaller than a factor of two would not show. At 400 steps the longest common length, 80, is best at lr 0.1 and 0.2.
- **One cell against the main claim.** At 400 steps and lr 0.01, QK-norm on needs a 20-step warmup and QK-norm off needs none; the cell reproduces exactly and we do not know why.
- **Machine noise in the unstable corner.** At lr 0.2 with warmup 10 or less, two CPUs gave losses up to 0.07 apart. The costs there are large enough that no comparison changes, but single values are not exact.
- Open questions, each with the run that tests it and a pass bar, come with the code release.

## References

- Wortsman, M., Liu, P. J., Xiao, L., Everett, K., Alemi, A., Adlam, B., Co-Reyes, J. D., Gur, I., Kumar, A., Novak, R., Pennington, J., Sohl-Dickstein, J., Xu, K., Lee, J., Gilmer, J., and Kornblith, S. Small-scale proxies for large-scale Transformer training instabilities. ICLR 2024. arXiv:2309.14322.
- Kosson, A., Messmer, B., and Jaggi, M. Analyzing & reducing the need for learning rate warmup in GPT training. NeurIPS 2024. arXiv:2410.23922.
- Kalra, D. S. and Barkeshli, M. Why warmup the learning rate? Underlying mechanisms and improvements. NeurIPS 2024. arXiv:2406.09405.
- Ma, J. and Yarats, D. On the adequacy of untuned warmup for adaptive optimization. AAAI 2021. arXiv:1910.04209.
- Topollai, K. and Choromanska, A. Balancing early performance sacrifices with long-term gains: scaling learning-rate warmup duration across training horizons. arXiv:2609.33041, 2026.
- Biderman, S., Schoelkopf, H., Anthony, Q., et al. Pythia: A suite for analyzing large language models across training and scaling. ICML 2023. arXiv:2304.01373.
- Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., and Liu, T.-Y. On layer normalization in the transformer architecture. ICML 2020. arXiv:2002.04745.
- Franke, J. K. H., et al. Learning in compact spaces with approximately normalized transformers. arXiv:2505.22014, 2025.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
- Dehghani, M., Djolonga, J., Mustafa, B., et al. Scaling vision transformers to 22 billion parameters. ICML 2023. arXiv:2302.05442.
- Anson, B. and Aitchison, L. Controlling changes to attention logits. arXiv:2511.21377, 2025.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
