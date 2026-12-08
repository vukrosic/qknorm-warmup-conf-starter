# Open questions

Each run below takes 3-10 s on a laptop CPU at width 64 and 200 steps. Base command (add the flags listed):

    python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 2 --heads 2 --seq 64 --batch 16 --steps 200 --sched cos --eval_tokens 131072 --out runs/new.jsonl

1. **Depth.** Repeat the lr 0.1 and 0.2 warmup sweeps (--warmup_steps 0 10 20 40 80 160, --qk_norm 1 and 0) at --layers 4 and 8. Attention-logit growth compounds with depth; if the two best warmups split apart there, the claim has a depth limit. Pass bar: best warmups within one grid step of each other.
2. **Width.** The same sweeps at --d 128 and --d 256 (heads of size 64). Wortsman et al. saw logit growth worsen with size. Does QK-norm's saving at warmup 0 grow with width while the best length stays put?
3. **Is the warmup's job at high learning rates the attention logits?** Run --diag 1 at lr 0.2, warmup 0 and 80, QK-norm off, and log the largest attention logit over the first 40 steps. If logits blow up only at warmup 0, QK-norm should remove the whole cost of no warmup; it removes about half, so look for the other half in the MLP and head updates (--weight_stats 1).
4. **Longer runs.** --steps 800 and 1600 at lr 0.1 with warmup 0-320. Does the best warmup stay a fixed number of steps, a fixed share of the run, or follow the run-length law of Topollai and Choromanska (2026), and does it stay equal in the two arms?
5. **Past the stability edge.** --lr 0.4 and 0.8 with warmup 40-320. Without QK-norm a model eventually diverges at any warmup; is there a learning rate where QK-norm on still trains and the best warmup with QK-norm off is longer?
6. **Nonzero warmup start.** --warmup_start 0.1 (start at 10% of the peak, after Kalra and Barkeshli 2024) at lr 0.1 and 0.2. Does a nonzero start remove QK-norm's saving at warmup 0?
7. **Warm up only one optimizer group.** --warmup_on muon and --warmup_on adam, QK-norm on and off, lr 0.2. If the Muon-only warmup gives the same best length in both arms, the warmup length is set by the hidden matrices, not by attention logits.
8. **Batch size.** --batch 32 and 64 at lr 0.1 and 0.2. Reused QK-norm-on sweeps already exist at both batch sizes (warmup-length pack); only the QK-norm-off half is missing.
9. **The one cell that goes the other way.** At 400 steps and lr 0.01 the QK-norm model needs a 20-step warmup (0.057 lost without) and the model without QK-norm needs none, and the QK-norm model is 0.12 better there. Sweep --steps 400 800 at lr 0.005-0.03, warmup 0-40, both arms, with --diag 1: does the learned QK-norm gain grow early and need the ramp, while plain attention logits stay small at this rate?
