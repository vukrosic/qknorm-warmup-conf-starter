# Closest published work

Closest paper: Wortsman et al. 2023 (arXiv 2309.14322, Small-scale proxies for large-scale Transformer training instabilities): QK-layernorm lowers learning-rate sensitivity, and a longer warmup lowers it too; but their warmup sweep keeps QK-layernorm on in every model, so the two fixes are never crossed.

Also close: Kosson et al. 2024 (arXiv 2410.23922, Analyzing and Reducing the Need for Learning Rate Warmup in GPT Training): warmup helps by limiting the size of early updates; no QK-norm on/off grid. Xiong et al. 2020 (arXiv 2002.04745): Pre-LN removes the need for warmup that Post-LN has (layer norm placement, not QK-norm). Franke et al. 2025 (arXiv 2505.22014): a normalized transformer that trains without warmup, compared with a QK-norm GPT. Topollai and Choromanska 2026: best warmup grows with the peak learning rate, QK-norm not varied.

Verdict: PARTLY KNOWN. Both fixes are known stability tools; no paper found measures the best warmup length at each learning rate with QK-norm on and off in the same model.

Gap this starter takes: the crossed grid. For each learning rate, the best warmup length and the loss a warmup saves, with QK-norm on and with it off, at matched settings (2-layer Muon models, 92k-238k parameters, 200 and 400 steps).
