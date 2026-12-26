# v59: equal-size bounded residual adapters

Freeze all original v0.3 dual parameters and input normalization. Add a
166→32→3 adapter to logits; final layer exactly zero initially, with each
logit correction bounded by tanh to ±1. Compare measured uncertainty input
versus the same 166-D network with last 15 inputs masked to zero. Both
have 5,443 trainable parameters, 6,000 fit labels, identical seed,
35 epochs, 1,295 AdamW updates each. Weighted cross entropy plus
0.35 mean squared logit correction. Initialization reproduces the
original predictions exactly. The original base is never optimized.
Loss (includes penalty): fused 0.14964→0.12968; uncertainty
0.14967→0.12860. Total **2,590 actual updates**.

Compare frozen original, frozen recalibrated, and both adapters.
Unchanged calibration risk criteria: pooled Wilson upper and maximum
scene empirical false support ≤2.5% for unsafe and unknown separately.
Calibration chooses confidence-only threshold .98 for all three
recalibrated arms; original measured geometry gate and .97 retained as
frozen comparator. Calibration nominal/stress recall respectively:
original 61.63/40.49%, recalibrated 51.87/31.44%, fused residual
46.79/27.43%, uncertainty residual 48.13/27.04%. No retuning on test.

Method inspiration, not reproduction: Li & Hoiem,
[Learning without Forgetting](https://arxiv.org/abs/1606.09282);
Rebuffi et al., [Learning multiple visual domains with residual
adapters](https://arxiv.org/abs/1705.08045). We freeze a prior and learn
a small bounded output change, not the papers' original network or
distillation procedures. Geometric labels and clustered scenes do not
provide a formal conformal or physical safety guarantee.
