# 2026-11-29: Does balanced clip sampling bias the "vision adds to stats" test?

**Question.** `video.sample_for_video` picks clips "balanced across pitch types where possible". The Nov 5 real run got FF 228, SL 213 and CH 33 (48 / 45 / 7%), while Miller's actual 2025 mix is about FF 52%, SL 45%, CH 2%. The stats model is trained on every pitch, so its probabilities follow the real mix. The fusion models (concat, offset and stacked; #23, #24) are fit and scored on the sampled clips. Can that mismatch alone make "stats + vision" look better than "stats only"?

## Findings

1. **This is prior-probability shift, and it pays the fused models for free.**
   When class frequencies differ between the data a model was calibrated on and the data it is scored on, but p(x | class) stays the same, the posterior is off by a known factor. The fix is p′(c | x) ∝ p(c | x) · q_c / p_c, where p is the training mix and q the new one (Saerens, Latinne & Decaestecker, 2002; Elkan, 2001). Moreno-Torres et al. (2012) list this as the simplest kind of dataset shift. In our setup:
   - the stats prior is calibrated to the real mix p and never sees the clip sample;
   - every fused model is trained on the clip sample q, through tree leaf values or the logistic regression's intercepts, so each can learn the q/p correction as a per-class constant;
   - so part of `delta_logloss` (stats only − fused) can be the fused model learning "changeups are 3.5× more common in this sample", with no information from the pixels or pose.

2. **The size of that free gain is comparable to the vision effect we are trying to measure.**
   If the prior were the same for every pitch, the best log-loss gain from re-weighting it to the sample mix is KL(q ‖ p).
   - With all three classes: q = (0.481, 0.449, 0.070) and p = (0.525, 0.455, 0.020), giving **0.039 nats per pitch**.
   - For FF vs SL only, the mix is close to the real one, and the gain is only 0.0007 nats.

   For comparison, the Nov 9 simulation put a realistic vision gain (or loss) at about 0.01 nats. So on the three-class fusion, a correctly specified test could report a "significant" vision gain that is mostly a prevalence correction. The real stats prior is not constant, so 0.039 is an approximate upper bound, not an exact number. The point is that it is the same order of magnitude as the effect.

3. **Glove AUCs are mostly safe, with one wrinkle.** AUC does not depend on class prevalence, so FF vs SL is unaffected. FF vs rest is affected in a different way: "rest" is about 13% changeups in the sample but about 4% in reality, so it is a different negative class from Miller's real non-fastballs. Read FF vs rest as "FF vs the sampled mix" or re-weight it.

4. **The fixes are cheap.** Either one removes the free gain:
   - *Shift the prior to the sample mix before fusion:* log p′ = log p + log(q_c / p_c), then renormalize. Use p′ both as the stats-only baseline and as the prior that the offset and stacked models get. Then `delta_logloss` compares like with like.
   - *Or re-weight the evaluation to the real mix:* weight each clip by p_c / q_c when averaging log loss and accuracy (and inside the game bootstrap). This answers "would vision help on Miller's real pitch stream", which is the claim the paper wants.

   The first fix is simpler and keeps the current numbers interpretable. The second fix is closer to how a scouting tool would be used. Reporting both is best, and the gap between them is itself informative.

## Concrete suggestions for the repo

- **Prevalence-corrected fusion baseline.** In `fit_fusion`, compute the sample class mix q from `y` and the stats model's training mix p, and add `stats_only_shifted` (prior adjusted by q/p). Compute `delta_logloss` against it as well as against the raw prior. Add an option to weight the metrics by p_c / q_c. Report q, p and KL(q ‖ p) in the fusion output so the reader can see how large the free gain could be. → #47.
- **Paper (#7/#8).** In methods, state that clips were sampled balanced by pitch type, and that the fusion comparison corrects the stats prior for that sampling. Describe FF vs rest as a comparison against the sampled mix.

## Sources

- Saerens, M., Latinne, P., & Decaestecker, C. (2002). *Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure.* Neural Computation 14(1), 21–41. (I did not reread it this run.)
- Elkan, C. (2001). *The foundations of cost-sensitive learning.* Proceedings of IJCAI 2001, 973–978. (Cited for the prior-correction formula; I did not reread it this run.)
- Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). *A unifying view on dataset shift in classification.* Pattern Recognition 45(1), 521–530. (I did not reread it this run.)
- Numbers: clip counts and real mix from project records of the Nov 5 run (FF 228, SL 213, CH 33; 2025 mix FF 52%, SL 45%, CH 2%, 964 pitches). KL computed in this note. Code: `pitchscout/video.py` (`sample_for_video`) and `pitchscout/fusion.py` (`fit_fusion`, delta_logloss). Earlier note: 2026-11-09-does-vision-add-to-stats.md.
