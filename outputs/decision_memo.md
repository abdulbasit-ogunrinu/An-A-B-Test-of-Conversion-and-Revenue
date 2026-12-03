# Decision Memo — Checkout Redesign A/B Test (Orion Shop)

**Date:** 2026-12-03
**Experiment:** New one-page checkout (variant B) vs. existing checkout (variant A)
**Data:** Retroactive evaluation of the public Orion Shop Experiments dataset
(`sessions`: 31,553 rows; `ab_assignments`: 14,830 users)

## 1. Executive summary
The redesigned one-page checkout (B) significantly improved purchase conversion
(**11.11% vs 9.97%**, absolute lift **+1.14 pp**,
relative lift **+11.4%**) while revenue per visitor **increased**
(**\$6.66 vs \$5.76 per user**) and average order value also rose
(**\$57.59 vs \$55.48**).

**Recommendation: proceed with rollout of the new one-page checkout**, subject to
standard post-launch monitoring. The only material caveat is that the study was
underpowered for the pre-specified minimum detectable effect.

## 2. Primary outcome — Did conversion improve?
- Control conversion: **9.9689%** (737/7393 users)
- Treatment conversion: **11.1066%** (826/7437 users)
- Absolute lift: **+1.14 pp** | Relative lift: **+11.4%**
- 95% CI for absolute lift: **[+0.15 pp, +2.13 pp]** (relative [+1.5%, +21.3%])
- Two-sided p = **0.024** | One-sided p (B > A) = **0.012**

Conversion improved **statistically significantly** (p < 0.05). The 95% CI excludes
zero for the absolute lift.

## 3. Guardrail — Was revenue per visitor preserved?
- Revenue per visitor: Control **\$5.76** vs Treatment **\$6.66** per user
- Observed difference (B − A): **+\$0.90**
- Bootstrap 95% CI for mean difference (B − A): **[\$0.19, \$1.60]**
- Pre-specified non-inferiority margin (max acceptable decline): **−\$0.29** (5% relative)
- **Conclusion: NON-INFERIORITY MET** (lower bootstrap bound \$0.19 > −\$0.29)

Average order value also improved (Treatment **\$57.59** vs Control **\$55.48**).
Checkout completion improved (Treatment **66.5%** vs Control **60.4%**).

## 4. Power & precision
- Baseline control conversion: 9.9689%; pre-specified MDE: +10% relative
- Required sample: ~14,799 users/arm (80% power, α=0.05) — about 14.8K per arm
- Actual sample: 7393 control / 7437 treatment (~7.4K per arm)
- **Achieved power at the 10% MDE: ~51%** → study was **underpowered** for the pre-specified MDE.
- The observed +11.4% lift is close to the MDE; the estimate is promising but
  should be confirmed with a follow-up powered study.

## 5. Segments
Treatment conversion was higher in every device segment and in the organic,
paid_search, social, and email traffic sources. Largest relative gains:
paid_search (~+29%), email (~+25%), tablet (~+41%). Direct was marginally lower
(9.77% vs 10.32%, −5.3% relative).

## 6. Data integrity & threats
- No missing values; purchase/revenue consistency checks passed.
- Variant consistent between assignments and sessions for all users.
- Assignment coverage complete (all session users assigned; assigned users had sessions).
- Sample ratio mismatch: χ² = 0.131, p = 0.718 → **no evidence of imbalance**.

## 7. Time & novelty
Treatment conversion was higher than control in both the early half
(B 12.81% vs A 11.81%) and the late half
(B 9.29% vs A 8.00%); the effect did not fade.

## 8. Final decision
1. **Did conversion improve?** **Yes** — significantly (+11.4% relative).
2. **Was revenue per visitor preserved?** **Yes** — it **improved** (+\$0.90/user),
   and non-inferiority was formally satisfied.
3. **Which segments benefited most?** Paid search, email, and tablet cohorts showed the
   largest relative conversion gains.
4. **Should the business implement the new checkout?** **Yes** — implement the new
   one-page checkout (variant B), with post-launch monitoring of revenue per visitor and AOV.

> **Caveat:** Retrospective use of a public dataset; the effect sizes describe the
> published experiment. The underpowered design means the observed lift should be
> validated in a prospective, adequately powered study.
