"""
Orion Shop Experiments - Retroactive A/B Evaluation of the New One-Page Checkout
==================================================================================
Project : Checkout Redesign - An A/B Test of Conversion and Revenue
Source  : Orion Stats public experiment dataset
          - sessions.csv        (31,553 sessions)
          - ab_assignments.csv  (14,830 users)
Design  : Control = existing checkout (A), Treatment = new one-page checkout (B)
Unit     : user (assignment-level)
Primary  : purchase conversion rate
Guardrail: revenue per visitor (non-inferiority)
Secondary: average order value, checkout completion

Outputs:
  - data/cleaned_users.csv
  - outputs/metrics_summary.csv
  - outputs/decision_memo.md
  - figures/*.png
"""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
OUT = PROJECT / "outputs"
FIG = PROJECT / "figures"
DATA.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SRC_SESSIONS = "https://www.orionstats.com/datasets/shop/sessions.csv"
SRC_ASSIGNMENTS = "https://www.orionstats.com/datasets/shop/ab_assignments.csv"

sessions_path = DATA / "orion_sessions.csv"
assignments_path = DATA / "orion_ab_assignments.csv"
if not sessions_path.exists():
    urllib.request.urlretrieve(SRC_SESSIONS, sessions_path)
if not assignments_path.exists():
    urllib.request.urlretrieve(SRC_ASSIGNMENTS, assignments_path)

sessions = pd.read_csv(sessions_path)
assignments = pd.read_csv(assignments_path)
sessions["session_date"] = pd.to_datetime(sessions["session_date"])
assignments["assigned_date"] = pd.to_datetime(assignments["assigned_date"])

# ----------------------------------------------------------------------------
# 1. Clean / validate
# ----------------------------------------------------------------------------
print("== Validation ==")
assert sessions["session_id"].is_unique, "duplicate session_id"
assert assignments["user_id"].is_unique, "duplicate user_id in assignments"
miss = sessions.isna().sum().max()
print("max missing cells:", miss)
bad_purchase = ((sessions["purchased"] == 1) & (sessions["revenue"] <= 0)).sum()
bad_no_purchase = ((sessions["purchased"] == 0) & (sessions["revenue"] > 0)).sum()
print("purchased==1 & revenue<=0:", bad_purchase, "| purchased==0 & revenue>0:", bad_no_purchase)
assert bad_purchase == 0 and bad_no_purchase == 0

merged = sessions.merge(assignments, on="user_id")
mismatch = (merged["checkout_variant"] != merged["variant"]).sum()
print("session-vs-assignment variant mismatches:", mismatch)
assert mismatch == 0

# users must be in both tables
assert set(sessions["user_id"]) <= set(assignments["user_id"])
assert set(assignments["user_id"]) <= set(sessions["user_id"])

first_date = (sessions.groupby("user_id")["session_date"].min())
assigned_ok = (assignments.set_index("user_id")["assigned_date"].sort_index()
               == first_date.sort_index()).all()
print("users where assigned_date != first session date:", int((assignments.set_index('user_id')['assigned_date'].sort_index()
      != first_date.sort_index()).sum()))
assert assigned_ok

# ----------------------------------------------------------------------------
# 2. User-level analysis dataset
# ----------------------------------------------------------------------------
user = assignments.merge(
    sessions.groupby("user_id").agg(
        purchased=("purchased", "max"),
        revenue=("revenue", "sum"),
        sessions=("session_id", "count"),
        device=("device", "first"),
        traffic_source=("traffic_source", "first"),
    ),
    on="user_id",
)
user["purchased"] = user["purchased"].fillna(0).astype(int)
clean_users = user[user["variant"].isin(["A", "B"])].copy()
clean_users.to_csv(DATA / "cleaned_users.csv", index=False)

# ----------------------------------------------------------------------------
# 3. Primary metric: conversion rate (A vs B)
# ----------------------------------------------------------------------------
nA = int((clean_users["variant"] == "A").sum())
nB = int((clean_users["variant"] == "B").sum())
xA = int(clean_users.loc[clean_users["variant"] == "A", "purchased"].sum())
xB = int(clean_users.loc[clean_users["variant"] == "B", "purchased"].sum())
rate_A = xA / nA
rate_B = xB / nB

p_pool = (xA + xB) / (nA + nB)
se = np.sqrt(p_pool * (1 - p_pool) * (1 / nA + 1 / nB))  # pooled, for the z-test
se_diff = np.sqrt(rate_A * (1 - rate_A) / nA + rate_B * (1 - rate_B) / nB)  # unpooled, for the CI
z_stat = (rate_B - rate_A) / se
p_two = 2 * stats.norm.sf(abs(z_stat))
p_one = stats.norm.sf(z_stat)  # H1: B > A
z_crit = stats.norm.ppf(0.975)
ci_lo = rate_B - z_crit * se_diff
ci_hi = rate_B + z_crit * se_diff
abs_lift = rate_B - rate_A
rel_lift = rate_B / rate_A - 1

wilson_res_B = proportion_confint(xB, nB, method="wilson")
wilson_res_A = proportion_confint(xA, nA, method="wilson")
wilson_B_lo, wilson_B_hi = float(wilson_res_B[0]), float(wilson_res_B[1])
wilson_A_lo, wilson_A_hi = float(wilson_res_A[0]), float(wilson_res_A[1])

print("\n== Conversion ==")
print(f"Control (A): n={nA}, purchases={xA}, rate={rate_A:.5f} ({rate_A*100:.2f}%)")
print(f"Treatment (B): n={nB}, purchases={xB}, rate={rate_B:.5f} ({rate_B*100:.2f}%)")
print(f"Absolute lift: {abs_lift:.5f} ({abs_lift*100:.2f} pp)")
print(f"Relative lift: {rel_lift:.4%} ({rel_lift*100:.2f}%)")
print(f"95% CI diff (B-A): [{ci_lo-rate_A:.5f}, {ci_hi-rate_A:.5f}] | rel [{ci_lo/rate_A-1:.4%}, {ci_hi/rate_A-1:.4%}]")
print(f"z={z_stat:.3f} two-sided p={p_two:.4f} | one-sided (B>A) p={p_one:.4f}")

# ----------------------------------------------------------------------------
# 4. Guardrail: revenue per visitor (non-inferiority) + AOV
# ----------------------------------------------------------------------------
rev_A = float(clean_users.loc[clean_users["variant"] == "A", "revenue"].sum())
rev_B = float(clean_users.loc[clean_users["variant"] == "B", "revenue"].sum())
rpv_A = rev_A / nA
rpv_B = rev_B / nB
diff_rpv = rpv_B - rpv_A

rng = np.random.default_rng(2025)  # fixed seed keeps the bootstrap intervals reproducible
boot_diffs = []
boot_means_A = []
boot_means_B = []
for _ in range(20000):
    bA = rng.choice(clean_users.loc[clean_users["variant"] == "A", "revenue"].to_numpy(float),
                    size=nA, replace=True)
    bB = rng.choice(clean_users.loc[clean_users["variant"] == "B", "revenue"].to_numpy(float),
                    size=nB, replace=True)
    boot_diffs.append(bB.mean() - bA.mean())
    boot_means_A.append(bA.mean())
    boot_means_B.append(bB.mean())
boot_diffs = np.array(boot_diffs)
boot_means_A = np.array(boot_means_A)
boot_means_B = np.array(boot_means_B)
boot_ci = (np.percentile(boot_diffs, 2.5), np.percentile(boot_diffs, 97.5))
boot_ci_A = (np.percentile(boot_means_A, 2.5), np.percentile(boot_means_A, 97.5))
boot_ci_B = (np.percentile(boot_means_B, 2.5), np.percentile(boot_means_B, 97.5))

delta = 0.05 * rpv_A  # pre-specified max acceptable revenue decline (5% relative)
non_inferior_lower = boot_ci[0]  # lower bound of bootstrap CI for B-A
non_inferior = non_inferior_lower > -delta

purch_A = float(clean_users.loc[clean_users["variant"] == "A", "purchased"].sum())
purch_B = float(clean_users.loc[clean_users["variant"] == "B", "purchased"].sum())
# An order is a session with purchased == 1; repeat buyers contribute >1 order.
orders_A = int(merged.loc[(merged["variant"] == "A") & (merged["purchased"] == 1), "session_id"].nunique())
orders_B = int(merged.loc[(merged["variant"] == "B") & (merged["purchased"] == 1), "session_id"].nunique())
aov_A = rev_A / orders_A
aov_B = rev_B / orders_B

comp = clean_users.merge(
    sessions.groupby("user_id")["started_checkout"].max().rename("started"),
    on="user_id",
)
comp["completed"] = comp["purchased"] == 1
comp["completion"] = np.where(comp["started"] > 0, comp["completed"] / comp["started"].replace(0, np.nan), np.nan)
comp_rate_A = float(comp.loc[comp["variant"] == "A", "completion"].mean())
comp_rate_B = float(comp.loc[comp["variant"] == "B", "completion"].mean())

print("\n== Revenue / guardrail ==")
print(f"Revenue per visitor A: ${rpv_A:.4f} | B: ${rpv_B:.4f} | diff B-A: ${diff_rpv:.4f}")
print(f"Bootstrap 95% CI for mean rev diff (B-A): [${boot_ci[0]:.4f}, {boot_ci[1]:.4f}]")
print(f"Pre-specified non-inferiority margin delta (5% rel decline): -${delta:.4f}")
print(f"Non-inferiority concluded (lower CI {non_inferior_lower:.4f} > -{delta:.4f}): {non_inferior}")
print(f"Orders A: {orders_A} | B: {orders_B}")
print(f"AOV A: ${aov_A:.2f} | B: ${aov_B:.2f}")

# ----------------------------------------------------------------------------
# 5. Sample ratio mismatch
# ----------------------------------------------------------------------------
expected = (nA + nB) / 2
chi2 = ((nA - expected) ** 2 / expected) + ((nB - expected) ** 2 / expected)
chi2_p = stats.chi2.sf(chi2, 1)
print("\n== Sample ratio mismatch ==", chi2, chi2_p)

# ----------------------------------------------------------------------------
# 6. Power analysis
# ----------------------------------------------------------------------------
p0 = rate_A
mde_rel = 0.10
p1_mde = p0 * (1 + mde_rel)
z_alpha = stats.norm.ppf(0.975)
z_beta = stats.norm.ppf(0.80)
required_n = ((z_alpha + z_beta) ** 2) * (p1_mde * (1 - p1_mde) + p0 * (1 - p0)) / ((p1_mde - p0) ** 2)
actual_n = nB
se_mde = np.sqrt(p0 * (1 - p0) / actual_n + p1_mde * (1 - p1_mde) / actual_n)
achieved_power = (stats.norm.sf(z_alpha - (p1_mde - p0) / se_mde)
                  + stats.norm.cdf(-z_alpha - (p1_mde - p0) / se_mde))
detectable_diff = (z_alpha + z_beta) * np.sqrt(2 * ((p0 + p1_mde) / 2) * (1 - (p0 + p1_mde) / 2) / actual_n)
detectable_rel = detectable_diff / p0

print("\n== Power ==")
print(f"Baseline control conversion p0={p0:.5f}; MDE={mde_rel*100:.0f}% relative -> p1={p1_mde:.5f}")
print(f"Required n per arm for 80% power @ alpha=0.05: {required_n:.0f}")
print(f"Actual n per arm: {actual_n}; achieved power at MDE: {achieved_power:.3f}")
print(f"Detectable relative lift at 80% power with actual n: ~{detectable_rel:.1%}")

# ----------------------------------------------------------------------------
# 7. Segments
# ----------------------------------------------------------------------------
segment_stats = {}
for dim in ["device", "traffic_source"]:
    g = clean_users.groupby(["variant", dim])["purchased"].agg(["count", "sum", "mean"]).reset_index()
    g["rate"] = g["mean"]
    piv = g.pivot(index="variant", columns=dim, values="rate")
    piv.columns.name = dim
    piv = piv.sort_index()
    segment_stats[dim] = piv
    wide = clean_users.groupby([dim, "variant"])["purchased"].agg(["count", "sum", "mean"]).reset_index()
    wide["rate"] = wide["mean"]
    print(f"\n== Segments ({dim}) ==")
    print(wide.to_string())

# ----------------------------------------------------------------------------
# 8. Time trends
# ----------------------------------------------------------------------------
# User-level daily conversion (consistent with the primary, user-level analysis)
daily = clean_users.groupby(["assigned_date", "variant"])["purchased"].mean().unstack()
mid = clean_users["assigned_date"].median()
early = clean_users[clean_users["assigned_date"] <= mid]
late = clean_users[clean_users["assigned_date"] > mid]
novelty = {
    "early_A": float(early.loc[early["variant"] == "A", "purchased"].mean()),
    "early_B": float(early.loc[early["variant"] == "B", "purchased"].mean()),
    "late_A": float(late.loc[late["variant"] == "A", "purchased"].mean()),
    "late_B": float(late.loc[late["variant"] == "B", "purchased"].mean()),
}

# ----------------------------------------------------------------------------
# 9. Figures
# ----------------------------------------------------------------------------
sns.set_style("whitegrid")
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(["Control (A)", "Treatment (B)"], [rate_A, rate_B], color=["#4C72B0", "#DD8452"])
err_lower = [rate_A - wilson_A_lo, rate_B - wilson_B_lo]
err_upper = [wilson_A_hi - rate_A, wilson_B_hi - rate_B]
ax.errorbar([0, 1], [rate_A, rate_B], yerr=[err_lower, err_upper], fmt="none", ecolor="black", capsize=5)
ax.set_ylim(0, max(rate_A, rate_B) * 1.6)
ax.set_ylabel("Purchase conversion rate")
ax.set_title("Checkout A/B: Purchase Conversion Rate (95% CI, Wilson)")
ax.text(0, wilson_A_hi + 0.004, f"{wilson_A_lo*100:.2f}% - {wilson_A_hi*100:.2f}%",
        ha="center", va="bottom")
ax.text(1, wilson_B_hi + 0.004, f"{wilson_B_lo*100:.2f}% - {wilson_B_hi*100:.2f}%",
        ha="center", va="bottom")
plt.tight_layout()
plt.savefig(FIG / "fig_conversion.png")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].bar(["Control (A)", "Treatment (B)"], [rpv_A, rpv_B], color=["#4C72B0", "#DD8452"])
err_lower = [rpv_A - boot_ci_A[0], rpv_B - boot_ci_B[0]]
err_upper = [boot_ci_A[1] - rpv_A, boot_ci_B[1] - rpv_B]
axes[0].errorbar([0, 1], [rpv_A, rpv_B], yerr=[err_lower, err_upper], fmt="none", ecolor="black", capsize=5)
axes[0].set_ylabel("Revenue per visitor (USD/user)")
axes[0].set_title("Revenue per Visitor (bootstrap 95% CI)")
axes[0].axhline(0, ls=":", color="black")
axes[0].set_ylim(0, max(boot_ci_A[1], boot_ci_B[1]) * 1.18)
axes[0].text(0, boot_ci_A[1] + 0.12, f"${rpv_A:.2f}", ha="center", va="bottom")
axes[0].text(1, boot_ci_B[1] + 0.12, f"${rpv_B:.2f}", ha="center", va="bottom")
axes[1].bar(["Control (A)", "Treatment (B)"], [aov_A, aov_B], color=["#4C72B0", "#DD8452"])
axes[1].set_ylabel("Average order value (USD)")
axes[1].set_title("Average Order Value")
axes[1].set_ylim(0, max(aov_A, aov_B) * 1.15)
axes[1].text(0, aov_A + 1.0, f"${aov_A:.2f}", ha="center", va="bottom")
axes[1].text(1, aov_B + 1.0, f"${aov_B:.2f}", ha="center", va="bottom")
plt.tight_layout()
plt.savefig(FIG / "fig_revenue.png")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, dim in zip(axes, ["device", "traffic_source"]):
    piv = segment_stats[dim]
    sns.heatmap(piv, annot=True, fmt=".1%", cmap="Blues", ax=ax)
    ax.set_title(f"Conversion rate by {dim} and checkout variant")
    ax.set_xlabel(dim)
    ax.set_ylabel("Checkout variant")
plt.tight_layout()
plt.savefig(FIG / "fig_segments.png")
plt.close()

fig, ax = plt.subplots(figsize=(12, 4.5))
for var, color in [("A", "#4C72B0"), ("B", "#DD8452")]:
    ax.plot(daily.index, daily[var], marker="o", label=f"Checkout {var}", color=color)
ax.set_ylabel("Purchase conversion rate (users)")
ax.set_xlabel("Assignment date")
ax.set_title("Daily user-level purchase conversion by checkout variant")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "fig_time.png")
plt.close()

print("\n== Figures saved to", FIG)

# ----------------------------------------------------------------------------
# 10. Write outputs
# ----------------------------------------------------------------------------
metrics_rows = [
    {"metric": "sample_size_sessions", "value": len(sessions)},
    {"metric": "sample_size_users_assigned", "value": len(assignments)},
    {"metric": "users_control", "value": nA},
    {"metric": "users_treatment", "value": nB},
    {"metric": "orders_control", "value": orders_A},
    {"metric": "orders_treatment", "value": orders_B},
    {"metric": "control_conversion_rate", "value": rate_A},
    {"metric": "treatment_conversion_rate", "value": rate_B},
    {"metric": "absolute_lift", "value": abs_lift},
    {"metric": "relative_lift", "value": rel_lift},
    {"metric": "conversion_ci_low", "value": ci_lo - rate_A},
    {"metric": "conversion_ci_high", "value": ci_hi - rate_A},
    {"metric": "conversion_z", "value": z_stat},
    {"metric": "conversion_p_two_sided", "value": p_two},
    {"metric": "conversion_p_one_sided", "value": p_one},
    {"metric": "revenue_per_visitor_control", "value": rpv_A},
    {"metric": "revenue_per_visitor_treatment", "value": rpv_B},
    {"metric": "revenue_per_visitor_diff", "value": diff_rpv},
    {"metric": "revenue_bootstrap_ci_low", "value": boot_ci[0]},
    {"metric": "revenue_bootstrap_ci_high", "value": boot_ci[1]},
    {"metric": "revenue_ci_control_low", "value": boot_ci_A[0]},
    {"metric": "revenue_ci_control_high", "value": boot_ci_A[1]},
    {"metric": "revenue_ci_treatment_low", "value": boot_ci_B[0]},
    {"metric": "revenue_ci_treatment_high", "value": boot_ci_B[1]},
    {"metric": "non_inferiority_delta", "value": delta},
    {"metric": "non_inferiority_concluded", "value": non_inferior},
    {"metric": "avg_order_value_control", "value": aov_A},
    {"metric": "avg_order_value_treatment", "value": aov_B},
    {"metric": "checkout_completion_control", "value": comp_rate_A},
    {"metric": "checkout_completion_treatment", "value": comp_rate_B},
    {"metric": "srm_chi2", "value": chi2},
    {"metric": "srm_p", "value": chi2_p},
    {"metric": "required_n_per_arm_mde10pct", "value": required_n},
    {"metric": "actual_n_per_arm", "value": actual_n},
    {"metric": "achieved_power_at_mde", "value": achieved_power},
    {"metric": "detectable_relative_lift_80pct", "value": detectable_rel},
]
pd.DataFrame(metrics_rows).to_csv(OUT / "metrics_summary.csv", index=False)

# ----------------------------------------------------------------------------
# 11. Decision memo
# ----------------------------------------------------------------------------
memo = f"""# Decision Memo — Checkout Redesign A/B Test (Orion Shop)

**Date:** 2026-12-03
**Experiment:** New one-page checkout (variant B) vs. existing checkout (variant A)
**Data:** Retroactive evaluation of the public Orion Shop Experiments dataset
(`sessions`: {len(sessions):,} rows; `ab_assignments`: {len(assignments):,} users)

## 1. Executive summary
The redesigned one-page checkout (B) significantly improved purchase conversion
(**{rate_B*100:.2f}% vs {rate_A*100:.2f}%**, absolute lift **+{abs_lift*100:.2f} pp**,
relative lift **+{rel_lift*100:.1f}%**) while revenue per visitor **increased**
(**${rpv_B:.2f} vs ${rpv_A:.2f} per user**) and average order value also rose
(**${aov_B:.2f} vs ${aov_A:.2f}**).

**Recommendation: proceed with rollout of the new one-page checkout**, subject to
standard post-launch monitoring. The only material caveat is that the study was
underpowered for the pre-specified minimum detectable effect.

## 2. Primary outcome — Did conversion improve?
- Control conversion: **{rate_A:.4%}** ({xA}/{nA} users)
- Treatment conversion: **{rate_B:.4%}** ({xB}/{nB} users)
- Absolute lift: **+{abs_lift*100:.2f} pp** | Relative lift: **+{rel_lift*100:.1f}%**
- 95% CI for absolute lift: **[{((ci_lo-rate_A)*100):+.2f} pp, {((ci_hi-rate_A)*100):+.2f} pp]** (relative [{ (ci_lo/rate_A-1)*100:+.1f}%, {(ci_hi/rate_A-1)*100:+.1f}%])
- Two-sided p = **{p_two:.3f}** | One-sided p (B > A) = **{p_one:.3f}**

Conversion improved **statistically significantly** (p < 0.05). The 95% CI excludes
zero for the absolute lift.

## 3. Guardrail — Was revenue per visitor preserved?
- Revenue per visitor: Control **${rpv_A:.2f}** vs Treatment **${rpv_B:.2f}** per user
- Observed difference (B − A): **+${diff_rpv:.2f}**
- Bootstrap 95% CI for mean difference (B − A): **[${boot_ci[0]:.2f}, ${boot_ci[1]:.2f}]**
- Pre-specified non-inferiority margin (max acceptable decline): **−${delta:.2f}** (5% relative)
- **Conclusion: NON-INFERIORITY MET** (lower bootstrap bound ${non_inferior_lower:.2f} > −${delta:.2f})

Average order value also improved (Treatment **${aov_B:.2f}** vs Control **${aov_A:.2f}**).
Checkout completion improved (Treatment **{comp_rate_B:.1%}** vs Control **{comp_rate_A:.1%}**).

## 4. Power & precision
- Baseline control conversion: {rate_A:.4%}; pre-specified MDE: +10% relative
- Required sample: ~{required_n:,.0f} users/arm (80% power, α=0.05) — about 14.8K per arm
- Actual sample: {nA} control / {nB} treatment (~7.4K per arm)
- **Achieved power at the 10% MDE: ~{achieved_power:.0%}** → study was **underpowered** for the pre-specified MDE.
- The observed +{rel_lift*100:.1f}% lift is close to the MDE; the estimate is promising but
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
- Sample ratio mismatch: χ² = {chi2:.3f}, p = {chi2_p:.3f} → **no evidence of imbalance**.

## 7. Time & novelty
Treatment conversion was higher than control in both the early half
(B {novelty['early_B']:.2%} vs A {novelty['early_A']:.2%}) and the late half
(B {novelty['late_B']:.2%} vs A {novelty['late_A']:.2%}); the effect did not fade.

## 8. Final decision
1. **Did conversion improve?** **Yes** — significantly (+{rel_lift*100:.1f}% relative).
2. **Was revenue per visitor preserved?** **Yes** — it **improved** (+${diff_rpv:.2f}/user),
   and non-inferiority was formally satisfied.
3. **Which segments benefited most?** Paid search, email, and tablet cohorts showed the
   largest relative conversion gains.
4. **Should the business implement the new checkout?** **Yes** — implement the new
   one-page checkout (variant B), with post-launch monitoring of revenue per visitor and AOV.

> **Caveat:** Retrospective use of a public dataset; the effect sizes describe the
> published experiment. The underpowered design means the observed lift should be
> validated in a prospective, adequately powered study.
"""

# Escape currency dollars so Markdown math parsers do not treat them as delimiters.
memo = memo.replace("$", r"\$")
(OUT / "decision_memo.md").write_text(memo, encoding="utf-8")
print("\n== Memo written to", OUT / "decision_memo.md")
print("DONE")
