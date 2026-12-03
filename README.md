# Evaluating a Checkout Redesign: An A/B Test of Conversion and Revenue

**Project category:** Product Analytics | Experimentation | Statistical Inference

This project retrospectively evaluates a publicly available A/B test from the
**Orion Shop Experiments** dataset: a fictional online shop's test of a redesigned,
one-page checkout (variant **B**) against the existing checkout (variant **A**).

> **Note on framing:** This is a *retrospective, descriptive-analytical* evaluation of a
> public experiment. It does not claim that the experiment was designed or run by the
> project team. The methodology, hypotheses, and statistical rigor were applied to the
> published data.

**[Open the interactive dashboard →](https://abdulbasit-ogunrinu.github.io/An-A-B-Test-of-Conversion-and-Revenue/dashboard.html)**

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Research Questions](#2-research-questions)
3. [Data & Source](#3-data--source)
4. [Experimental Design](#4-experimental-design)
5. [Statistical Methodology](#5-statistical-methodology)
6. [Key Results](#6-key-results)
7. [Deliverables](#7-deliverables)
8. [How to Reproduce](#8-how-to-reproduce)
9. [Limitations & Next Steps](#9-limitations--next-steps)

---

## 1. Problem Statement

An e-commerce business introduces a redesigned, one-page checkout to reduce friction.
The business must establish whether the new checkout increases completed purchases
**without negatively affecting revenue per visitor**.

## 2. Research Questions

1. Did the new checkout experience improve the purchase conversion rate?
2. How large was the observed conversion improvement?
3. Did revenue per visitor increase or decrease between the two groups?
4. Did average order value change following the checkout redesign?
5. Did checkout performance differ across devices and traffic sources?
6. Was the experiment sufficiently powered to detect a commercially meaningful improvement?
7. Is there sufficient statistical evidence to recommend implementing the new checkout?

## 3. Data & Source

Public experiment dataset: **Orion Shop Experiments** (OrionStats).

| Table | Rows | Description |
|---|---|---|
| `sessions` | 31,553 | One row per website session with funnel flags (`viewed_product`, `added_to_cart`, `started_checkout`, `purchased`, `revenue`, `duration_sec`) |
| `ab_assignments` | 14,830 | User-level assignment (`user_id`, `variant` A/B, `assigned_date`) |

**Outcome variables:** `purchased`, `revenue` (USD), `device`, `traffic_source`.

**Analysis unit:** user (per the assignment table), aggregating session-level outcomes
per user to avoid double counting repeat visitors. Conversion and revenue per visitor
are therefore user-level metrics; AOV is computed per order (purchase session).

## 4. Experimental Design

- **Control (A):** Existing checkout
- **Treatment (B):** New one-page checkout
- **Primary metric:** Purchase conversion rate (unique purchasing users / assigned users)
- **Main guardrail:** Revenue per visitor (total revenue / assigned users)
- **Secondary metrics:** Average order value, checkout completion rate

**Hypotheses:**
- Conversion: H₀: p_B = p_A vs. H₁: p_B > p_A (one-sided improvement)
- Revenue: non-inferiority — H₀: μ_B − μ_A ≤ −δ vs. H₁: μ_B − μ_A > −δ (δ = max acceptable revenue decline)

## 5. Statistical Methodology

All formulas below are implemented in `checkout_ab_analysis.py`. The dashboard
(`build_dashboard.py`) does not re-fit models; it reads the values in
`outputs/metrics_summary.csv` and recomputes only simple group summaries.

### 5.1 Notation

| Symbol | Meaning |
|---|---|
| $v\in\lbrace A,B\rbrace$ | Experiment arm: A = control, B = treatment |
| $n_v$ | Assigned users in arm $v$ |
| $x_v$ | Purchasing users in arm $v$ |
| $o_v$ | Orders (sessions with `purchased = 1`) in arm $v$ |
| $p_v=x_v/n_v$ | Purchase conversion rate in arm $v$ |
| $r_i$ | Revenue of user $i$ (USD) |
| $\mu_v$ | Mean revenue per user in arm $v$ |
| $\alpha$ | Significance level (0.05) |
| $\beta$ | Type II error rate (0.20 for 80% power) |
| $z_q$ | $q$-quantile of the standard normal distribution |
| $\Phi(\cdot)$ | Standard normal CDF |
| $\delta$ | Non-inferiority margin for revenue |
| $m$ | Minimum detectable effect, relative (0.10) |

**Fixed design parameters**

| Parameter | Value |
|---|---|
| Confidence level | 95% ($\alpha = 0.05$) |
| Target power | 80% ($\beta = 0.20$) |
| Minimum detectable effect | +10% relative |
| Non-inferiority margin | 5% of control RPV |
| Bootstrap resamples | 20,000 |
| Bootstrap RNG seed | 2025 |

### 5.2 Metric definitions

**Purchase conversion rate**

```math
p_A=\frac{x_A}{n_A},\qquad p_B=\frac{x_B}{n_B}.
```

**Absolute and relative lift**

```math
\Delta_{\text{abs}}=p_B-p_A,\qquad
\Delta_{\text{rel}}=\frac{p_B}{p_A}-1.
```

**Revenue per visitor (RPV)**

```math
\text{RPV}_A=\frac{1}{n_A}\sum_{i\in A} r_i,\qquad
\text{RPV}_B=\frac{1}{n_B}\sum_{i\in B} r_i,
```

```math
\Delta_{\text{RPV}}=\text{RPV}_B-\text{RPV}_A.
```

**Average order value (AOV)**

An order is a session with `purchased = 1`; a repeat buyer therefore contributes
one order per purchase session. With $o_v$ orders in arm $v$,

```math
\text{AOV}_A=\frac{\sum_{i\in A} r_i}{o_A},
\qquad
\text{AOV}_B=\frac{\sum_{i\in B} r_i}{o_B}.
```

Because some users order more than once, $\text{AOV}_v \ne \text{RPV}_v/p_v$
in general; $\text{RPV}_v/p_v$ is revenue per *purchasing user*, not revenue
per order.

**Checkout completion rate**

Let $S_v$ be the set of users in arm $v$ with at least one session where
`started_checkout = 1`, and $P_v$ the set of purchasing users. Because every
purchasing user started checkout in this dataset ($P_v\subseteq S_v$),

```math
\text{CC}_v=\frac{|S_v\cap P_v|}{|S_v|}=\frac{|P_v|}{|S_v|}.
```

### 5.3 Conversion test

Hypotheses:

```math
H_0:\;p_B=p_A
\qquad\text{vs.}\qquad
H_1:\;p_B>p_A.
```

Pooled standard error and test statistic:

```math
\bar p=\frac{x_A+x_B}{n_A+n_B},\qquad
\mathrm{SE}_{\text{pool}}
=\sqrt{\bar p\,(1-\bar p)\left(\frac{1}{n_A}+\frac{1}{n_B}\right)},
```

```math
z=\frac{p_B-p_A}{\mathrm{SE}_{\text{pool}}}.
```

Two-sided and one-sided p-values:

```math
p_{\text{two}}=2\left(1-\Phi(|z|)\right),
\qquad
p_{\text{one}}=\Phi(-z).
```

The 95% confidence interval for the difference uses the **unpooled** standard
error (the pooled version is used only for the hypothesis test):

```math
\mathrm{SE}_{\text{unpool}}
=\sqrt{\frac{p_A(1-p_A)}{n_A}+\frac{p_B(1-p_B)}{n_B}},
```

```math
\Delta_{\text{abs}}
\;\pm\;
z_{1-\alpha/2}\,\mathrm{SE}_{\text{unpool}}.
```

Single-arm intervals use the Wilson score interval with $z=z_{1-\alpha/2}$
and $\hat p=x/n$:

```math
\frac{
\hat p+\dfrac{z^2}{2n}
\;\pm\;
z\sqrt{\dfrac{\hat p(1-\hat p)}{n}+\dfrac{z^2}{4n^2}}
}{
1+\dfrac{z^2}{n}
}.
```

### 5.4 Revenue guardrail and bootstrap

The observed revenue difference is $\Delta_{\text{RPV}}=\text{RPV}_B-\text{RPV}_A$.
Its sampling distribution is approximated with a percentile bootstrap:

1. For $b=1,\dots,R$ with $R=20{,}000$, draw $r_{A,b}^{\mathrm{boot}}$ of size $n_A$ from arm A
   **with replacement** and $r_{B,b}^{\mathrm{boot}}$ of size $n_B$ from arm B **with replacement**.
2. Compute $\Delta_b^{\mathrm{boot}}=\bar r_{B,b}^{\mathrm{boot}}-\bar r_{A,b}^{\mathrm{boot}}$.
3. The 95% bootstrap CI is
   $\left[Q_{0.025}(\Delta^{\mathrm{boot}}),\quad Q_{0.975}(\Delta^{\mathrm{boot}})\right]$,
   where $Q_q$ is the empirical $q$-quantile across the $R$ resamples.
4. The same resamples give per-arm percentile intervals for
   $\text{RPV}_A$ and $\text{RPV}_B$.

The non-inferiority margin is 5% of the observed control RPV:

```math
\delta=0.05\,\text{RPV}_A.
```

Hypotheses (non-inferiority):

```math
H_0:\;\mu_B-\mu_A\le -\delta
\qquad\text{vs.}\qquad
H_1:\;\mu_B-\mu_A>-\delta,
```

where $\mu_v$ is the mean revenue per user. Let $L(\Delta_{\text{RPV}})$ be the lower
bound of the 95% confidence interval. Non-inferiority is concluded when the lower
bound exceeds $-\delta$:

```math
L(\Delta_{\text{RPV}}) > -\delta.
```

### 5.5 Sample ratio mismatch (SRM)

With equal expected allocation,

```math
E=\frac{n_A+n_B}{2},
\qquad
\chi^2=\frac{(n_A-E)^2}{E}+\frac{(n_B-E)^2}{E}.
```

Under $H_0$ (no assignment imbalance), $\chi^2\sim\chi^2_1$, so

```math
p_{\text{SRM}}=1-F_{\chi^2_1}\!\left(\chi^2\right).
```

The analysis reports the $\chi^2$ statistic and p-value; no imbalance is
flagged at $\alpha=0.05$.

### 5.6 Power and minimum detectable effect

Let $p_0=p_A$ be the observed baseline conversion and
$p_1=p_0(1+m)$ with $m=0.10$ (a +10% relative MDE). The required sample
per arm for 80% power ($1-\beta=0.80$) at two-sided $\alpha=0.05$ is

```math
n_{\text{req}}
=
\frac{
\left(z_{1-\alpha/2}+z_{1-\beta}\right)^2
\left[p_0(1-p_0)+p_1(1-p_1)\right]
}{
(p_1-p_0)^2
}.
```

With $n$ users per arm, the achieved power at the MDE is

```math
\mathrm{SE}_{\text{MDE}}
=\sqrt{\frac{p_0(1-p_0)}{n}+\frac{p_1(1-p_1)}{n}},
```

```math
\text{Power}
=
\Phi\!\left(
\frac{p_1-p_0}{\mathrm{SE}_{\text{MDE}}}
-z_{1-\alpha/2}
\right)
+
\Phi\!\left(
-\frac{p_1-p_0}{\mathrm{SE}_{\text{MDE}}}
-z_{1-\alpha/2}
\right).
```

The detectable absolute difference at $1-\beta$ power is

```math
\Delta_{\text{detect}}
=
\left(z_{1-\alpha/2}+z_{1-\beta}\right)
\sqrt{
\frac{2\,\bar p\,(1-\bar p)}{n}
},
\qquad
\bar p=\frac{p_0+p_1}{2},
```

and its relative size is

```math
\Delta_{\text{detect,rel}}
=\frac{\Delta_{\text{detect}}}{p_0}.
```

The script evaluates these at $n=n_B$ (the realised treatment sample) and
compares $n_{\text{req}}$ with the realised per-arm sample. The detectable-effect
expression is the standard closed-form normal approximation, with $\bar p$
evaluated at the +10% alternative; it closely approximates the exact power
inversion.

### 5.7 Segment and time-trend analysis

**Segments.** For each segment $s$ (device or traffic source) and arm $v$,

```math
p_{v,s}=\frac{x_{v,s}}{n_{v,s}},
\qquad
\Delta_{\text{rel},s}=\frac{p_{B,s}}{p_{A,s}}-1.
```

Device and traffic source are attributed from each user's first session.
Segment results are descriptive; no multiplicity adjustment is applied, so
individual segment comparisons should not be read as confirmatory tests.

**Daily trend.** With $x_{v,d}$ purchasing users and $n_{v,d}$ assigned
users in arm $v$ on assignment date $d$,

```math
p_{v,d}=\frac{x_{v,d}}{n_{v,d}}.
```

The early/late novelty split is taken at the median assignment date
$d_{50}$, with early defined as $d\le d_{50}$.

### 5.8 Decision rule and assumptions

- **Conversion:** one-sided test at $\alpha=0.05$ for $H_1:p_B>p_A$;
  the two-sided p-value is reported as well.
- **Revenue:** non-inferiority is declared when
  $L(\Delta_{\text{RPV}})>-\delta$.
- **Rollout recommendation:** both conditions must hold — a statistically
  significant conversion improvement and revenue non-inferiority — with
  post-launch monitoring.
- **Assumptions:** independent users; Bernoulli purchase outcomes; normal
  approximation for the two-proportion test at the observed counts; Wilson
  intervals for single-arm proportions; percentile bootstrap for revenue
  (no normality assumption); equal expected allocation for SRM; no
  interference between users.
- **Data integrity checks:** no missing values; purchase/revenue consistency;
  variant consistency between assignments and sessions; complete user
  coverage; `assigned_date` equals each user's first session date
  (first-seen semantics).

## 6. Key Results

| Metric | Control (A) | Treatment (B) | Result |
|---|---|---|---|
| Purchase conversion | 9.97% (737/7,393) | 11.11% (826/7,437) | **+1.14 pp abs (+11.4% rel)**, 95% CI [0.15, 2.13] pp, p = 0.024 |
| Revenue per visitor | \$5.76/user | \$6.66/user | **+\$0.90/user** (bootstrap 95% CI: [\$0.19, \$1.60]) — non-inferiority **MET** |
| Average order value | \$55.48 | \$57.59 | Improved |
| Checkout completion | 60.4% | 66.5% | Improved |
| Sample ratio mismatch | — | χ² = 0.13, p = 0.72 | No imbalance |

**Power:** Required ≈14,800 users/arm (80% power at MDE = +10%) vs. actual ≈7,400/arm → achieved power ≈ 51% at MDE; detectable lift at 80% power ≈ +14%.

## 7. Deliverables

- Cleaned, user-level experiment dataset (`cleaned_users.csv`)
- Conversion analysis with hypothesis test + CIs (`metrics_summary.csv`)
- Revenue guardrail / non-inferiority assessment with bootstrap CIs
- Sample ratio mismatch assessment
- Segment analysis (device, traffic source)
- Time-trend / novelty analysis
- Statistical visualizations (`figures/`)
- Final decision memo (`outputs/decision_memo.md`)
- Self-contained results dashboard (`dashboard.html`) — [view it live](https://abdulbasit-ogunrinu.github.io/An-A-B-Test-of-Conversion-and-Revenue/dashboard.html), or open the file directly in a browser with no server or internet required

## 8. How to Reproduce

```bash
pip install -r requirements.txt  # Python 3.14, pinned dependency versions
python checkout_ab_analysis.py   # analysis + figures + outputs
python build_dashboard.py        # rebuilds dashboard.html from the outputs
```

`checkout_ab_analysis.py` downloads the source CSVs from OrionStats into `data/`, runs
validation, computes all metrics, writes outputs to `outputs/`, and saves figures to `figures/`.
`build_dashboard.py` reads `data/cleaned_users.csv`, `data/orion_sessions.csv`, and
`outputs/metrics_summary.csv`, then writes a single self-contained `dashboard.html` (KPIs,
conversion/revenue tests, segments, power, and daily trend). The bootstrap uses a fixed
RNG seed (2025), so the reported intervals are reproducible.

## 9. Limitations & Next Steps

- Retrospective use of a public dataset; effect sizes describe the published experiment.
- Underpowered for the pre-specified MDE — observed +11.4% lift should be validated in a
  prospective, adequately powered study.
- Revenue is zero for most users and concentrated in a minority of purchasers, so the
  guardrail uses percentile bootstrap CIs rather than normal-theory intervals.

## Final Decision

1. **Did conversion improve?** **Yes** — significantly (+11.4% relative, p = 0.024).
2. **Was revenue per visitor preserved?** **Yes** — it *improved* (+\$0.90/user), non-inferiority formally satisfied.
3. **Which segments benefited most?** Paid search, email, and tablet cohorts.
4. **Should the business implement?** **Yes** — proceed with rollout of the new one-page checkout, with post-launch monitoring of revenue per visitor and AOV.

## License

The code, analysis, and write-up in this repository are released under the
[MIT License](LICENSE).

The **Orion Shop Experiments** dataset is published by [OrionStats](https://www.orionstats.com/datasets/shop/)
and remains subject to their terms of use. It is included here so the analysis can be
reproduced exactly; it is not covered by the MIT License.
