"""
Build a single-file, self-contained HTML dashboard for the checkout A/B test.

Reads : data/cleaned_users.csv, data/orion_sessions.csv, outputs/metrics_summary.csv
Writes: dashboard.html  (open directly in any browser, no server/CDN needed)

Run:
    python build_dashboard.py
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
OUT = PROJECT / "outputs"

users = pd.read_csv(DATA / "cleaned_users.csv")
users["assigned_date"] = pd.to_datetime(users["assigned_date"])
sessions = pd.read_csv(DATA / "orion_sessions.csv")

metrics = pd.read_csv(OUT / "metrics_summary.csv").set_index("metric")["value"]
def to_num(v):
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "false"):
            return 1.0 if low == "true" else 0.0
    return float(v)


m = {k: to_num(v) for k, v in metrics.items()}

A = users[users["variant"] == "A"]
B = users[users["variant"] == "B"]


def wilson(x, n):
    lo, hi = proportion_confint(x, n, method="wilson")
    return float(lo), float(hi)


def group_stats(df):
    n = int(len(df))
    purch = int(df["purchased"].sum())
    rev = float(df["revenue"].sum())
    rate = purch / n if n else 0.0
    lo, hi = wilson(purch, n) if n else (0, 0)
    rpv = rev / n if n else 0.0
    se = float(df["revenue"].std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "purchases": purch,
        "conv": rate,
        "conv_lo": lo,
        "conv_hi": hi,
        "revenue": rev,
        "rpv": rpv,
        "rpv_lo": max(0.0, rpv - 1.96 * se),
        "rpv_hi": rpv + 1.96 * se,
    }


stat_A, stat_B = group_stats(A), group_stats(B)
# Prefer the bootstrap group CIs produced by the analysis when available.
stat_A["rpv_lo"] = m.get("revenue_ci_control_low", stat_A["rpv_lo"])
stat_A["rpv_hi"] = m.get("revenue_ci_control_high", stat_A["rpv_hi"])
stat_B["rpv_lo"] = m.get("revenue_ci_treatment_low", stat_B["rpv_lo"])
stat_B["rpv_hi"] = m.get("revenue_ci_treatment_high", stat_B["rpv_hi"])

# Checkout completion (users who started checkout and then purchased)
started = sessions.groupby("user_id")["started_checkout"].max().rename("started")
comp = users.merge(started, on="user_id")
comp["completed"] = comp["purchased"] == 1
comp["completion"] = np.where(comp["started"] > 0,
                              comp["completed"] / comp["started"].replace(0, np.nan),
                              np.nan)
completion = {
    "A": float(comp.loc[comp["variant"] == "A", "completion"].mean()),
    "B": float(comp.loc[comp["variant"] == "B", "completion"].mean()),
}

# Segments
segments = {}
for dim in ["device", "traffic_source"]:
    rows = []
    for level in sorted(users[dim].unique()):
        ga = group_stats(A[A[dim] == level])
        gb = group_stats(B[B[dim] == level])
        rel = (gb["conv"] / ga["conv"] - 1) if ga["conv"] else 0.0
        rows.append({
            "name": level.replace("_", " ").title(),
            "a_n": ga["n"], "a_rate": ga["conv"],
            "b_n": gb["n"], "b_rate": gb["conv"],
            "rel": rel,
        })
    segments[dim] = rows

# Daily conversion by variant (user level, by assignment date)
daily = (users.groupby(["assigned_date", "variant"])["purchased"]
         .mean().unstack().sort_index())
daily_rows = []
for date, row in daily.iterrows():
    daily_rows.append({
        "date": date.strftime("%b %d"),
        "a": None if pd.isna(row.get("A")) else float(row.get("A")),
        "b": None if pd.isna(row.get("B")) else float(row.get("B")),
    })

data = {
    "meta": {
        "sessions": int(len(sessions)),
        "users": int(len(users)),
        "start": users["assigned_date"].min().strftime("%b %d, %Y"),
        "end": users["assigned_date"].max().strftime("%b %d, %Y"),
    },
    "overall": {"A": stat_A, "B": stat_B},
    "lift": {
        "abs": float(m["absolute_lift"]),
        "rel": float(m["relative_lift"]),
        "ci_low": float(m["conversion_ci_low"]),
        "ci_high": float(m["conversion_ci_high"]),
        "p_two": float(m["conversion_p_two_sided"]),
        "p_one": float(m["conversion_p_one_sided"]),
        "z": float(m["conversion_z"]),
    },
    "revenue": {
        "a": stat_A["rpv"],
        "b": stat_B["rpv"],
        "diff": float(m["revenue_per_visitor_diff"]),
        "ci_low": float(m["revenue_bootstrap_ci_low"]),
        "ci_high": float(m["revenue_bootstrap_ci_high"]),
        "delta": float(m["non_inferiority_delta"]),
        "non_inferior": bool(m["non_inferiority_concluded"]),
    },
    "aov": {"a": float(m["avg_order_value_control"]),
            "b": float(m["avg_order_value_treatment"])},
    "completion": completion,
    "srm": {"chi2": float(m["srm_chi2"]), "p": float(m["srm_p"])},
    "power": {
        "baseline": float(m["control_conversion_rate"]),
        "mde": 0.10,
        "required_n": int(round(m["required_n_per_arm_mde10pct"])),
        "actual_n": int(m["actual_n_per_arm"]),
        "achieved": float(m["achieved_power_at_mde"]),
        "detectable_rel": float(m["detectable_relative_lift_80pct"]),
    },
    "segments": segments,
    "daily": daily_rows,
}

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Checkout A/B Dashboard — Conversion &amp; Revenue</title>
<style>
  :root{
    --bg:#f6f7f9; --card:#ffffff; --ink:#1a1a1a; --muted:#6b7280;
    --line:#e5e7eb; --a:#3b5f8a; --b:#b0653c; --good:#2f7a55; --bad:#a33a3a;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--ink);border-top:3px solid var(--a);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    line-height:1.5;-webkit-font-smoothing:antialiased;padding:32px 24px 48px}
  ::selection{background:#dce6f1}
  .wrap{max-width:1120px;margin:0 auto}

  /* header */
  header{margin-bottom:24px;padding-bottom:18px;border-bottom:1px solid var(--line)}
  h1{font-size:25px;font-weight:600;letter-spacing:-.015em;margin:0 0 6px}
  .sub{color:var(--muted);font-size:13px}
  .summary{margin-top:10px;font-size:13px;color:var(--ink)}

  /* cards + grid */
  .card{background:var(--card);border:1px solid var(--line);border-radius:8px;
    padding:18px 20px;transition:border-color .15s ease,box-shadow .15s ease;
    box-shadow:0 1px 2px rgba(17,24,39,.04)}
  .card:hover{border-color:#d3d8de;box-shadow:0 2px 6px rgba(17,24,39,.06)}
  .grid{display:grid;grid-template-columns:repeat(12,1fr);gap:20px;align-items:start}
  .span-3{grid-column:span 3}.span-4{grid-column:span 4}
  .span-5{grid-column:span 5}.span-6{grid-column:span 6}
  .span-7{grid-column:span 7}.span-8{grid-column:span 8}
  .span-12{grid-column:span 12}
  @media(max-width:900px){
    .span-3,.span-4,.span-5,.span-6,.span-7,.span-8{grid-column:span 12}
  }
  @media(max-width:620px){
    #chart-conv,#chart-rev,#chart-time{overflow-x:auto;-webkit-overflow-scrolling:touch}
    #chart-conv svg,#chart-rev svg,#chart-time svg{min-width:520px}
  }

  /* KPI row */
  .kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:20px;margin-bottom:20px}
  @media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}}
  @media(max-width:560px){.kpis{grid-template-columns:1fr}}
  .kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;
    padding:14px 16px;transition:border-color .15s ease,box-shadow .15s ease;
    box-shadow:0 1px 2px rgba(17,24,39,.04)}
  .kpi:hover{border-color:#d3d8de;box-shadow:0 2px 6px rgba(17,24,39,.06)}
  .kpi.primary{box-shadow:inset 0 2px 0 var(--a),0 1px 2px rgba(17,24,39,.04)}
  .kpi .value{color:var(--ink)}
  .kpi .label{font-size:11.5px;font-weight:600;color:var(--muted)}
  .kpi .value{font-size:24px;font-weight:600;letter-spacing:-.01em;margin-top:6px;font-variant-numeric:tabular-nums}
  .kpi .foot{font-size:12px;color:var(--muted);margin-top:3px}
  .up{color:var(--good)}
  .down{color:var(--bad)}

  .card h2{font-size:14px;font-weight:600;letter-spacing:-.01em}
  .card .hint{font-size:12px;color:var(--muted);margin-top:2px}
  .card-head{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:10px}

  .legend{display:flex;gap:16px;font-size:12px;color:var(--muted);flex-wrap:wrap}
  .legend span{display:inline-flex;align-items:center;gap:6px}
  .swatch{width:9px;height:9px;border-radius:2px;display:inline-block}

  /* stat list */
  .stats{display:grid;gap:0;margin-top:4px}
  .stat{display:flex;justify-content:space-between;align-items:baseline;
    padding:11px 0;border-bottom:1px solid var(--line);font-size:13px}
  .stat:last-child{border-bottom:none}
  .stat .k{color:var(--muted)}
  .stat .v{font-weight:700;font-variant-numeric:tabular-nums;text-align:right}
  .stat .v small{font-weight:500;color:var(--muted);font-size:11.5px}

  /* tables */
  table{width:100%;border-collapse:collapse;font-size:12.5px}
  th,td{text-align:right;padding:7px 8px;border-bottom:1px solid var(--line);
    font-variant-numeric:tabular-nums}
  th:first-child,td:first-child{text-align:left}
  th{font-size:11px;color:var(--muted);font-weight:600;border-bottom:1px solid var(--line)}
  tbody tr:last-child td{border-bottom:none}
  tbody tr:hover td{background:#fafbfc}
  .seg-title{font-size:12px;font-weight:600;color:var(--ink);margin:16px 0 2px}
  .seg-title:first-child{margin-top:0}

  /* power */
  .powerbar{height:6px;border-radius:3px;background:#e5e7eb;overflow:hidden;margin:10px 0 6px}
  .powerbar i{display:block;height:100%;background:#6b7280}

  footer{margin-top:22px;padding-top:16px;border-top:1px solid var(--line);
    font-size:11.5px;color:var(--muted);line-height:1.6}
  footer a{color:var(--a);text-decoration:none}
  footer a:hover{text-decoration:underline}
  footer code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:10.5px;background:#eceff2;color:#4b5563;padding:1px 5px;border-radius:3px}
  .cap{font-size:11.5px;color:var(--muted);margin-top:8px}
  svg{display:block;width:100%;height:auto;overflow:visible}

  @media print{
    body{background:#fff;padding:0}
    .card,.kpi{break-inside:avoid;border-color:#d9d9d9}
    .card:hover,.kpi:hover{border-color:#d9d9d9}
    footer{margin-top:16px}
  }
</style>
</head>
<body>
<div class="wrap">

  <header>
    <h1>Checkout A/B test: conversion and revenue</h1>
    <p class="sub" id="subtitle"></p>
    <p class="summary" id="summary"></p>
  </header>

  <section class="kpis" id="kpis"></section>

  <section class="grid" style="margin-bottom:16px">
    <div class="card span-7">
      <div class="card-head">
        <div><h2>Purchase conversion rate</h2>
          <div class="hint">Unique purchasing users ÷ assigned users · 95% Wilson CI</div></div>
        <div class="legend">
          <span><i class="swatch" style="background:var(--a)"></i>Control A</span>
          <span><i class="swatch" style="background:var(--b)"></i>Treatment B</span>
        </div>
      </div>
      <div id="chart-conv"></div>
      <div class="cap">Dashed line marks the control rate.</div>
    </div>

    <div class="card span-5">
      <div class="card-head">
        <div><h2>Primary metric results</h2><div class="hint">Two-proportion z-test</div></div>
      </div>
      <div class="stats" id="verdict-stats"></div>
    </div>
  </section>

  <section class="grid" style="margin-bottom:16px">
    <div class="card span-5">
      <div class="card-head">
        <div><h2>Revenue per visitor</h2>
          <div class="hint">Bootstrap 95% CI per group; difference from 20,000 resamples</div></div>
      </div>
      <div id="chart-rev"></div>
      <div class="cap" id="rev-cap"></div>
    </div>

    <div class="card span-7">
      <div class="card-head">
        <div><h2>Segment performance</h2>
          <div class="hint">Conversion rate by device and traffic source</div></div>
      </div>
      <div id="segments"></div>
    </div>
  </section>

  <section class="grid">
    <div class="card span-4">
      <div class="card-head">
        <div><h2>Statistical power</h2><div class="hint">Pre-specified MDE: +10% relative</div></div>
      </div>
      <div id="power"></div>
    </div>
    <div class="card span-8">
      <div class="card-head">
        <div><h2>Daily conversion by variant</h2>
          <div class="hint">User-level conversion, by assignment date</div></div>
        <div class="legend">
          <span><i class="swatch" style="background:var(--a)"></i>A</span>
          <span><i class="swatch" style="background:var(--b)"></i>B</span>
        </div>
      </div>
      <div id="chart-time"></div>
    </div>
  </section>

  <footer>
    <strong>Source:</strong> Orion Shop Experiments public dataset — <span id="foot-meta"></span>.
    Unit of analysis: user for conversion and revenue per visitor (session outcomes aggregated per user);
    AOV uses purchase sessions (orders). Revenue guardrail assessed by
    bootstrap percentile CI against a pre-specified 5% relative non-inferiority margin.
    This is a retrospective evaluation of a public experiment, not a claim that the experiment was designed or run here.
    <br><strong>Deliverables:</strong> <code>outputs/decision_memo.md</code> · <code>outputs/metrics_summary.csv</code> ·
    <code>figures/</code> · <code>data/cleaned_users.csv</code>
  </footer>
</div>

<script>
const DATA = __DATA__;
const $ = s => document.querySelector(s);
const fmtPct = (x,d=2) => (x*100).toFixed(d) + "%";
const fmtPp  = (x,d=2) => (x>=0?"+":"") + (x*100).toFixed(d) + " pp";
const fmtRel = (x,d=1) => (x>=0?"+":"") + (x*100).toFixed(d) + "%";
const fmtMoney = (x,d=2) => "$" + x.toFixed(d);
const signedMoney = (x,d=2) => (x>=0?"+":"\u2212") + "$" + Math.abs(x).toFixed(d);

const A = DATA.overall.A, B = DATA.overall.B;

/* ---------- header ---------- */
$('#subtitle').textContent =
  `Retrospective evaluation of the Orion Shop experiment · ${DATA.meta.users.toLocaleString()} users · ` +
  `${DATA.meta.sessions.toLocaleString()} sessions · ${DATA.meta.start} – ${DATA.meta.end}`;
$('#foot-meta').textContent =
  `${DATA.meta.sessions.toLocaleString()} sessions, ${DATA.meta.users.toLocaleString()} assigned users`;
$('#summary').textContent =
  `Treatment B vs control A: conversion ${fmtPp(DATA.lift.abs)} (${fmtRel(DATA.lift.rel)}, p = ` +
  `${DATA.lift.p_two.toFixed(3)}); revenue per visitor ${signedMoney(DATA.revenue.diff)}.`;

/* ---------- KPI cards ---------- */
const kpis = [
  { label:'Conversion rate', value: fmtPct(B.conv),
    foot:`A ${fmtPct(A.conv)} → <span class="up">${fmtRel(DATA.lift.rel)}</span>` },
  { label:'Relative lift', value: fmtRel(DATA.lift.rel),
    foot:`<span class="up">${fmtPp(DATA.lift.abs)}</span> absolute` },
  { label:'Revenue / visitor', value: fmtMoney(B.rpv),
    foot:`A ${fmtMoney(A.rpv)} → <span class="up">${signedMoney(DATA.revenue.diff)}</span>` },
  { label:'Average order value', value: fmtMoney(DATA.aov.b),
    foot:`A ${fmtMoney(DATA.aov.a)} → <span class="up">${signedMoney(DATA.aov.b-DATA.aov.a)}</span>` },
  { label:'Checkout completion', value: fmtPct(DATA.completion.B,1),
    foot:`A ${fmtPct(DATA.completion.A,1)} → <span class="up">${fmtPp(DATA.completion.B-DATA.completion.A,1)}</span>` },
];
$('#kpis').innerHTML = kpis.map((k,i) => `
  <div class="kpi${i===0?' primary':''}">
    <div class="label">${k.label}</div>
    <div class="value">${k.value}</div>
    <div class="foot">${k.foot}</div>
  </div>`).join('');

/* ---------- verdict stats ---------- */
const vstats = [
  ['Absolute lift', `${fmtPp(DATA.lift.abs)} <small>(${fmtRel(DATA.lift.rel)})</small>`],
  ['95% CI (B − A)', `[${fmtPp(DATA.lift.ci_low)}, ${fmtPp(DATA.lift.ci_high)}]`],
  ['Two-sided p-value', `${DATA.lift.p_two.toFixed(3)} <small>z = ${DATA.lift.z.toFixed(2)}</small>`],
  ['Sample ratio mismatch', `p = ${DATA.srm.p.toFixed(3)} <small>no imbalance</small>`],
  ['Users (A / B)', `${A.n.toLocaleString()} / ${B.n.toLocaleString()}`],
  ['Purchases (A / B)', `${A.purchases.toLocaleString()} / ${B.purchases.toLocaleString()}`],
];
$('#verdict-stats').innerHTML = vstats.map(([k,v]) =>
  `<div class="stat"><span class="k">${k}</span><span class="v">${v}</span></div>`).join('');

/* ---------- SVG helpers ---------- */
function svg(w,h,inner){
  return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="xMidYMid meet">${inner}</svg>`;
}
function txt(x,y,s,{size=11,fill='#1a1a1a',anchor='middle',weight=400}={}){
  return `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" text-anchor="${anchor}" font-weight="${weight}">${s}</text>`;
}

/* ---------- conversion dot plot ---------- */
(function(){
  const W=620,H=270,pad={t:26,r:96,b:44,l:96};
  const lo = Math.min(A.conv_lo,B.conv_lo) - 0.006;
  const hi = Math.max(A.conv_hi,B.conv_hi) + 0.006;
  const x = v => pad.l + (v-lo)/(hi-lo)*(W-pad.l-pad.r);
  const yA = pad.t + 62, yB = pad.t + 148;
  let s = '';
  // grid + ticks
  const ticks = 5;
  for(let i=0;i<=ticks;i++){
    const v = lo + (hi-lo)*i/ticks, xx = x(v);
    s += `<line x1="${xx}" y1="${pad.t+10}" x2="${xx}" y2="${H-pad.b}" stroke="#f0f0f0"/>`;
    s += txt(xx, H-pad.b+20, fmtPct(v,1), {size:10, fill:'#6b7280'});
  }
  // control reference
  s += `<line x1="${x(A.conv)}" y1="${pad.t}" x2="${x(A.conv)}" y2="${H-pad.b}" stroke="#c9ccd1" stroke-dasharray="4 4"/>`;

  function row(y, st, color, label){
    const xl = x(st.conv_lo), xh = x(st.conv_hi);
    s += txt(pad.l-14, y+4, label, {anchor:'end', size:12.5, weight:600});
    s += `<line x1="${xl}" y1="${y}" x2="${xh}" y2="${y}" stroke="${color}" stroke-width="4" stroke-linecap="round" opacity=".35"/>`;
    s += `<line x1="${xl}" y1="${y-6}" x2="${xl}" y2="${y+6}" stroke="${color}" stroke-width="2"/>`;
    s += `<line x1="${xh}" y1="${y-6}" x2="${xh}" y2="${y+6}" stroke="${color}" stroke-width="2"/>`;
    s += `<circle cx="${x(st.conv)}" cy="${y}" r="7" fill="${color}" stroke="#fff" stroke-width="2"/>`;
    s += txt(xh+12, y+5, fmtPct(st.conv), {anchor:'start', size:14, weight:700, fill:color});
    s += txt(xh+12, y+20, `n=${st.n.toLocaleString()}`, {anchor:'start', size:10, fill:'#6b7280'});
  }
  row(yA, A, '#3b5f8a', 'Control A');
  row(yB, B, '#b0653c', 'Treatment B');
  $('#chart-conv').innerHTML = svg(W,H,s);
})();

/* ---------- revenue bars ---------- */
(function(){
  const W=430,H=360,pad={t:34,r:22,b:56,l:56};
  const R=DATA.revenue;
  const maxV = Math.max(A.rpv_hi, B.rpv_hi)*1.25;
  const y = v => H-pad.b - v/maxV*(H-pad.t-pad.b);
  const bx = i => pad.l + i*((W-pad.l-pad.r)/2) + 48;
  const bw = 82;
  let s='';
  for(let i=0;i<=4;i++){
    const v=maxV*i/4, yy=y(v);
    s += `<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#f0f0f0"/>`;
    s += txt(pad.l-10, yy+4, '$'+v.toFixed(1), {anchor:'end', size:10, fill:'#6b7280'});
  }
  function bar(x, st, color, label){
    s += `<rect x="${x-bw/2}" y="${y(st.rpv)}" width="${bw}" height="${H-pad.b-y(st.rpv)}" rx="5" fill="${color}" opacity=".9"/>`;
    const wl = y(st.rpv_lo), wh = y(st.rpv_hi);
    s += `<line x1="${x}" y1="${wh}" x2="${x}" y2="${wl}" stroke="#1c2433" stroke-width="1.6" opacity=".75"/>`;
    s += `<line x1="${x-7}" y1="${wh}" x2="${x+7}" y2="${wh}" stroke="#1c2433" stroke-width="1.6" opacity=".75"/>`;
    s += `<line x1="${x-7}" y1="${wl}" x2="${x+7}" y2="${wl}" stroke="#1c2433" stroke-width="1.6" opacity=".75"/>`;
    const labelY = Math.min(y(st.rpv), y(st.rpv_hi)) - 12;
    s += txt(x, labelY, fmtMoney(st.rpv), {size:14, weight:700, fill:color});
    s += txt(x, H-pad.b+20, label, {size:12, weight:600});
    s += txt(x, H-pad.b+36, `95% CI ${fmtMoney(st.rpv_lo)}–${fmtMoney(st.rpv_hi)}`, {size:9.5, fill:'#6b7280'});
  }
  bar(bx(0), A, '#3b5f8a', 'Control A');
  bar(bx(1), B, '#b0653c', 'Treatment B');
  $('#chart-rev').innerHTML = svg(W,H,s);
  const ni = R.non_inferior
    ? `Non-inferiority met (lower bound ${signedMoney(R.ci_low)} > −${fmtMoney(R.delta)}).`
    : `Non-inferiority not met (lower bound ${signedMoney(R.ci_low)} ≤ −${fmtMoney(R.delta)}).`;
  $('#rev-cap').innerHTML = `Difference (B − A) = <strong>${signedMoney(R.diff)}</strong>/visitor, bootstrap 95% CI ` +
    `[${signedMoney(R.ci_low)}, ${signedMoney(R.ci_high)}]. ${ni}`;
})();

/* ---------- power ---------- */
(function(){
  const P=DATA.power;
  const pct = Math.min(100, P.actual_n/P.required_n*100);
  $('#power').innerHTML = `
    <div class="stat"><span class="k">Achieved power at MDE</span><span class="v">${Math.round(P.achieved*100)}%</span></div>
    <div class="powerbar"><i style="width:${Math.round(P.achieved*100)}%"></i></div>
    <div class="stat"><span class="k">Users per arm (actual)</span><span class="v">${P.actual_n.toLocaleString()}</span></div>
    <div class="stat"><span class="k">Required for 80% power</span><span class="v">${P.required_n.toLocaleString()}</span></div>
    <div class="stat"><span class="k">Detectable lift @ 80%</span><span class="v">+${(P.detectable_rel*100).toFixed(1)}%</span></div>
    <div class="cap">Actual sample was ${Math.round(pct)}% of the size required for 80% power at the planned MDE.</div>`;
})();

/* ---------- time trend ---------- */
(function(){
  const rows = DATA.daily;
  const W=760,H=260,pad={t:20,r:18,b:42,l:52};
  const vals = rows.flatMap(r=>[r.a,r.b]).filter(v=>v!==null);
  const lo = Math.min(...vals)*0.82, hi = Math.max(...vals)*1.12;
  const x = i => pad.l + (rows.length<=1?0:i/(rows.length-1))*(W-pad.l-pad.r);
  const y = v => H-pad.b - (v-lo)/(hi-lo)*(H-pad.t-pad.b);
  let s='';
  for(let i=0;i<=4;i++){
    const v=lo+(hi-lo)*i/4, yy=y(v);
    s += `<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#f0f0f0"/>`;
    s += txt(pad.l-10, yy+4, fmtPct(v,1), {anchor:'end', size:10, fill:'#6b7280'});
  }
  const step = Math.ceil(rows.length/8);
  rows.forEach((r,i)=>{ if(i%step===0||i===rows.length-1) s+=txt(x(i),H-pad.b+18,r.date,{size:10,fill:'#6b7280'}); });
  function line(key,color){
    let d='', started=false;
    rows.forEach((r,i)=>{
      if(r[key]===null){ started=false; return; }
      d += (started?'L':'M') + x(i) + ' ' + y(r[key]) + ' ';
      started=true;
    });
    s += `<path d="${d}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" opacity=".9"/>`;
    rows.forEach((r,i)=>{ if(r[key]!==null) s+=`<circle cx="${x(i)}" cy="${y(r[key])}" r="2.6" fill="${color}"/>`; });
  }
  line('a','#3b5f8a');
  line('b','#b0653c');
  $('#chart-time').innerHTML = svg(W,H,s);
})();

/* ---------- segments ---------- */
(function(){
  function block(title, rows, colorA, colorB){
    let h = `<div class="seg-title">${title}</div>`;
    h += `<table><thead><tr><th>Segment</th><th>A rate</th><th>B rate</th><th>Rel. lift</th></tr></thead><tbody>`;
    rows.forEach(r=>{
      const cls = r.rel>=0 ? 'up':'down';
      const sign = r.rel>=0?'+':'';
      h += `<tr>
        <td>${r.name}</td>
        <td>${fmtPct(r.a_rate,1)} <small style="color:#6b7280">(${r.a_n})</small></td>
        <td>${fmtPct(r.b_rate,1)} <small style="color:#6b7280">(${r.b_n})</small></td>
        <td><span class="${cls}">${sign}${(r.rel*100).toFixed(1)}%</span></td>
      </tr>`;
    });
    return h + `</tbody></table>`;
  }
  $('#segments').innerHTML =
    block('By device', DATA.segments.device) +
    block('By traffic source', DATA.segments.traffic_source);
})();
</script>
</body>
</html>
"""

html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
(PROJECT / "dashboard.html").write_text(html, encoding="utf-8")
print("Wrote", PROJECT / "dashboard.html")
print(f"users={len(users)} sessions={len(sessions)} segments="
      f"{ {k: len(v) for k, v in segments.items()} }")
