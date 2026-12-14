"""SwarmShield SOC console.  Run with:  streamlit run dashboard.py"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swarmshield import evaluate, pipeline
from swarmshield.analyst import TYPE_LABEL
from swarmshield.catalog import TACTICS, tactic_id, tactic_label, tactic_of

RUN_DIR = pipeline.OUTPUT / "run"
EVAL_PATH = pipeline.OUTPUT / "eval.json"
APPROVALS = RUN_DIR / "approvals.json"

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, GRAY = "#257de0", "#b8b8bd"
STATUS = {"critical": "#dc3c3d", "high": "#f18a59", "medium": "#fbb315", "low": "#a3a3a8"}
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

st.set_page_config(page_title="SwarmShield", page_icon=":material/shield:", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: 1480px; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}
  .ss-sub {{ color: {INK_2}; font-size: 0.9rem; margin: -0.6rem 0 1.2rem; }}
  .ss-tile {{ background: #fff; border: 1px solid rgba(11,11,11,.09); border-radius: 8px; padding: 14px 16px; height: 100%; }}
  .ss-tile .l {{ color: {INK_2}; font-size: .8rem; }}
  .ss-tile .v {{ color: {INK}; font-size: 1.65rem; font-weight: 600; line-height: 1.25; margin-top: 2px; }}
  .ss-tile .s {{ color: {INK_2}; font-size: .78rem; margin-top: 2px; }}
  .ss-pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px 2px 8px; border-radius: 999px;
             border: 1px solid rgba(11,11,11,.1); font-size: .8rem; color: {INK}; background: #fff; }}
  .ss-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
  .ss-chain {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 4px 0 2px; }}
  .ss-step {{ border: 1px solid rgba(11,11,11,.12); background: #fff; border-radius: 6px; padding: 4px 9px; font-size: .8rem; color: {INK}; }}
  .ss-step small {{ color: {INK_2}; margin-left: 4px; }}
  .ss-step.next {{ border-style: dashed; background: transparent; color: {INK_2}; }}
  .ss-arrow {{ color: {AXIS}; font-size: .8rem; }}
  .ss-kv {{ margin-top: 12px; display: grid; grid-template-columns: 110px 1fr; row-gap: 4px; font-size: .85rem; }}
  .ss-kv div:nth-child(odd) {{ color: {INK_2}; }}
  .ss-summary {{ font-size: .92rem; line-height: 1.5; color: {INK}; background: #fff; border: 1px solid rgba(11,11,11,.09);
                 border-radius: 8px; padding: 12px 14px; }}
  .ss-label {{ color: {INK_2}; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; margin: 14px 0 6px; }}
  .ss-action {{ font-size: .85rem; }}
  .ss-action .t {{ color: {INK}; }} .ss-action .g {{ color: {INK_2}; font-size: .78rem; }}
  div[data-testid="stTabs"] button p {{ font-size: .92rem; }}
</style>
""", unsafe_allow_html=True)


# ---------- data ----------

def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_run(_stamp: float):
    meta = json.loads((RUN_DIR / "meta.json").read_text())
    incidents = json.loads((RUN_DIR / "incidents.json").read_text())
    events = pd.read_parquet(RUN_DIR / "events.parquet")
    return meta, incidents, events


@st.cache_data(show_spinner=False)
def load_eval(_stamp: float):
    return json.loads(EVAL_PATH.read_text()) if EVAL_PATH.exists() else None


def load_approvals() -> dict:
    return json.loads(APPROVALS.read_text()) if APPROVALS.exists() else {}


def save_approval(inc_id: str, action_id: str, decision: str) -> None:
    data = load_approvals()
    data.setdefault(inc_id, {})[action_id] = decision
    APPROVALS.write_text(json.dumps(data, indent=1))


def run_pipeline(cfg: pipeline.Config) -> None:
    first = not pipeline.MODEL_PATH.exists()
    msg = "Training the attack-path model on 8 simulated environments (first run only)…" if first else "Running agents…"
    with st.spinner(msg):
        pipeline.run(cfg, model=pipeline.load_or_train(cfg))
        if APPROVALS.exists():
            APPROVALS.unlink()
    st.cache_data.clear()


# ---------- helpers ----------

def fmt_ts(ts: str | pd.Timestamp, with_date: bool = True) -> str:
    t = pd.Timestamp(ts)
    return t.strftime("%b %-d, %H:%M") if with_date else t.strftime("%H:%M")


def fmt_dur(a: str, b: str) -> str:
    m = (pd.Timestamp(b) - pd.Timestamp(a)).total_seconds() / 60
    return f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"


def tile(label: str, value: str, sub: str = "") -> str:
    return f'<div class="ss-tile"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub or "&nbsp;"}</div></div>'


def pill(priority: str) -> str:
    return f'<span class="ss-pill"><span class="ss-dot" style="background:{STATUS[priority]}"></span>{priority.capitalize()}</span>'


def style(fig: go.Figure, height: int = 260, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=4, r=12, t=8, b=4), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family=FONT, size=12, color=INK_2), showlegend=legend, barcornerradius=4, bargap=0.35,
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=GRID, font=dict(family=FONT, color=INK, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK_2)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="", zeroline=False, tickfont=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks="", tickfont=dict(color=INK_2))
    return fig


def card(fig: go.Figure, title: str, caption: str = "") -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if caption:
            st.caption(caption)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------- sidebar ----------

with st.sidebar:
    st.markdown("### :material/shield: SwarmShield")
    st.caption("Multi-agent threat detection and response for cloud audit logs.")
    st.markdown("**Simulation**")
    seed = st.number_input("Seed", 0, 9999, 7, help="Each seed is a different organisation, workforce and set of attacks.")
    days = st.slider("Days of telemetry", 4, 14, 7)
    campaigns = st.slider("Attack campaigns", 0, 15, 8)
    fpr = st.select_slider("Alert budget (target FPR)", options=[0.001, 0.002, 0.005, 0.01], value=0.002,
                           format_func=lambda v: f"{v:.1%}")
    has_key = bool(os.getenv("GEMINI_API_KEY"))
    llm = st.toggle("Gemini summaries", value=False, disabled=not has_key,
                    help="Set GEMINI_API_KEY to enable. Without it, summaries come from a deterministic template.")
    if st.button("Run agents", type="primary", width="stretch"):
        run_pipeline(pipeline.Config(seed=int(seed), days=days, campaigns=campaigns, target_fpr=fpr, llm=llm))
        st.rerun()
    st.divider()
    st.caption("All telemetry is simulated: identities, IPs and attacks are synthetic and labelled, "
               "which is what makes the evaluation tab possible.")

if not (RUN_DIR / "meta.json").exists():
    run_pipeline(pipeline.Config())

meta, incidents, events = load_run(_mtime(RUN_DIR / "meta.json"))
approvals = load_approvals()
cfg = meta["config"]
post = events[~events["in_baseline"]]

# ---------- header ----------

st.markdown("## Security operations")
st.markdown(
    f'<div class="ss-sub">Simulated AWS organisation · {meta["n_principals"]} identities · '
    f'{fmt_ts(meta["window"][0])} – {fmt_ts(meta["window"][1])} UTC · seed {cfg["seed"]} · '
    f'first {meta["baseline_days"]} days used as behavioural baseline</div>',
    unsafe_allow_html=True,
)

by_pri = pd.Series([i["priority"] for i in incidents]).value_counts()
camps = meta["campaigns"]
caught, ttd = 0, []
for c in camps:
    hit = post[(post["gt_campaign"] == c["id"]) & post["alert"]]
    if len(hit):
        caught += 1
        ttd.append((hit["ts"].min() - pd.Timestamp(c["start"])).total_seconds() / 60)

cols = st.columns(5)
tiles = [
    tile("Events analysed", f"{meta['n_events']:,}", f"{len(post):,} after baseline"),
    tile("Alerts", f"{meta['n_alerts']:,}", f"{meta['n_alerts'] / max(len(post), 1):.2%} of live events"),
    tile("Incidents", f"{len(incidents)}", f"{by_pri.get('critical', 0)} critical · {by_pri.get('high', 0)} high"),
    tile("Campaigns caught", f"{caught} / {len(camps)}" if camps else "–", "against simulation ground truth"),
    tile("Median time to detect", f"{np.median(ttd):.0f} min" if ttd else "–", "from first attacker action"),
]
for c, t in zip(cols, tiles):
    c.markdown(t, unsafe_allow_html=True)
st.write("")

tab_inc, tab_act, tab_eval, tab_log = st.tabs(["Incidents", "Activity", "Evaluation", "Event log"])

# ---------- incidents ----------

with tab_inc:
    if not incidents:
        st.info("No incidents in this run. Try more campaigns or a higher alert budget.")
    else:
        left, right = st.columns([1, 1], gap="large")
        with left:
            q = pd.DataFrame([{
                "Priority": i["priority"].capitalize(),
                "Risk": i["risk"],
                "Assessment": TYPE_LABEL[i["campaign_type"]].capitalize(),
                "Identity": i["principal"],
                "Started": fmt_ts(i["start"]),
            } for i in incidents])
            levels = st.pills("Priority", ["Critical", "High", "Medium", "Low"], selection_mode="multi",
                              default=["Critical", "High", "Medium", "Low"], label_visibility="collapsed")
            keep = q["Priority"].isin(levels or []).to_numpy()
            ids = [i["id"] for i, k in zip(incidents, keep) if k]
            q = q[keep].reset_index(drop=True)
            pri_bg = {"Critical": "#fdecec", "High": "#fdf1ea", "Medium": "#fef6e0", "Low": "#f3f3f4"}
            sel = st.dataframe(
                q.style.apply(lambda col: [f"background-color: {pri_bg[v]}" for v in col], subset=["Priority"]),
                hide_index=True, width="stretch", height=560, on_select="rerun", selection_mode="single-row",
                column_config={
                    "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%.0f", width="small"),
                    "Priority": st.column_config.TextColumn(width="small"),
                },
                key="queue",
            )
            rows = sel.selection.rows if sel else []
            chosen = ids[rows[0]] if rows else (ids[0] if ids else None)

        with right:
            inc = next((i for i in incidents if i["id"] == chosen), None)
            if inc is None:
                st.caption("Select an incident.")
            else:
                h1, h2 = st.columns([3, 1])
                h1.markdown(f"#### {inc['id']} · {TYPE_LABEL[inc['campaign_type']].capitalize()}")
                h2.markdown(f'<div style="text-align:right;margin-top:6px">{pill(inc["priority"])}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="ss-summary">{html.escape(inc["summary"])}</div>', unsafe_allow_html=True)

                a, b = st.columns(2)
                a.markdown(f"""<div class="ss-kv">
                    <div>Identity</div><div>{inc['principal']} <span style="color:{INK_2}">({inc['role']})</span></div>
                    <div>Window</div><div>{fmt_ts(inc['start'])} – {fmt_ts(inc['end'], False)} · {fmt_dur(inc['start'], inc['end'])}</div>
                    <div>Source IPs</div><div>{', '.join(inc['src_ips'][:3])}</div></div>""", unsafe_allow_html=True)
                b.markdown(f"""<div class="ss-kv">
                    <div>Risk</div><div>{inc['risk']:.0f} / 100</div>
                    <div>Confidence</div><div>{inc['p_malicious']:.0%} malicious</div>
                    <div>Threat intel</div><div>{'Match on feed' if inc['intel_hit'] else 'No match'}</div></div>""",
                           unsafe_allow_html=True)

                steps = "".join(
                    f'<span class="ss-step">{tactic_label(t)}<small>{tactic_id(t)}</small></span><span class="ss-arrow">→</span>'
                    for t in inc["tactics"])
                nxt = "".join(f'<span class="ss-step next">{tactic_label(t)} · {p:.0%}</span>'
                              for t, p in inc["forecast"][:2]) if inc["campaign_type"] != "benign" and inc["p_complete"] <= 0.5 else ""
                st.markdown('<div class="ss-label">Kill chain · observed, then forecast</div>'
                            f'<div class="ss-chain">{steps}{nxt or "<span class=\'ss-step next\'>end of chain</span>"}</div>',
                            unsafe_allow_html=True)

                ev = events[events["event_id"].isin(inc["event_ids"])].copy()
                ev["tactic"] = ev["api"].map(lambda x: tactic_label(tactic_of(x)))
                order = [tactic_label(t) for t in TACTICS + ["other"]]
                present = [o for o in order if o in set(ev["tactic"])]
                fig = go.Figure(go.Scatter(
                    x=ev["ts"], y=ev["tactic"], mode="markers",
                    marker=dict(size=9, color=BLUE, opacity=0.35),
                    customdata=np.stack([ev["api"], ev["src_ip"], ev["surprise"].round(1)], axis=1),
                    hovertemplate="%{x|%H:%M:%S}<br><b>%{customdata[0]}</b> from %{customdata[1]}<br>−log₁₀ p = %{customdata[2]}<extra></extra>",
                ))
                fig.update_yaxes(categoryorder="array", categoryarray=present[::-1], showgrid=True)
                card(style(fig, height=max(150, 38 * len(present) + 50)), "Alert timeline",
                     "Each dot is an alerted API call; darker means many calls at once.")

                c1, c2 = st.columns(2)
                pst = sorted(inc["posterior"].items(), key=lambda kv: kv[1])
                fig = go.Figure(go.Bar(
                    y=[TYPE_LABEL[k].capitalize() for k, _ in pst], x=[v for _, v in pst], orientation="h",
                    marker_color=[BLUE if k == inc["campaign_type"] else GRAY for k, _ in pst],
                    text=[f"{v:.0%}" if v >= 0.01 else "" for _, v in pst], textposition="outside",
                    textfont=dict(color=INK), cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>",
                ))
                fig.update_xaxes(range=[0, 1.3], showticklabels=False)
                fig.update_yaxes(showgrid=False)
                with c1:
                    card(style(fig, 220), "Campaign posterior", "Kill-chain model, per campaign type.")
                with c2:
                    with st.container(border=True):
                        st.markdown("**Most anomalous calls**")
                        st.caption("Count within the incident.")
                        st.dataframe(pd.DataFrame(list(inc["top_apis"].items()), columns=["API", "Calls"]),
                                     hide_index=True, width="stretch", height=213)

                st.markdown('<div class="ss-label">Response</div>', unsafe_allow_html=True)
                decided = approvals.get(inc["id"], {})
                labels = {"executed": "Executed (dry run)", "awaiting_approval": "Awaiting approval", "skipped": "Skipped"}
                for act in inc["actions"]:
                    status = decided.get(act["id"], act["status"])
                    status_txt = {"approved": "Approved · executed (dry run)", "rejected": "Rejected"}.get(status, labels.get(status, status))
                    r1, r2, r3 = st.columns([5, 3, 2], vertical_alignment="center")
                    r1.markdown(f'<div class="ss-action"><div class="t">{act["title"]}</div>'
                                f'<div class="g">{html.escape(act["target"])} · {act["reason"]}</div></div>', unsafe_allow_html=True)
                    icon = {"executed": ":material/check_circle:", "approved": ":material/check_circle:",
                            "awaiting_approval": ":material/pending:", "rejected": ":material/cancel:",
                            "skipped": ":material/remove_circle:"}.get(status, "")
                    r2.markdown(f"{icon} {status_txt}")
                    if status == "awaiting_approval":
                        b1, b2 = r3.columns(2)
                        if b1.button("", icon=":material/check:", key=f"ok-{inc['id']}-{act['id']}", help="Approve"):
                            save_approval(inc["id"], act["id"], "approved")
                            st.rerun()
                        if b2.button("", icon=":material/close:", key=f"no-{inc['id']}-{act['id']}", help="Reject"):
                            save_approval(inc["id"], act["id"], "rejected")
                            st.rerun()

                with st.expander("Simulation ground truth"):
                    t = inc.get("truth", {})
                    st.markdown(f"Malicious: **{t.get('malicious')}** · type: **{t.get('type')}** · "
                                f"campaigns: {', '.join(t.get('campaigns', [])) or '–'} · scenario: `{t.get('scenario')}`")

# ---------- activity ----------

with tab_act:
    hourly = events.set_index("ts").resample("1h").agg(events=("event_id", "size"), alerts=("alert", "sum"))
    base_end = pd.Timestamp(meta["baseline_end"])

    def shade(fig: go.Figure, labels: bool) -> None:
        fig.add_vrect(x0=hourly.index.min(), x1=base_end, fillcolor="#f1f1f3", line_width=0, layer="below")
        for c in camps:
            fig.add_vrect(x0=c["start"], x1=pd.Timestamp(c["end"]) + pd.Timedelta(minutes=30),
                          fillcolor="rgba(220,60,61,0.10)", line_width=0, layer="below")
            if labels:
                fig.add_annotation(x=c["start"], y=1, yref="paper", text=c["id"], showarrow=False, xanchor="left",
                                   yanchor="bottom", font=dict(size=10, color=INK_2))

    fig = go.Figure(go.Scatter(x=hourly.index, y=hourly["events"], mode="lines", line=dict(color=BLUE, width=2),
                               fill="tozeroy", fillcolor="rgba(37,125,224,0.08)",
                               hovertemplate="%{x|%b %-d %H:00}<br>%{y:,} events<extra></extra>"))
    shade(fig, labels=True)
    style(fig, 220).update_layout(margin=dict(t=22))
    card(fig, "API calls per hour",
         "Grey: baseline window used to fit the detector. Red bands: simulated attack campaigns (ground truth).")

    fig = go.Figure(go.Bar(x=hourly.index, y=hourly["alerts"], marker_color=BLUE,
                           hovertemplate="%{x|%b %-d %H:00}<br>%{y} alerts<extra></extra>"))
    shade(fig, labels=False)
    card(style(fig, 180).update_layout(bargap=0.1), "Alerts per hour")

    c1, c2 = st.columns(2)
    al = post[post["alert"]]
    for col, key, title in ((c1, "principal", "Alerts by identity"), (c2, "api", "Alerts by API call")):
        top = al[key].value_counts().head(10)[::-1]
        fig = go.Figure(go.Bar(y=top.index, x=top.values, orientation="h", marker_color=BLUE, width=0.6,
                               text=top.values, textposition="outside", textfont=dict(color=INK), cliponaxis=False,
                               hovertemplate="%{y}: %{x}<extra></extra>"))
        fig.update_xaxes(showticklabels=False, showgrid=False)
        fig.update_yaxes(showgrid=False)
        with col:
            card(style(fig, 320), title, "Top 10, after the baseline window.")

# ---------- evaluation ----------

with tab_eval:
    rep = load_eval(_mtime(EVAL_PATH))
    top = st.columns([4, 1])
    top[0].markdown("Held-out benchmark: the attack-path model is trained on simulated environments with seeds "
                    "1000–1007 and scored on unseen seeds. Detector thresholds come from each environment's baseline window only.")
    n_seeds = top[1].number_input("Seeds", 2, 20, 5, label_visibility="collapsed")
    if top[1].button("Run evaluation", width="stretch"):
        with st.spinner(f"Evaluating on {n_seeds} held-out environments…"):
            evaluate.run(list(range(100, 100 + int(n_seeds))))
        st.cache_data.clear()
        st.rerun()

    if rep is None:
        st.info("No evaluation yet. Run it here or with `python -m swarmshield eval`.")
    else:
        s = rep["summary"]
        m = lambda k: s[k]["mean"]
        sd = lambda k: s[k]["std"]
        cols = st.columns(5)
        vals = [
            ("Event PR-AUC", f"{m('events.fused.pr_auc'):.2f}", f"± {sd('events.fused.pr_auc'):.2f} · fused detector"),
            ("Campaigns detected", f"{m('campaigns.fused.detection_rate'):.0%}", f"{m('campaigns.fused.pre_objective_rate'):.0%} before objective"),
            ("Median time to detect", f"{m('campaigns.fused.median_ttd_min'):.0f} min", f"± {sd('campaigns.fused.median_ttd_min'):.0f} min"),
            ("Triage ROC-AUC", f"{m('incidents.triage_roc_auc'):.2f}", f"{m('incidents.alerts_per_incident'):.0f} alerts per incident"),
            ("Next-tactic top-3", f"{m('forecast.kill_chain_top3'):.0%}", f"top-1 {m('forecast.kill_chain_top1'):.0%}"),
        ]
        for c, (l, v, sub) in zip(cols, vals):
            c.markdown(tile(l, v, sub), unsafe_allow_html=True)
        st.write("")

        names = {"iforest": "Isolation Forest", "ueba": "Identity baseline", "rules": "Signature rules", "fused": "Fused (Fisher)"}

        def compare(metric: str, title: str, caption: str, keys=("iforest", "ueba", "rules", "fused"), labels=names):
            y = [labels[k] for k in keys]
            x = [m(metric.format(k)) for k in keys]
            e = [sd(metric.format(k)) for k in keys]
            fig = go.Figure(go.Bar(
                y=y, x=x, orientation="h", width=0.55,
                marker_color=[BLUE if k in ("fused", "kill_chain_top1") else GRAY for k in keys],
                customdata=e, text=[f"{v:.0%}" for v in x], textposition="outside", textfont=dict(color=INK),
                cliponaxis=False, hovertemplate="%{y}: %{x:.1%} ± %{customdata:.1%}<extra></extra>",
            ))
            fig.update_xaxes(range=[0, 1.18], tickformat=".0%", showgrid=True, gridcolor=GRID)
            fig.update_yaxes(showgrid=False)
            card(style(fig, 230), title, caption)

        c1, c2, c3 = st.columns(3)
        with c1:
            compare("events.{}.pr_auc", "Event-level PR-AUC", "Mean across seeds; hover for the spread.")
        with c2:
            compare("campaigns.{}.pre_objective_rate", "Caught before the objective",
                    "Share of campaigns alerted before encryption, exfiltration, etc.")
        with c3:
            compare("forecast.{}", "Next-tactic forecast, top-1", "Campaign-conditioned vs. simpler baselines.",
                    keys=("most_frequent_top1", "pooled_markov_top1", "kill_chain_top1"),
                    labels={"most_frequent_top1": "Most frequent", "pooled_markov_top1": "Pooled Markov",
                            "kill_chain_top1": "Kill chain"})
        with st.expander("Full results table"):
            st.markdown(evaluate.to_markdown(rep))

# ---------- event log ----------

with tab_log:
    f1, f2, f3, f4 = st.columns([2, 2, 1.2, 1])
    who = f1.multiselect("Identity", sorted(events["principal"].unique()), placeholder="All identities")
    api = f2.multiselect("API call", sorted(events["api"].unique()), placeholder="All API calls")
    min_score = f3.slider("Minimum −log₁₀ p", 0.0, 12.0, 0.0, 0.5,
                          help="Fused anomaly significance. 3 means a 1-in-1,000 event under the baseline.")
    only_alerts = f4.toggle("Alerts only", value=True)
    view = events
    if who:
        view = view[view["principal"].isin(who)]
    if api:
        view = view[view["api"].isin(api)]
    if only_alerts:
        view = view[view["alert"]]
    view = view[view["surprise"] >= min_score].sort_values("ts", ascending=False)
    st.caption(f"{len(view):,} events" + (" · showing latest 5,000" if len(view) > 5000 else ""))
    st.dataframe(
        view.head(5000)[["ts", "principal", "api", "src_ip", "region", "user_agent", "error", "surprise", "iforest", "ueba", "rules"]],
        hide_index=True, width="stretch", height=560,
        column_config={
            "ts": st.column_config.DatetimeColumn("Time (UTC)", format="MMM D, HH:mm:ss"),
            "principal": "Identity", "api": "API call", "src_ip": "Source IP", "region": "Region",
            "user_agent": "User agent", "error": "Error",
            "surprise": st.column_config.ProgressColumn("Anomaly (−log₁₀ p)", min_value=0, max_value=12, format="%.1f"),
            "iforest": st.column_config.NumberColumn("iForest", format="%.3f"),
            "ueba": st.column_config.NumberColumn("UEBA", format="%.3f"),
            "rules": st.column_config.NumberColumn("Rules", format="%.3f"),
        },
    )
