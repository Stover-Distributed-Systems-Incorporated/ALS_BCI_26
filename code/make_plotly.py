"""
Build interactive Plotly figure specs (data + layout) from the real experiment CSVs, for embedding
with plotly.js on the website. No plotly dependency: we hand-construct the JSON that plotly.js reads.

Outputs (results/interactive/):
  fig1_decay.json  fig2_calibration.json  fig3_thewall.json  fig4_geometry.json   <- data files (Plotly specs)
  data/fig1_decay.csv ... fig4_geometry.csv                                        <- tidy raw data per figure
Backgrounds are transparent and grids are theme-neutral so the charts sit on a light or dark page.
"""
import os, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MT = ROOT / "code" / "analysis"
OUT = ROOT / "results" / "interactive"
os.makedirs(f"{OUT}/data", exist_ok=True)

C = dict(anchor="#2a7fb8", floor="#7bb6d6", future_early="#e08214", future_late="#b2182b",
         good="#2a924a", gold="#b8912a", bad="#b2182b", neutral="#6f767d", accent="#5e3c99")
GRID = "rgba(128,128,128,0.18)"; ZERO = "rgba(128,128,128,0.45)"; FONT = "#5b6169"
BASE_FONT = dict(family="system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif",
                 size=13, color=FONT)

def axis(title=None, **kw):
    a = dict(title=(dict(text=title) if title else None), showgrid=True, gridcolor=GRID,
             zeroline=False, linecolor=GRID, ticks="outside", tickcolor=GRID, ticklen=4,
             automargin=True)
    a.update(kw); return {k: v for k, v in a.items() if v is not None}

def base_layout(title, height=470, **kw):
    lay = dict(title=dict(text=title, x=0.5, xanchor="center", font=dict(size=17)),
               font=BASE_FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
               margin=dict(l=70, r=30, t=70, b=70), height=height, hovermode="closest",
               legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)"))
    lay.update(kw); return lay

def dump(fig, name):
    json.dump(fig, open(f"{OUT}/{name}.json", "w"), indent=1)

# ============================================================ FIG 1 — decay
d = pd.read_csv(f"{MT}/fixed_decay.csv")
d[["session", "day", "tag", "per"]].to_csv(f"{OUT}/data/fig1_decay.csv", index=False)
labels = {"anchor": "anchor (decoder trained here)", "floor": "held-out early (no drift)",
          "future_early": "future — early (months later)", "future_late": "future — late (~1.5–2 yr)"}
traces = []
for tag in ["anchor", "floor", "future_early", "future_late"]:
    s = d[d.tag == tag]
    traces.append(dict(type="scatter", mode="markers", name=labels[tag],
                       x=s.day.tolist(), y=s.per.round(2).tolist(), customdata=s.session.tolist(),
                       marker=dict(size=10, color=C[tag], line=dict(color="white", width=1)),
                       hovertemplate="%{customdata}<br>day %{x}<br>PER %{y:.1f}%<extra></extra>"))
anch = d[d.tag == "anchor"]; amean = float(anch.per.mean())
lay = base_layout("A frozen speech decoder fails forward in time",
                  xaxis=axis("Days since the decoder was trained"),
                  yaxis=axis("Phoneme error rate (%)  ↑ = worse", range=[0, 82]),
                  legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0)"))
lay["shapes"] = [
    dict(type="rect", xref="paper", x0=0, x1=1, yref="y", y0=float(anch.per.min()), y1=float(anch.per.max()),
         fillcolor=C["anchor"], opacity=0.06, line=dict(width=0), layer="below"),
    dict(type="line", xref="paper", x0=0, x1=1, yref="y", y0=amean, y1=amean,
         line=dict(color=C["anchor"], width=1, dash="dot"), opacity=0.7)]
lay["annotations"] = [
    dict(x=1, xref="paper", y=amean - 2.5, yref="y", text=f"anchor mean ≈ {amean:.0f}% PER",
         showarrow=False, xanchor="right", font=dict(color=C["anchor"], size=12)),
    dict(x=420, y=66, ax=210, ay=40, axref="x", ayref="y", xref="x", yref="y",
         text="catastrophic decay<br>(≈8% → 48–75%)", showarrow=True, arrowhead=2,
         arrowcolor=C["future_late"], font=dict(color=C["future_late"], size=12), align="left")]
dump(dict(data=traces, layout=lay), "fig1_decay")

# ============================================================ FIG 2 — calibration (2 panels)
pr = pd.read_csv(f"{MT}/calib_rotation_probe.csv")
v3 = pd.read_csv(f"{MT}/align_v3_3_calibration.csv")
pf = lambda cfg: round(float(pr[pr.config == cfg].recovered_frac.iloc[0]) * 100, 1)
v3f = lambda t: round(float(v3[(v3.test == t) & (v3.iteration == 0)].recovered_frac.iloc[0]) * 100, 1)
namesA = ["gradient-fit<br>(gentle)", "gradient-fit<br>(aggressive)", "closed-form<br>Procrustes"]
valsA = [pf("a_v2_lr.005_s200_gate"), pf("b_gd_lr0.1_s1000"), pf("c_procrustes_oracle")]
namesB = ["content<br>re-orientation", "full-space<br>rotation", "content<br>destroyed", "nothing<br>wrong"]
valsB = [v3f("content_rotation"), v3f("full_rotation"), v3f("projection_k100"), 0.0]
pd.DataFrame({"panel": ["A"]*3+["B"]*4, "label": ["gradient-fit gentle", "gradient-fit aggressive",
             "closed-form Procrustes", "content re-orientation", "full-space rotation",
             "content destroyed", "nothing wrong"], "pct_recovered": valsA+valsB}
             ).to_csv(f"{OUT}/data/fig2_calibration.csv", index=False)
tA = dict(type="bar", x=namesA, y=valsA, xaxis="x", yaxis="y", showlegend=False,
          marker=dict(color=[C["bad"], C["bad"], C["good"]]),
          hovertemplate="%{x}<br>%{y:.0f}% of gap recovered<extra></extra>")
tB = dict(type="bar", x=namesB, y=valsB, xaxis="x2", yaxis="y2", showlegend=False,
          marker=dict(color=[C["good"], C["gold"], C["bad"], C["neutral"]]),
          hovertemplate="%{x}<br>%{y:.0f}% of gap recovered<extra></extra>")
lay = base_layout("Building — and calibrating — an honest instrument", height=520,
                  xaxis=axis(domain=[0.0, 0.44], anchor="y"),
                  yaxis=axis("% of the accuracy gap recovered", range=[-120, 125], anchor="x"),
                  xaxis2=axis(domain=[0.56, 1.0], anchor="y2"),
                  yaxis2=axis("% of the accuracy gap recovered", range=[-10, 122], anchor="x2"))
def dline(xref, y): return dict(type="line", xref=xref, x0=-0.5, x1=(2.5 if xref=="x" else 3.5),
                                yref=("y" if xref=="x" else "y2"), y0=y, y1=y,
                                line=dict(color=(C["good"] if y else ZERO), width=1,
                                          dash=("dot" if y else "solid")), opacity=(0.5 if y else 1))
lay["shapes"] = [dline("x", 0), dline("x", 100), dline("x2", 0), dline("x2", 100)]
subttl = lambda x, t: dict(x=x, xref="paper", y=1.06, yref="paper", text=t, showarrow=False,
                           font=dict(size=14, color=FONT), xanchor="center")
ann = [subttl(0.20, "<b>Fitting the re-aiming map: what worked</b>"),
       subttl(0.80, "<b>Calibrated response to known ground truth</b>")]
for i, (n, v) in enumerate(zip(namesA, valsA)):
    txt = f"{v:.0f}%" + ("  (off scale)" if v < -100 else "")
    ann.append(dict(x=i, xref="x", y=(max(v, -100)+6 if v >= 0 else -108), yref="y", text=txt,
                    showarrow=False, font=dict(size=12, color=("#222" if v >= 0 else C["bad"]))))
subsB = ["readout drift", "≈ real drift", "content loss", "identity"]
for i, (v, s) in enumerate(zip(valsB, subsB)):
    ann.append(dict(x=i, xref="x2", y=v+4, yref="y2", text=f"{v:.0f}%", showarrow=False, font=dict(size=12)))
    ann.append(dict(x=i, xref="x2", y=(6 if v >= 20 else -6), yref="y2", text=s, showarrow=False,
                    font=dict(size=11, color=("white" if v >= 20 else FONT))))
ann.append(dict(x=2, xref="x2", y=48, yref="y2", ax=2, ay=v3f("projection_k100")+2, axref="x2", ayref="y2",
                text="→12%<br>under guard", showarrow=True, arrowhead=2, arrowcolor="#aaa",
                font=dict(size=11, color=FONT)))
lay["annotations"] = ann
lay["bargap"] = 0.45
dump(dict(data=[tA, tB], layout=lay), "fig2_calibration")

# ============================================================ FIG 3 — the wall (2 panels)
brk = pd.read_csv(f"{MT}/redteam_breakage_stress.csv"); rr = pd.read_csv(f"{MT}/redteam_realregime.csv")
b0 = brk[brk.iteration == 0]; rr0 = rr[rr.iteration == 0]
rot = b0[b0.kind == "rotation"]
loss = pd.concat([rr0[rr0.case.str.startswith("proj")], b0[b0.kind.isin(["diag", "dead", "affine"])]])
mix0 = rr0[rr0.case == "mixed_rot80_kill20"]
pd.concat([rot.assign(group="recoverable rotation"), loss.assign(group="content-loss / offset"),
           mix0.assign(group="realistic mix")])[["case", "f0_per", "align_agree", "group"]].to_csv(
           f"{OUT}/data/fig3a_alignment_vs_error.csv", index=False)
def scat(df, name, color, symbol, size=11):
    return dict(type="scatter", mode="markers", name=name, xaxis="x", yaxis="y",
                x=df.f0_per.round(2).tolist(), y=df.align_agree.round(3).tolist(),
                customdata=df.case.tolist(), marker=dict(size=size, color=color, symbol=symbol,
                line=dict(color="white", width=1)),
                hovertemplate="%{customdata}<br>induced PER %{x:.0f}%<br>agreement %{y:.0%}<extra></extra>")
tA = [scat(rot, "recoverable rotation", C["good"], "circle"),
      scat(loss, "content-loss / offset", C["bad"], "square"),
      scat(mix0, "realistic mix (right panel)", C["accent"], "star", 16)]
def line(df, name, color, sym):
    s = df.sort_values("iteration")
    return dict(type="scatter", mode="lines+markers", name=name, xaxis="x2", yaxis="y2",
                x=s.iteration.tolist(), y=(s.recovered_frac*100).round(1).tolist(),
                marker=dict(size=9, color=color, symbol=sym), line=dict(color=color, width=2),
                hovertemplate=name+"<br>iter %{x}<br>%{y:.0f}% recovered<extra></extra>")
tB = [line(brk[brk.case == "content_rot_80deg"], "pure re-orientation (content intact)", C["good"], "circle"),
      line(rr[rr.case == "proj_k70"], "content destroyed (k=70)", C["bad"], "square"),
      line(rr[rr.case == "mixed_rot80_kill20"], "realistic mix @ 56% PER (truth: ~half recoverable)", C["accent"], "star")]
pd.concat([brk[brk.case == "content_rot_80deg"], rr[rr.case.isin(["proj_k70", "mixed_rot80_kill20"])]]
          )[["case", "iteration", "recovered_frac"]].to_csv(f"{OUT}/data/fig3b_recovery_by_iter.csv", index=False)
lay = base_layout("Why the question can't be answered on this data", height=500,
                  xaxis=axis("Decoder error the transform induces (% PER)", domain=[0, 0.44], anchor="y", range=[0, 100]),
                  yaxis=axis("Forced-alignment frame agreement", anchor="x", range=[0, 1], tickformat=".0%"),
                  xaxis2=axis("Refinement iteration", domain=[0.56, 1.0], anchor="y2", dtick=1, range=[-0.15, 2.15]),
                  yaxis2=axis("% recovered  (negative = made it worse)", anchor="x2", range=[-15, 110]),
                  legend=dict(x=0.02, y=1.14, orientation="h", bgcolor="rgba(0,0,0,0)", font=dict(size=10.5)))
lay["shapes"] = [
    dict(type="rect", xref="x", x0=62, x1=75, yref="y", y0=0, y1=1, fillcolor=C["future_late"], opacity=0.12, line=dict(width=0), layer="below"),
    dict(type="rect", xref="x", x0=0, x1=20, yref="y", y0=0, y1=1, fillcolor=C["good"], opacity=0.08, line=dict(width=0), layer="below"),
    dict(type="line", xref="x", x0=47, x1=47, yref="y", y0=0, y1=1, line=dict(color=C["gold"], width=1.3, dash="dot")),
    dict(type="line", xref="x2", x0=-0.2, x1=2.2, yref="y2", y0=0, y1=0, line=dict(color=ZERO, width=1)),
    dict(type="rect", xref="x2", x0=-0.2, x1=2.2, yref="y2", y0=-15, y1=0, fillcolor=C["bad"], opacity=0.06, line=dict(width=0), layer="below")]
lay["annotations"] = [
    dict(x=0.20, xref="paper", y=1.06, yref="paper", text="<b>The instrument breaks where the data lives</b>", showarrow=False, font=dict(size=14, color=FONT), xanchor="center"),
    dict(x=0.80, xref="paper", y=1.06, yref="paper", text="<b>At realistic breakage, it fails silently</b>", showarrow=False, font=dict(size=14, color=FONT), xanchor="center"),
    dict(x=68, xref="x", y=0.05, yref="y", text="real late<br>sessions", showarrow=False, font=dict(size=11, color=C["future_late"])),
    dict(x=10, xref="x", y=0.05, yref="y", text="calibration<br>validated here", showarrow=False, font=dict(size=11, color=C["good"])),
    dict(x=48, xref="x", y=0.93, yref="y", text="max PER a pure<br>recoverable rotation<br>can even produce", showarrow=False, xanchor="left", font=dict(size=10.5, color="#8a6d1f"))]
dump(dict(data=tA + tB, layout=lay), "fig3_thewall")

# ============================================================ FIG 4 — geometry (2 panels)
g = pd.read_csv(f"{MT}/geometry_stats.csv")
g = g[g.tag.isin(["anchor", "floor", "future_early", "future_late"])]
g[["session", "day", "tag", "mean_principal_angle_deg", "participation_ratio"]].to_csv(
    f"{OUT}/data/fig4_geometry.csv", index=False)
tr = []
for i, tag in enumerate(["anchor", "floor", "future_early", "future_late"]):
    s = g[g.tag == tag]
    tr.append(dict(type="scatter", mode="markers", name=tag.replace("_", " "), xaxis="x", yaxis="y",
                   x=s.day.tolist(), y=s.mean_principal_angle_deg.round(1).tolist(), customdata=s.session.tolist(),
                   marker=dict(size=9, color=C[tag], line=dict(color="white", width=0.8)), legendgroup=tag,
                   hovertemplate="%{customdata}<br>day %{x}<br>%{y:.1f}°<extra></extra>"))
    tr.append(dict(type="scatter", mode="markers", name=tag.replace("_", " "), xaxis="x2", yaxis="y2",
                   x=s.day.tolist(), y=s.participation_ratio.round(1).tolist(), customdata=s.session.tolist(),
                   marker=dict(size=9, color=C[tag], line=dict(color="white", width=0.8)), legendgroup=tag,
                   showlegend=False, hovertemplate="%{customdata}<br>day %{x}<br>PR %{y:.0f}<extra></extra>"))
lay = base_layout("What kind of drift? (supporting, heavily caveated)", height=470,
                  xaxis=axis("Days since training", domain=[0, 0.44], anchor="y"),
                  yaxis=axis("Mean principal angle (°)", anchor="x", range=[25, 70]),
                  xaxis2=axis("Days since training", domain=[0.56, 1.0], anchor="y2"),
                  yaxis2=axis("Participation ratio (effective dim.)", anchor="x2"),
                  legend=dict(x=0.5, y=1.13, xanchor="center", orientation="h", bgcolor="rgba(0,0,0,0)"))
lay["annotations"] = [
    dict(x=0.20, xref="paper", y=1.05, yref="paper", text="<b>The code rotates over time…</b>", showarrow=False, font=dict(size=14, color=FONT), xanchor="center"),
    dict(x=0.80, xref="paper", y=1.05, yref="paper", text="<b>…and its effective dimensionality collapses</b>", showarrow=False, font=dict(size=14, color=FONT), xanchor="center")]
dump(dict(data=tr, layout=lay), "fig4_geometry")

# ---- self-contained preview.html (specs inlined so it opens by double-click, no server) ----
specs = {n: json.load(open(f"{OUT}/{n}.json")) for n in
         ["fig1_decay", "fig2_calibration", "fig3_thewall", "fig4_geometry"]}
divs = "\n".join(f'<figure><div id="{n}"></div></figure>' for n in specs)
preview = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Plotly preview — The Reader, Not the Book</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
 body{{font-family:system-ui,sans-serif;max-width:920px;margin:2rem auto;padding:0 1rem;color:#222}}
 figure{{margin:2.5rem 0}} h1{{font-size:1.3rem}}
 @media (prefers-color-scheme: dark){{body{{background:#111;color:#ddd}}}}
</style></head><body>
<h1>Interactive figure preview</h1>
<p>Hover for values; drag to zoom; double-click to reset. This file inlines the data so it opens
without a server. For the site, host the four <code>.json</code> files and use the fetch snippet in EMBED.md.</p>
{divs}
<script>
const SPECS = {json.dumps(specs)};
const dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
const CONFIG = {{responsive:true, displayModeBar:false}};
for (const [id, spec] of Object.entries(SPECS)) {{
  if (dark) {{ spec.layout.font = spec.layout.font || {{}}; spec.layout.font.color = '#cbd0d6'; }}
  Plotly.newPlot(id, spec.data, spec.layout, CONFIG);
}}
</script></body></html>"""
open(f"{OUT}/preview.html", "w").write(preview)

print("wrote Plotly specs + tidy CSVs + preview.html to", OUT)
for f in sorted(os.listdir(OUT)):
    if f.endswith((".json", ".html")): print("  ", f)
