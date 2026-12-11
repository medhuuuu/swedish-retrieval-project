"""Step 8a: collect results/*.csv into the final report tables + figure.
Run from the repo root:  python scripts/make_report_tables.py
Needs: results/step6_summary.csv, step12_summary.csv, step13_results.csv, step13_tuned_params.csv, step13_latency.csv
Writes: results/final_main_table.csv/.tex, final_rerank_table.csv/.tex, final_ladder.png
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "results"
rd = lambda f: pd.read_csv(os.path.join(R, f))
s6, s12, s13 = rd("step6_summary.csv"), rd("step12_summary.csv"), rd("step13_results.csv")
prm, lat = rd("step13_tuned_params.csv"), rd("step13_latency.csv")
DS = ["swedn", "swefaq"]; COLS = ["nDCG@10", "R@1", "R@3", "R@10"]
NAME = {"swedn": "Swedn (test_, n=1024)", "swefaq": "SweFAQ (5-fold CV, n=513)"}

def pick(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items(): m &= (df[k] == v).values
    r = df[m]
    if len(r) != 1: raise KeyError(f"expected 1 row for {kw}, got {len(r)}")
    return r.iloc[0]

# ---- best rerank config chosen by DEV nDCG (never by test)
best = {}
if not os.environ.get("FORCE_RUN"):
    dev = prm.groupby(["ds", "run", "pool"]).dev_ndcg.mean().reset_index()
    best = {ds: dev[dev.ds == ds].sort_values("dev_ndcg", ascending=False).iloc[0] for ds in DS}
# optional: use ONE rerank config for both datasets, e.g.  FORCE_RUN="CE-bge|bestchunk" FORCE_POOL=20 python scripts/make_report_tables.py
if os.environ.get("FORCE_RUN"):
    for ds in DS: best[ds] = pd.Series({"ds": ds, "run": os.environ["FORCE_RUN"], "pool": int(os.environ.get("FORCE_POOL", 20))})

LADDER = [  # (label, source, selector)
    ("BM25",                              s6,  dict(method="BM25 alone")),
    ("BM25 + char n-gram (M2)",           s6,  dict(method="M2-ngram alone")),
    ("Dense (E5-base)",                   s6,  dict(method="Dense alone")),
    ("Hybrid, equal RRF (BM25+E5-base)",  s6,  dict(method="Equal RRF: BM25+Dense")),
    ("Hybrid tuned (M2+E5-base)",         s6,  dict(method="Tuned M2-ngram+Dense")),
    ("Dense (E5-large)",                  s12, dict(system="e5-large", method="Dense alone")),
    ("Hybrid tuned (M2+E5-large)",        s12, dict(system="e5-large", method="Tuned M2+Dense")),
]
rows = []
for ds in DS:
    for lab, src, sel in LADDER:
        r = pick(src[src.ds == ds], **sel); rows.append({"ds": ds, "system": lab, **{c: r[c] for c in COLS}})
    b = best[ds]; rr = s13[(s13.ds == ds) & (s13.run == b.run) & (s13.pool == b.pool)]
    for meth, lab in [("First-stage (Hybrid*)", "  first stage of reranking run"), ("Tuned fusion", f"+ rerank ({b.run}, pool {int(b.pool)}, dev-selected)")]:
        r = pick(rr, method=meth); rows.append({"ds": ds, "system": lab, **{c: r[c] for c in COLS}})
main = pd.DataFrame(rows)
main.round(4).to_csv(os.path.join(R, "final_main_table.csv"), index=False)
with open(os.path.join(R, "final_main_table.tex"), "w") as f:
    for ds in DS:
        f.write(f"% {NAME[ds]}\n" + main[main.ds == ds].drop(columns="ds").round(3).to_latex(index=False, float_format="%.3f") + "\n")

# ---- rerank table: run x pool, tuned fusion + latency
rt = s13[s13.method == "Tuned fusion"].merge(lat[["ds", "run", "pool", "s/query"]], on=["ds", "run", "pool"], how="left")
rt = rt.merge(s13[s13.method == "First-stage (Hybrid*)"][["ds", "run", "pool", "nDCG@10"]].rename(columns={"nDCG@10": "first-stage"}), on=["ds", "run", "pool"])
rt["gain"] = rt["nDCG@10"] - rt["first-stage"]
rt = rt[["ds", "run", "pool", "first-stage", "nDCG@10", "gain", "R@10", "s/query"]].rename(columns={"nDCG@10": "tuned fusion"})
rt.round(4).to_csv(os.path.join(R, "final_rerank_table.csv"), index=False)
with open(os.path.join(R, "final_rerank_table.tex"), "w") as f:
    for ds in DS: f.write(f"% {NAME[ds]}\n" + rt[rt.ds == ds].drop(columns="ds").round(3).to_latex(index=False, float_format="%.3f") + "\n")

# ---- figure: the ladder (nDCG@10) per dataset  (clean style: no top/right/left border, light grid)
plt.rcParams.update({"font.size": 9})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
for ax, ds in zip(axes, DS):
    d = main[(main.ds == ds) & (~main.system.str.startswith("  first"))].reset_index(drop=True)
    d["short"] = d.system.str.replace(r"\(.*dev-selected\)", "(dev-selected)", regex=True)
    cols = ["#b8c0cc"] * len(d); cols[-1] = "#e8590c"
    ax.barh(range(len(d)), d["nDCG@10"], color=cols, height=0.68, zorder=3)
    for i, v in enumerate(d["nDCG@10"]): ax.text(v + .004, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold" if i == len(d) - 1 else "normal")
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.short); ax.invert_yaxis()
    ax.set_xlim(0.40, 0.90); ax.set_xlabel("nDCG@10"); ax.set_title(NAME[ds], fontsize=10, loc="left", fontweight="bold")
    for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
    ax.tick_params(left=False); ax.grid(axis="x", color="#e5e7eb", zorder=0)
plt.tight_layout(); plt.savefig(os.path.join(R, "final_ladder.png"), dpi=200)
print(main.round(3).to_string(index=False)); print(); print(rt.round(3).to_string(index=False))