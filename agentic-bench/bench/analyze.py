"""Turn benchmark CSV logs into the article's figures and summary tables.

Usage:
  python -m bench.analyze --csv results/mock.csv --label mock --outdir figures
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


def latency_decomposition(df, label, outdir):
    """Stacked bar: where end-to-end time goes, per task type."""
    by = df.groupby("task_type").agg(
        model=("model_latency_s", "sum"),
        tool=("tool_latency_s", "sum"),
        approval=("approval_pause_s", "sum"),
    )
    # express as average seconds per task instance
    n_runs = df.groupby("task_type")["run_id"].nunique()
    by = by.div(n_runs, axis=0)
    ax = by.plot(kind="bar", stacked=True, figsize=(6.4, 3.6),
                 color=["#2f6db5", "#e08a1e", "#9c9c9c"])
    ax.set_ylabel("avg seconds per task")
    ax.set_xlabel("")
    ax.set_title("Where end-to-end agent latency goes")
    ax.legend(title="", loc="upper left")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    p = os.path.join(outdir, "fig_latency_decomposition_%s.png" % label)
    plt.savefig(p); plt.close()
    return p


def fanout_and_amplification(df, label, outdir):
    """Tool calls and retry attempts per task: traffic amplification."""
    g = df[df["tool"].fillna("").astype(str).str.strip() != ""].groupby(["task_type", "run_id"]).agg(
        tool_calls=("tool", "count"),
        attempts=("tool_attempts", "sum"),
    ).reset_index()
    summ = g.groupby("task_type").agg(
        calls=("tool_calls", "mean"),
        attempts=("attempts", "mean"),
    )
    ax = summ.plot(kind="bar", figsize=(6.4, 3.6),
                   color=["#2f6db5", "#c0392b"])
    ax.set_ylabel("avg per task")
    ax.set_xlabel("")
    ax.set_title("Tool fan-out and retry amplification")
    ax.legend(["tool calls", "total attempts (incl. retries)"])
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    p = os.path.join(outdir, "fig_fanout_%s.png" % label)
    plt.savefig(p); plt.close()
    return p


def memory_growth(df, label, outdir):
    """Memory / KV-cache growth across turns. Uses peak_mem_mb (mock, mlx)
    or kv_cache_pct (vllm), whichever is present."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    metric = None
    if df["peak_mem_mb"].notna().any():
        metric, ylab = "peak_mem_mb", "peak memory (MB)"
    elif df["kv_cache_pct"].notna().any():
        metric, ylab = "kv_cache_pct", "KV-cache utilization (%)"
    if metric is None:
        plt.close(); return None
    for tt, sub in df.groupby("task_type"):
        m = sub.groupby("turn_idx")[metric].mean()
        ax.plot(m.index, m.values, marker="o", label=tt)
    ax.set_xlabel("turn index")
    ax.set_ylabel(ylab)
    ax.set_title("Serving-memory pressure grows across agent turns")
    ax.legend()
    plt.tight_layout()
    p = os.path.join(outdir, "fig_memory_growth_%s.png" % label)
    plt.savefig(p); plt.close()
    return p


def cost_per_task(df, label, outdir, in_price=0.3, out_price=0.6):
    """Estimated cost per completed task from token volume.
    Prices are USD per 1M tokens; carried context inflates input tokens."""
    g = df.groupby(["task_type", "run_id"]).agg(
        ptok=("prompt_tokens", "sum"),
        gtok=("gen_tokens", "sum"),
    ).reset_index()
    if g["ptok"].isna().any() or g["gtok"].isna().any():
        return None
    g["cost"] = g["ptok"] / 1e6 * in_price + g["gtok"] / 1e6 * out_price
    summ = g.groupby("task_type")["cost"].mean()
    ax = summ.plot(kind="bar", figsize=(6.4, 3.6), color="#2f6db5")
    ax.set_ylabel("avg cost per task (USD)")
    ax.set_xlabel("")
    ax.set_title("Cost per completed task (token-driven)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    p = os.path.join(outdir, "fig_cost_%s.png" % label)
    plt.savefig(p); plt.close()
    return p


def summary_table(df, label, outdir):
    g = df.groupby("task_type")
    tbl = pd.DataFrame({
        "turns": g["turn_idx"].max() + 1,
        "tool_calls": g.apply(lambda d: (d["tool"].fillna("").astype(str).str.strip() != "").sum() / d["run_id"].nunique()),
        "total_attempts": g["tool_attempts"].sum() / g["run_id"].nunique(),
        "prompt_tokens": g["prompt_tokens"].sum() / g["run_id"].nunique(),
        "gen_tokens": g["gen_tokens"].sum() / g["run_id"].nunique(),
        "model_latency_s": g["model_latency_s"].sum() / g["run_id"].nunique(),
        "tool_latency_s": g["tool_latency_s"].sum() / g["run_id"].nunique(),
    }).round(2)
    p = os.path.join(outdir, "table_summary_%s.csv" % label)
    tbl.to_csv(p)
    return p, tbl


def main(csv_path, label, outdir):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(csv_path)
    made = []
    for fn in (latency_decomposition, fanout_and_amplification,
               memory_growth, cost_per_task):
        try:
            p = fn(df, label, outdir)
            if p:
                made.append(p)
        except Exception as e:
            print("skip %s: %s" % (fn.__name__, e))
    p, tbl = summary_table(df, label, outdir)
    made.append(p)
    print("\nWorkload summary (%s):" % label)
    print(tbl.to_string())
    print("\nArtifacts:")
    for m in made:
        print("  " + m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--outdir", default="figures")
    a = ap.parse_args()
    main(a.csv, a.label, a.outdir)
