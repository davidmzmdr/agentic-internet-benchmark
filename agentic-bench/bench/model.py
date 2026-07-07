"""Lightweight, validated performance model for multi-turn agent serving.

The model is deliberately simple and built to be calibrated from the
benchmark's measurements, then used to project to scales you cannot
physically run (more GPUs, more concurrent conversations).

Three small relationships, each fit by least squares from measured runs:

  per-turn model latency  ~  alpha * prompt_tokens + beta * gen_tokens + c0
  per-turn serving memory ~  gamma * sequence_length + base
  max concurrency on G    ~  G * (device_memory - model_weights) / (gamma * L)

We fit on half the runs and check the other half, reporting mean absolute
percentage error (MAPE). Then we project concurrency and throughput to a
multi-GPU, replica-based deployment, stating the assumptions plainly.

Usage:
  python -m bench.model --csv results/mlx.csv --label mlx --outdir figures \
        --free-mem-gb 40 --context-tokens 4000
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


def seq_len(df):
    return df["prompt_tokens"].astype(float) + df["gen_tokens"].astype(float)


def _lat_matrix(df):
    return np.column_stack([
        df["prompt_tokens"].astype(float).values,
        df["gen_tokens"].astype(float).values,
        np.ones(len(df)),
    ])


def fit_latency(df):
    coef, *_ = np.linalg.lstsq(_lat_matrix(df), df["model_latency_s"].astype(float).values, rcond=None)
    return coef  # alpha, beta, c0


def predict_latency(coef, df):
    return _lat_matrix(df) @ coef


def fit_memory(df):
    s = seq_len(df).values
    if df["peak_mem_mb"].notna().any():
        y = df["peak_mem_mb"].astype(float).values
        unit = "MB"
    elif df["kv_cache_pct"].notna().any():
        y = df["kv_cache_pct"].astype(float).values
        unit = "%"
    else:
        return None
    X = np.column_stack([s, np.ones(len(s))])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, unit  # gamma (per token), base


def mape(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    m = y != 0
    if not m.any():
        return float("nan")
    return float(np.mean(np.abs((y[m] - yhat[m]) / y[m])) * 100.0)


def apes(y, yhat):
    """Per-row absolute percentage errors, i.e. the distribution behind MAPE."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    m = y != 0
    return np.abs((y[m] - yhat[m]) / y[m]) * 100.0


def spread(arr):
    """Summarize an error distribution: mean, median, p90, and worst case."""
    arr = np.asarray(arr, float)
    if arr.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    return {"mean": float(np.mean(arr)), "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)), "max": float(np.max(arr))}


def _mem_arrays(df):
    """Return (measured_values, unit) for whichever memory signal is present."""
    if df["peak_mem_mb"].notna().any():
        return df["peak_mem_mb"].astype(float).values, "MB"
    if df["kv_cache_pct"].notna().any():
        return df["kv_cache_pct"].astype(float).values, "%"
    return None, None


def validate_loto(df):
    """Leave-one-task-out validation. For each task type, fit the constants on
    the other task types and predict the held-out one. This is the harder test:
    it checks whether the fitted constants transfer across workload shapes
    rather than memorize a single one. Returns one row per task type."""
    rows = []
    for t in sorted(df["task_type"].dropna().unique()):
        train = df[df["task_type"] != t]
        test = df[df["task_type"] == t]
        if len(train) < 3 or len(test) == 0:
            continue
        lc = fit_latency(train)
        lat_ape = apes(test["model_latency_s"].values, predict_latency(lc, test))
        row = {"task_type": t, "n_test": int(len(test)),
               "latency_mape": float(np.mean(lat_ape)) if lat_ape.size else float("nan"),
               "latency_p90": float(np.percentile(lat_ape, 90)) if lat_ape.size else float("nan")}
        fm = fit_memory(train)
        meas, unit = _mem_arrays(test)
        if fm and meas is not None and unit == fm[1]:
            s_test = seq_len(test).values
            pred = fm[0][0] * s_test + fm[0][1]
            mem_ape = apes(meas, pred)
            row["memory_mape"] = float(np.mean(mem_ape)) if mem_ape.size else float("nan")
            row["memory_unit"] = unit
        rows.append(row)
    return rows


def validate(df):
    train = df[df["run_id"] % 2 == 0]
    test = df[df["run_id"] % 2 == 1]
    if len(test) == 0:               # not enough runs to hold out
        train = test = df
    out = {}
    lc = fit_latency(train)
    out["latency_coef"] = lc
    out["latency_mape"] = mape(test["model_latency_s"].values, predict_latency(lc, test))
    fm = fit_memory(train)
    if fm:
        mc, unit = fm
        s_test = seq_len(test).values
        pred = mc[0] * s_test + mc[1]
        meas = (test["peak_mem_mb"] if unit == "MB" else test["kv_cache_pct"]).astype(float).values
        out["memory_coef"] = mc
        out["memory_unit"] = unit
        out["memory_mape"] = mape(meas, pred)
    return out, train, test


def project_concurrency(mem_coef, unit, df, device_mem_gb, weight_gb, gpus=(1, 2, 4, 8),
                        free_mem_gb=None, context_tokens=None):
    """Replica-based projection. Assumes data-parallel replicas; ignores
    cross-replica communication, which is appropriate for independent
    conversation serving. Needs the MB memory model (from the Mac run).

    Memory convention: if free_mem_gb is given it is memory already free of
    weights and is used directly; otherwise device_mem_gb is total memory and
    weight_gb is subtracted. Context: if context_tokens is given the projection
    uses that context length; otherwise the benchmark's measured mean sequence
    length is used."""
    if unit != "MB":
        return None
    L = float(context_tokens) if context_tokens else float(seq_len(df).mean())
    gamma = float(mem_coef[0])
    per_req_mb = max(gamma * L, 1e-6)
    free_gb = float(free_mem_gb) if free_mem_gb is not None else float(device_mem_gb) - float(weight_gb)
    avail_mb = free_gb * 1024.0
    c_single = max(avail_mb / per_req_mb, 0.0)
    rows = [{"gpus": g, "max_concurrent_conversations": int(round(c_single * g))} for g in gpus]
    return {"avg_context_tokens": round(L), "free_mem_gb": round(free_gb, 2),
            "per_request_mb": round(per_req_mb, 2),
            "single_gpu_concurrency": int(round(c_single)), "table": rows}


def fig_validation(train, test, v, label, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    # latency: measured vs predicted
    yp = predict_latency(v["latency_coef"], test)
    axes[0].scatter(test["model_latency_s"], yp, s=14, color="#2f6db5")
    lim = [0, max(test["model_latency_s"].max(), yp.max()) * 1.05]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_xlabel("measured model latency (s)")
    axes[0].set_ylabel("predicted (s)")
    axes[0].set_title("Latency model, held-out (MAPE %.1f%%)" % v.get("latency_mape", float("nan")))
    # memory: measured vs predicted
    if "memory_coef" in v:
        s = seq_len(test).values
        pred = v["memory_coef"][0] * s + v["memory_coef"][1]
        meas = (test["peak_mem_mb"] if v["memory_unit"] == "MB" else test["kv_cache_pct"]).astype(float).values
        axes[1].scatter(meas, pred, s=14, color="#1b9e77")
        lim2 = [min(meas.min(), pred.min()), max(meas.max(), pred.max())]
        axes[1].plot(lim2, lim2, "k--", lw=1)
        axes[1].set_xlabel("measured memory (%s)" % v["memory_unit"])
        axes[1].set_ylabel("predicted (%s)" % v["memory_unit"])
        axes[1].set_title("Memory model, held-out (MAPE %.1f%%)" % v.get("memory_mape", float("nan")))
    plt.tight_layout()
    p = os.path.join(outdir, "fig_validation_%s.png" % label)
    plt.savefig(p); plt.close()
    return p


# Cache-only memory cost of the datacenter model, from its architecture:
# Qwen3-8B stores K and V (2) x 36 layers x 8 KV heads x 128 dims x 2 bytes
# = 147,456 bytes per token, i.e. about 0.1475 MB per token at 16-bit precision.
QWEN3_8B_KV_MB_PER_TOKEN = 0.1475


def fig_projection(proj, gamma_mb_per_token, label, outdir):
    """Paper Figure 4: concurrent conversations on one replica against free GPU
    memory, for three average context lengths, computed from the fitted
    on-device memory slope (which bundles cache with activations and is
    therefore conservative). A dashed reference recomputes the 4k-token case
    with the cache-only constant of the datacenter model (Qwen3-8B, analytic),
    so the two constants visibly bracket the projection."""
    if not proj:
        return None
    free_gb = np.linspace(4, 80, 200)
    fig, ax = plt.subplots(figsize=(13.86, 5.38), dpi=300)
    for L, name, color in [(1000, "1k tokens", "#a8cbe4"),
                           (4000, "4k tokens", "#4a8ec2"),
                           (8000, "8k tokens", "#1f4e79")]:
        ax.plot(free_gb, free_gb * 1024.0 / (gamma_mb_per_token * L),
                color=color, lw=4.5, label=name)
    ax.plot(free_gb, free_gb * 1024.0 / (QWEN3_8B_KV_MB_PER_TOKEN * 4000.0),
            color="#444444", lw=2.8, ls="--",
            label="4k tokens, cache-only (Qwen3-8B, analytic)")
    x0 = proj["free_mem_gb"]; y0 = proj["single_gpu_concurrency"]
    ax.plot([x0], [y0], "o", color="#b35a1f", ms=14)
    ax.annotate("worked example:\n%.0f GB free, 4k ctx -> %d conv." % (x0, y0),
                xy=(x0, y0), xytext=(x0 - 6, y0 + 174), color="#b35a1f",
                fontsize=14, arrowprops=dict(arrowstyle="->", color="#b35a1f", lw=2.2))
    y1 = x0 * 1024.0 / (QWEN3_8B_KV_MB_PER_TOKEN * 4000.0)
    ax.plot([x0], [y1], "o", mfc="none", mec="#444444", ms=12, mew=2.4)
    ax.annotate("cache-only: ~%d conv." % round(y1),
                xy=(x0, y1), xytext=(x0 + 2, y1 - 16), color="#444444", fontsize=13,
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.6))
    ax.set_xlabel("free GPU memory after weights (GB)", fontsize=14)
    ax.set_ylabel("concurrent conversations (one replica)", fontsize=14)
    ax.set_title("First-order capacity projection from the fitted on-device "
                 "memory slope (%.2f MB/token)" % gamma_mb_per_token, fontsize=15)
    ax.tick_params(labelsize=13)
    ax.legend(title="avg carried context", frameon=False, loc="upper left",
              fontsize=13, title_fontsize=14)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 82)
    ax.set_ylim(0, None)
    plt.tight_layout()
    p = os.path.join(outdir, "fig_projection_%s.png" % label)
    plt.savefig(p, bbox_inches="tight", pad_inches=0.12); plt.close()
    return p


def main(csv_path, label, outdir, device_mem_gb, weight_gb, detailed=False,
         free_mem_gb=None, context_tokens=None):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(csv_path)
    v, train, test = validate(df)
    print("\n=== Performance model (%s) ===" % label)
    a, b, c0 = v["latency_coef"]
    print("latency (s) = %.6g*prompt_tokens + %.6g*gen_tokens + %.4g" % (a, b, c0))
    print("latency MAPE (held-out): %.1f%%" % v.get("latency_mape", float("nan")))
    if "memory_coef" in v:
        print("memory: gamma=%.6g %s/token, base=%.4g %s" %
              (v["memory_coef"][0], v["memory_unit"], v["memory_coef"][1], v["memory_unit"]))
        print("memory MAPE (held-out): %.1f%%" % v.get("memory_mape", float("nan")))
    proj = None
    if v.get("memory_unit") == "MB":
        proj = project_concurrency(v["memory_coef"], "MB", df, device_mem_gb, weight_gb,
                                   free_mem_gb=free_mem_gb, context_tokens=context_tokens)
        print("\nProjection (%.0fGB free after weights, context %d tokens):"
              % (proj["free_mem_gb"], proj["avg_context_tokens"]))
        for r in proj["table"]:
            print("  %d GPU(s): ~%d concurrent conversations" % (r["gpus"], r["max_concurrent_conversations"]))
    else:
        print("\n(memory reported as utilization %, used for cross-stack validation; "
              "run the Mac MB model for the concurrency projection)")
    if detailed:
        lat_ape = apes(test["model_latency_s"].values, predict_latency(v["latency_coef"], test))
        ls = spread(lat_ape)
        print("\nLatency error distribution (random held-out): "
              "mean %.1f%%  median %.1f%%  p90 %.1f%%  max %.1f%%"
              % (ls["mean"], ls["median"], ls["p90"], ls["max"]))
        if "memory_coef" in v:
            s = seq_len(test).values
            pred = v["memory_coef"][0] * s + v["memory_coef"][1]
            meas, _u = _mem_arrays(test)
            ms = spread(apes(meas, pred))
            print("Memory error distribution  (random held-out): "
                  "mean %.1f%%  median %.1f%%  p90 %.1f%%  max %.1f%%"
                  % (ms["mean"], ms["median"], ms["p90"], ms["max"]))
        print("\nLeave-one-task-out (fit on other tasks, predict the held-out task):")
        print("  %-22s %5s %10s %9s %10s" % ("task_type", "n", "lat MAPE", "lat p90", "mem MAPE"))
        for r in validate_loto(df):
            print("  %-22s %5d %9.1f%% %8.1f%% %10s"
                  % (r["task_type"], r["n_test"], r["latency_mape"], r["latency_p90"],
                     ("%.1f%%" % r["memory_mape"]) if "memory_mape" in r else "n/a"))

    figs = [fig_validation(train, test, v, label, outdir)]
    pf = fig_projection(proj, v["memory_coef"][0], label, outdir) if "memory_coef" in v else None
    if pf:
        figs.append(pf)
    print("\nFigures:")
    for f in figs:
        print("  " + f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--device-mem-gb", type=float, default=80.0,
                    help="memory of the GPU you are projecting to (e.g., 80 for an A100-80G)")
    ap.add_argument("--weight-gb", type=float, default=14.0,
                    help="model weight footprint in GB (e.g., ~14 for a 7B model in fp16)")
    ap.add_argument("--detailed", action="store_true",
                    help="also report the error distribution and leave-one-task-out validation")
    ap.add_argument("--free-mem-gb", type=float, default=None,
                    help="memory already free of weights, used directly "
                         "(overrides device-mem-gb minus weight-gb)")
    ap.add_argument("--context-tokens", type=float, default=None,
                    help="project at this context length instead of the "
                         "benchmark's measured mean sequence length")
    a = ap.parse_args()
    main(a.csv, a.label, a.outdir, a.device_mem_gb, a.weight_gb, detailed=a.detailed,
         free_mem_gb=a.free_mem_gb, context_tokens=a.context_tokens)
