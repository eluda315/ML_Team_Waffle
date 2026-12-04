"""
Extra credit 발표용 그림 2장을 만든다. (그림 글씨는 영어: 발표가 영어이기 때문)

  figures/figure1_data_overview.png    데이터 개요 (EDA)
      (a) trace 길이(패킷 수): join vs split
      (b) 앞 50개 패킷 위치별 mon/unmon 방향 분포 차이: join 에만 시작 패턴 차이가 있다
      (c) 방문 1번당 비어 있지 않은 split(경로) 개수
  figures/figure2_baseline_results.png baseline 결과 (results/baseline_extra_results.csv 필요)
      (a) Closed-world 정확도: join / split 하나 / split 5개 이어붙임
      (b) Open-world 이진 ROC-AUC: 앞부분 제거 전후 join, split

사용 예 (ExtraCredit 폴더에서, baseline_extra.py 를 먼저 실행한 뒤):
  python make_figures.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPLIT_VIEWS = [f"split_{i}" for i in range(5)]
N_SITES = 95
SKIP_PREFIX = 41
C_JOIN, C_SPLIT, C_CONCAT, C_GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#888888"

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def position_gap(heads, is_mon, npkt, n_pos=50):
    """위치별 |P(outgoing | mon) - P(outgoing | unmon)|. 길이가 n_pos 이상인 trace 만 사용(0 채움 방지)."""
    ok = npkt >= n_pos
    h, m = heads[ok][:, :n_pos], is_mon[ok]
    return np.abs((h[m] > 0).mean(0) - (h[~m] > 0).mean(0))


def figure1(cache_dir, out_path):
    z = np.load(cache_dir / "cells_full_skip0.npz")
    is_mon = z["is_mon"]

    n_join = z["npkt_join"]
    n_split = np.concatenate([z[f"npkt_{v}"][z[f"valid_{v}"]] for v in SPLIT_VIEWS])

    gap_join = position_gap(z["head_join"], is_mon, n_join)
    h_split = np.vstack([z[f"head_{v}"][z[f"valid_{v}"]] for v in SPLIT_VIEWS])
    m_split = np.concatenate([is_mon[z[f"valid_{v}"]] for v in SPLIT_VIEWS])
    gap_split = position_gap(h_split, m_split, n_split)

    n_valid = sum(z[f"valid_{v}"].astype(int) for v in SPLIT_VIEWS)
    counts = np.bincount(n_valid, minlength=6)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    ax = axes[0]
    bins = np.logspace(0, np.log10(max(n_join.max(), n_split.max()) + 1), 50)
    ax.hist(n_join, bins=bins, alpha=.65, density=True, color=C_JOIN, label="join (all paths merged)")
    ax.hist(n_split, bins=bins, alpha=.65, density=True, color=C_SPLIT, label="split (one path)")
    ax.set_xscale("log")
    ax.set(title="(a) Trace length", xlabel="packets per file (log scale)", ylabel="density")
    ax.legend()

    ax = axes[1]
    pos = np.arange(len(gap_join))
    ax.bar(pos, gap_join, color=C_JOIN, alpha=.8, label="join")
    ax.plot(pos, gap_split, color=C_SPLIT, lw=2, marker="o", ms=3, label="split (pooled)")
    ax.axhline(0.05, color="k", ls="--", lw=.8)
    ax.axvline(SKIP_PREFIX - 0.5, color="tab:red", lw=1.2)
    ax.text(SKIP_PREFIX - 1.5, 0.5, "first 41 packets\nremoved ->", color="tab:red", fontsize=9, ha="right")
    ax.set(title="(b) Monitored vs unmonitored: start-pattern gap",
           xlabel="packet position (0-based)", ylabel="|P(out | mon) - P(out | unmon)|")
    ax.legend(loc="upper right")

    ax = axes[2]
    xs = np.arange(0, 6)
    bars = ax.bar(xs, counts / counts.sum() * 100, color=C_SPLIT, alpha=.85)
    for b, c in zip(bars, counts):
        if c:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{c:,}", ha="center", fontsize=9)
    ax.set(title="(c) Non-empty split paths per visit", xlabel="number of non-empty split files (of 5)",
           ylabel="share of visits (%)", xticks=xs)

    fig.suptitle("Extra credit data: TrafficSliver (BWR) traffic, 38,000 visits (19,000 monitored + 19,000 unmonitored)",
                 fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def figure2(results_csv, out_path):
    r = pd.read_csv(results_csv)

    def get(sc, task, model, col):
        v = r[(r.scenario == sc) & (r.task == task) & (r.model == model)][col]
        return float(v.iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    ax = axes[0]
    scs = [("B_join_skip41", "join\n(no defense)", C_JOIN),
           ("A_split_pooled", "split\n(one path)", C_SPLIT),
           ("C_concat5", "split x5\n(concatenated)", C_CONCAT)]
    w = 0.38
    for j, (model, hatch, lab) in enumerate((("RandomForest", "", "Random Forest"),
                                             ("LogisticRegression", "//", "Logistic Regression"))):
        vals = [get(sc, "closed", model, "accuracy") for sc, _, _ in scs]
        xs = np.arange(len(scs)) + (j - 0.5) * w
        bars = ax.bar(xs, vals, w, color=[c for _, _, c in scs], hatch=hatch, edgecolor="white",
                      alpha=.9 if j == 0 else .55, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    guess = ax.axhline(1 / N_SITES, color="k", ls=":", lw=1.2, label="random guess (1/95)")
    ax.set_xticks(np.arange(len(scs)))
    ax.set_xticklabels([s for _, s, _ in scs])
    ax.set(ylim=(0, 1), ylabel="accuracy", title="(a) Closed-world accuracy (95 sites)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=C_GRAY, alpha=.9, label="Random Forest"),
                       plt.Rectangle((0, 0), 1, 1, fc=C_GRAY, alpha=.55, hatch="//", ec="white",
                                     label="Logistic Regression"), guess], loc="upper right")

    ax = axes[1]
    scs2 = [("B_join_skip0", "join\nstart kept", C_GRAY),
            ("B_join_skip41", "join\nfirst 41 removed", C_JOIN),
            ("A_split_pooled", "split\n(one path)", C_SPLIT),
            ("C_concat5", "split x5\n(concatenated)", C_CONCAT)]
    vals = [get(sc, "open_binary", "RandomForest", "roc_auc") for sc, _, _ in scs2]
    bars = ax.bar(np.arange(len(scs2)), vals, 0.55, color=[c for _, _, c in scs2], alpha=.9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", fontsize=9)
    ax.axhline(0.5, color="k", ls=":", lw=1.2, label="random guess (0.5)")
    ax.set_xticks(np.arange(len(scs2)))
    ax.set_xticklabels([s for _, s, _ in scs2])
    ax.set(ylim=(0.4, 1.05), ylabel="ROC-AUC", title="(b) Open-world binary ROC-AUC (Random Forest)")
    ax.legend(loc="upper right")

    fig.suptitle("Extra credit baseline: stratified 80:20 split by visit, random_state=42", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(here / "DataSet" / "cache"))
    ap.add_argument("--results-csv", default=str(here / "results" / "baseline_extra_results.csv"))
    ap.add_argument("--fig-dir", default=str(here / "figures"))
    a = ap.parse_args()

    fig_dir = Path(a.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    figure1(Path(a.cache_dir), fig_dir / "figure1_data_overview.png")
    figure2(Path(a.results_csv), fig_dir / "figure2_baseline_results.png")
    print("저장:", fig_dir / "figure1_data_overview.png")
    print("저장:", fig_dir / "figure2_baseline_results.png")


if __name__ == "__main__":
    main()
