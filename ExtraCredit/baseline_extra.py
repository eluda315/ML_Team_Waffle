"""
Extra credit (TrafficSliver) baseline.

공통 과제 baseline.ipynb 와 같은 규칙(stratified 8:2, random_state=42, 같은 평가 함수,
Logistic Regression + Random Forest 200 trees)을 extra credit 데이터에 적용한다.

입력: preprocess_cells.py 가 만든 두 파일 (ExtraCredit/DataSet/cache/)
  cells_full_skip0.npz   앞 패킷을 제거하지 않은 feature  -> split 뷰에 사용
  cells_full_skip41.npz  앞 41개 패킷을 제거한 feature      -> join 뷰에 사용 (시작 패턴 누출 방지)

시나리오
  A_split_pooled : 유효한 split_0~4 파일 각각을 하나의 instance 로 본다 (조교님 안내 원문).
                   공격자가 경로 하나만 본다는 가정.
  B_join_skip41  : join 파일 (방어 전 전체 트래픽으로 해석). 비교용 기준선.
  B_join_skip0   : 진단용. 앞부분을 안 지운 join. 시작 패턴 때문에 open-world 점수가 부풀려진다.
  C_concat5      : 같은 방문의 split 5개 feature 를 이어붙임 (비어 있는 split 은 0 + 유효 표시 열).
                   공격자가 5개 경로를 다 본다는 가정.

분할(누수 방지): 먼저 "방문(visit = 파일 6개 묶음)" 단위로 stratified 8:2 로 나눈다.
같은 방문에서 나온 split 파일들은 모두 같은 쪽(train 또는 test)에만 들어간다.

사용 예:
  python baseline_extra.py
  python baseline_extra.py --scenarios B_join_skip41 --models RandomForest
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2
SPLIT_VIEWS = [f"split_{i}" for i in range(5)]
TASKS = ("closed", "open_binary", "open_multi")
ALL_SCENARIOS = ("A_split_pooled", "B_join_skip41", "B_join_skip0", "C_concat5")


# ---------------------------------------------------------------------------
# 평가 함수: baseline.ipynb 의 것과 같다.
# ---------------------------------------------------------------------------
def eval_closed(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred)}


def eval_open_binary(y_true, y_score, thr=0.5):
    """y_true in {1,-1}, y_score = mon 일 확률"""
    pos = (y_true == 1)
    pred_pos = (y_score >= thr)
    tp, fp = (pred_pos & pos).sum(), (pred_pos & ~pos).sum()
    return {"TPR": tp / pos.sum(),
            "FPR": fp / (~pos).sum(),
            "precision": tp / max(tp + fp, 1),
            "roc_auc": roc_auc_score(pos, y_score),
            "pr_auc": average_precision_score(pos, y_score)}


def eval_open_multi(y_true, y_pred):
    """y_true/y_pred in {0..94, -1}"""
    mon, pred_mon = (y_true >= 0), (y_pred >= 0)
    return {"TPR": (y_pred[mon] == y_true[mon]).mean(),
            "FPR": pred_mon[~mon].mean(),
            "precision": (y_pred[pred_mon] == y_true[pred_mon]).mean() if pred_mon.any() else 0.0,
            "accuracy": accuracy_score(y_true, y_pred)}


def make_models(rf_trees):
    return {
        "LogisticRegression": make_pipeline(StandardScaler(),
                                            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "RandomForest": RandomForestClassifier(n_estimators=rf_trees, random_state=RANDOM_STATE, n_jobs=-1),
    }


# ---------------------------------------------------------------------------
# 데이터 준비
# ---------------------------------------------------------------------------
def load_data(cache_dir):
    z0 = np.load(cache_dir / "cells_full_skip0.npz")
    z41 = np.load(cache_dir / "cells_full_skip41.npz")
    for k in ("site", "inst", "is_mon"):
        assert np.array_equal(z0[k], z41[k]), f"두 cache 의 '{k}' 순서가 다릅니다"
    return z0, z41


def visit_split(y_visit):
    """방문 단위 stratified 8:2. 반환: train/test 방문 번호"""
    return train_test_split(np.arange(len(y_visit)), test_size=TEST_SIZE,
                            stratify=y_visit, random_state=RANDOM_STATE)


def build_scenario(name, z0, z41, y_visit):
    """-> X (행 = instance), y (사이트 0..94 / -1), visit (그 행이 속한 방문 번호)"""
    n_visit = len(y_visit)
    if name == "A_split_pooled":
        Xs, ys, vs = [], [], []
        for v in SPLIT_VIEWS:
            ok = z0[f"valid_{v}"]
            Xs.append(z0[f"X_{v}"][ok])
            ys.append(y_visit[ok])
            vs.append(np.flatnonzero(ok))
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(vs)
    if name == "B_join_skip41":
        assert z41["valid_join"].all()
        return z41["X_join"], y_visit, np.arange(n_visit)
    if name == "B_join_skip0":
        assert z0["valid_join"].all()
        return z0["X_join"], y_visit, np.arange(n_visit)
    if name == "C_concat5":
        valid = np.stack([z0[f"valid_{v}"] for v in SPLIT_VIEWS], axis=1)
        X = np.hstack([z0[f"X_{v}"] for v in SPLIT_VIEWS] + [valid.astype(np.float32)])
        keep = valid.any(axis=1)                      # 5개가 전부 비어 있는 방문은 제외
        return X[keep], y_visit[keep], np.flatnonzero(keep)
    raise ValueError(name)


def get_task(task, X, y, visit, tr_visit_mask, te_visit_mask):
    tr, te = tr_visit_mask[visit], te_visit_mask[visit]
    if task == "closed":
        tr, te = tr & (y >= 0), te & (y >= 0)
        yy = y
    elif task == "open_binary":
        yy = np.where(y >= 0, 1, -1)
    else:
        yy = y
    return X[tr], yy[tr], X[te], yy[te]


# ---------------------------------------------------------------------------
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(here / "DataSet" / "cache"))
    ap.add_argument("--out-dir", default=str(here / "results"))
    ap.add_argument("--scenarios", nargs="+", default=list(ALL_SCENARIOS), choices=ALL_SCENARIOS)
    ap.add_argument("--models", nargs="+", default=["LogisticRegression", "RandomForest"])
    ap.add_argument("--rf-trees", type=int, default=200)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z0, z41 = load_data(Path(a.cache_dir))
    y_visit = np.where(z0["is_mon"], z0["site"], -1)

    tr_v, te_v = visit_split(y_visit)
    assert len(np.intersect1d(tr_v, te_v)) == 0 and len(tr_v) + len(te_v) == len(y_visit)
    tr_mask = np.zeros(len(y_visit), bool); tr_mask[tr_v] = True
    te_mask = np.zeros(len(y_visit), bool); te_mask[te_v] = True
    print(f"방문 {len(y_visit)}개 -> train {len(tr_v)} / test {len(te_v)} (stratified 8:2, random_state={RANDOM_STATE})",
          flush=True)

    results = []
    for sc in a.scenarios:
        X, y, visit = build_scenario(sc, z0, z41, y_visit)
        print(f"\n=== {sc}: X={X.shape} ===", flush=True)
        for task in TASKS:
            X_tr, y_tr, X_te, y_te = get_task(task, X, y, visit, tr_mask, te_mask)
            print(f"  [{task}] train={X_tr.shape[0]} test={X_te.shape[0]} classes={len(np.unique(y_tr))}", flush=True)
            for name, model in make_models(a.rf_trees).items():
                if name not in a.models:
                    continue
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_tr, y_tr)
                if task == "closed":
                    m = eval_closed(y_te, model.predict(X_te))
                elif task == "open_binary":
                    s = model.predict_proba(X_te)[:, list(model.classes_).index(1)]
                    m = eval_open_binary(y_te, s)
                else:
                    m = eval_open_multi(y_te, model.predict(X_te))
                sec = round(time.time() - t0, 1)
                results.append({"scenario": sc, "task": task, "model": name,
                                "n_train": len(y_tr), "n_test": len(y_te), **m, "fit_sec": sec})
                print(f"    {name:20s} " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()) + f"   ({sec:.0f}s)",
                      flush=True)
                pd.DataFrame(results).round(4).to_csv(out_dir / "baseline_extra_results.csv", index=False)

    print(f"\n저장: {out_dir / 'baseline_extra_results.csv'}")


if __name__ == "__main__":
    main()
