"""
Extra credit 데이터(.cell) -> baseline과 같은 104개 feature 로 변환하는 스크립트.

- zip 을 풀지 않고 안에서 바로 읽습니다. (파일 11만 개를 풀 필요 없음)
- 파일을 하나 읽고 -> 숫자 104개로 요약하고 -> 원본은 바로 버립니다. 그래서 RAM 을 거의 쓰지 않습니다.
- 인스턴스 1개 = 파일 6개 (join, split_0 ~ split_4). 6가지 "뷰"를 각각 따로 저장합니다.
- feature 계산 함수(extract_features)는 baseline.ipynb 의 것을 그대로 복사했습니다.

사용 예 (터미널):
  python preprocess_cells.py --mon-zip mon.zip --unmon-zip unmon.zip --mon-sites 25 --unmon-count 5000 --tag small
  python preprocess_cells.py --mon-zip mon.zip --unmon-zip unmon.zip --tag full
"""
import argparse, os, re, time, zipfile
from multiprocessing import Pool

import numpy as np

N_CUMUL = 30          # baseline 과 동일
PKT_SIZE = 512        # baseline 과 동일
HEAD_LEN = 50         # 앞 50개 패킷의 방향을 저장 (시작 패턴 확인용)
VIEWS = ["join", "split_0", "split_1", "split_2", "split_3", "split_4"]

def extract_features(times, dirs):
    """한 trace -> {feature 이름: 값}. 모든 trace에서 같은 키/순서로 반환."""
    n = len(dirs)
    inc, out = dirs < 0, dirs > 0
    n_in = int(inc.sum()); n_out = n - n_in
    f = {}

    # (1) 패킷 수 / 비율 / 지속 시간
    f["n_total"], f["n_in"], f["n_out"] = n, n_in, n_out
    f["frac_in"], f["frac_out"] = n_in / n, n_out / n
    f["duration"] = float(times[-1])

    # (2) 처음/마지막 30개 패킷의 방향 개수 (k-FP)
    for tag, sl in (("first30", slice(0, 30)), ("last30", slice(-30, None))):
        seg = dirs[sl]
        f[f"n_in_{tag}"], f[f"n_out_{tag}"] = int((seg < 0).sum()), int((seg > 0).sum())

    # (3) 시간 통계: 전체/incoming/outgoing 각각의 패킷 간격 + 타임스탬프 사분위
    for tag, m in (("all", np.ones(n, bool)), ("in", inc), ("out", out)):
        t = times[m]; gaps = np.diff(t)
        f[f"gap_mean_{tag}"] = gaps.mean() if len(gaps) else 0.0
        f[f"gap_std_{tag}"]  = gaps.std()  if len(gaps) else 0.0
        f[f"gap_max_{tag}"]  = gaps.max()  if len(gaps) else 0.0
        q = np.percentile(t, [25, 50, 75, 100]) if len(t) else np.zeros(4)
        for p, v in zip((25, 50, 75, 100), q):
            f[f"t_p{p}_{tag}"] = v

    # (4) 초당 패킷 수
    per_sec = np.bincount(times.astype(np.int64))
    f["pps_mean"], f["pps_std"] = per_sec.mean(), per_sec.std()
    f["pps_min"], f["pps_max"], f["pps_median"] = per_sec.min(), per_sec.max(), np.median(per_sec)

    # (5) burst (같은 방향으로 연속된 패킷 묶음)
    starts = np.concatenate(([0], np.flatnonzero(np.diff(dirs) != 0) + 1))
    blen = np.diff(np.concatenate((starts, [n])))
    bdir = dirs[starts]
    f["n_bursts"], f["burst_mean"], f["burst_std"], f["burst_max"] = len(blen), blen.mean(), blen.std(), blen.max()
    for tag, sign in (("in", -1), ("out", 1)):
        bl = blen[bdir == sign]
        f[f"n_bursts_{tag}"]    = len(bl)
        f[f"burst_mean_{tag}"]  = bl.mean() if len(bl) else 0.0
        f[f"burst_max_{tag}"]   = bl.max()  if len(bl) else 0
        for th in (5, 10, 20):
            f[f"n_bursts_{tag}_gt{th}"] = int((bl > th).sum())
    signed = (bdir.astype(np.int64) * blen)[:10]
    for i in range(10):
        f[f"burst_first_{i}"] = signed[i] if i < len(signed) else 0

    # (6) 패킷 순서(위치) 통계 (k-FP ordering)
    pos = np.arange(n)
    for tag, m in (("in", inc), ("out", out)):
        p = pos[m]
        f[f"pos_mean_{tag}"] = p.mean() if len(p) else 0.0
        f[f"pos_std_{tag}"]  = p.std()  if len(p) else 0.0

    # (7) 20개 패킷 단위 outgoing 집중도 (k-FP concentration)
    conc = np.add.reduceat(out.astype(np.int64), np.arange(0, n, 20))
    f["conc_mean"], f["conc_std"], f["conc_median"], f["conc_max"] = conc.mean(), conc.std(), np.median(conc), conc.max()

    # (8) 누적 크기 시퀀스 (CUMUL): 요약 + N_CUMUL개 지점 보간
    cum = np.cumsum(dirs.astype(np.int64)) * PKT_SIZE
    f["cum_final"], f["cum_min"], f["cum_max"], f["cum_mean"] = cum[-1], cum.min(), cum.max(), cum.mean()
    for i, v in enumerate(np.interp(np.linspace(0, n - 1, N_CUMUL), pos, cum)):
        f[f"cumul_{i}"] = v

    return {k: float(v) for k, v in f.items()}


# ----------------------------------------------------------------------------
# 아래부터는 이번에 새로 만든 부분 (zip 읽기 / 병렬 처리 / 저장)
# ----------------------------------------------------------------------------
_ZF = None
_ZNAMES = None
_SKIP = 0
_NFEAT = None


def _init_worker(zip_path, skip_prefix):
    """프로세스마다 zip 을 한 번만 열어 둔다."""
    global _ZF, _ZNAMES, _SKIP
    _ZF = zipfile.ZipFile(zip_path)
    _ZNAMES = {i.filename.rsplit("/", 1)[-1]: i.filename for i in _ZF.infolist() if not i.is_dir()}
    _SKIP = skip_prefix


def _read_cell(fname):
    """.cell 파일 한 개 -> (시각 float64, 방향 int8). 빈 파일이면 길이 0."""
    raw = _ZF.read(_ZNAMES[fname])
    if not raw.strip():
        return np.zeros(0), np.zeros(0, np.int8)
    a = np.array(raw.split(), dtype=np.float64).reshape(-1, 3)   # 시각, 방향(+-1), 방향*512
    return np.abs(a[:, 0]), np.where(a[:, 1] > 0, 1, -1).astype(np.int8)


def _one_instance(inst_id):
    """인스턴스 1개 -> 6개 뷰 각각의 (feature, 유효 여부, 패킷 수, 앞 50개 방향)."""
    out = []
    for v in VIEWS:
        t, d = _read_cell(f"{inst_id}_{v}.cell")
        n = len(d)
        head = np.zeros(HEAD_LEN, np.int8)
        head[: min(n, HEAD_LEN)] = d[:HEAD_LEN]
        feat, ok = None, False
        if n > _SKIP:                                    # 앞부분을 잘라도 패킷이 남는 경우만 계산
            try:
                f = extract_features(t[_SKIP:] - t[_SKIP], d[_SKIP:])
                vals = np.array(list(f.values()), dtype=np.float64)
                if np.isfinite(vals).all():
                    feat, ok = vals.astype(np.float32), True
            except Exception:
                pass
        out.append((feat, ok, n, head))
    return out


def _list_instances(zip_path, is_mon, mon_sites, unmon_count):
    """zip 안의 인스턴스 id 목록 (정렬). 라벨(site)과 번호(inst)도 같이 만든다."""
    names = [i.filename.rsplit("/", 1)[-1] for i in zipfile.ZipFile(zip_path).infolist() if not i.is_dir()]
    ids = {re.sub(r"_(split_\d|join)\.cell$", "", n) for n in names}
    rows = []
    for s in ids:
        if is_mon:
            site, k = (int(x) for x in s.split("-"))
            if mon_sites is None or site < mon_sites:
                rows.append((site, k, s))
        else:
            k = int(s)
            if unmon_count is None or k < unmon_count:
                rows.append((-1, k, s))
    rows.sort()
    return rows


def _run(zip_path, rows, skip_prefix, workers, tag):
    ids = [r[2] for r in rows]
    t0 = time.time()
    res = []
    with Pool(workers, initializer=_init_worker, initargs=(zip_path, skip_prefix)) as pool:
        for i, r in enumerate(pool.imap(_one_instance, ids, chunksize=20), 1):
            res.append(r)
            if i % 2000 == 0 or i == len(ids):
                print(f"  [{tag}] {i}/{len(ids)}  ({time.time() - t0:.0f}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mon-zip", required=True)
    ap.add_argument("--unmon-zip", required=True)
    ap.add_argument("--mon-sites", type=int, default=None, help="사이트 0~N-1 만 사용 (예: 25 -> mon_25.zip 과 같은 범위)")
    ap.add_argument("--unmon-count", type=int, default=None, help="unmon 0~N-1 만 사용 (예: 5000 -> unmon_5000.zip 과 같은 범위)")
    ap.add_argument("--skip-prefix", type=int, default=0, help="앞에서 제거할 패킷 수 (기본 0 = 제거 안 함)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out-dir", default="cache")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    mon_rows = _list_instances(a.mon_zip, True, a.mon_sites, None)
    un_rows = _list_instances(a.unmon_zip, False, None, a.unmon_count)
    print(f"mon 인스턴스 {len(mon_rows)}개, unmon 인스턴스 {len(un_rows)}개, 뷰 {len(VIEWS)}개, "
          f"worker {a.workers}개, 앞 {a.skip_prefix}개 패킷 제거")

    mon_res = _run(a.mon_zip, mon_rows, a.skip_prefix, a.workers, "mon")
    un_res = _run(a.unmon_zip, un_rows, a.skip_prefix, a.workers, "unmon")
    rows = mon_rows + un_rows
    res = mon_res + un_res

    names = list(extract_features(np.arange(1, 61, dtype=np.float64), np.tile([-1, 1, -1], 20).astype(np.int8)).keys())
    out = dict(
        names=np.array(names),
        site=np.array([r[0] for r in rows], dtype=np.int16),          # mon 은 사이트 번호 0~94, unmon 은 -1
        inst=np.array([r[1] for r in rows], dtype=np.int32),          # 파일 이름의 뒷번호
        is_mon=np.array([True] * len(mon_rows) + [False] * len(un_rows)),
    )
    for j, v in enumerate(VIEWS):
        X = np.zeros((len(rows), len(names)), np.float32)
        for i, r in enumerate(res):
            if r[j][1]:
                X[i] = r[j][0]
        out[f"X_{v}"] = X
        out[f"valid_{v}"] = np.array([r[j][1] for r in res])
        out[f"npkt_{v}"] = np.array([r[j][2] for r in res], dtype=np.int32)
        out[f"head_{v}"] = np.stack([r[j][3] for r in res])

    path = os.path.join(a.out_dir, f"cells_{a.tag}_skip{a.skip_prefix}.npz")
    np.savez_compressed(path, **out)
    print(f"저장: {path}")
    for v in VIEWS:
        ok = out[f"valid_{v}"]
        print(f"  {v:8s} 유효 {ok.sum()}/{len(ok)}  (빈 파일 또는 너무 짧아서 제외: {(~ok).sum()})")


if __name__ == "__main__":
    main()
