# k-NN (+ PCA 분석) — Website Fingerprinting

[← 프로젝트 메인 README](../README.md): 과제 정의, 데이터, 환경, 공통 전처리, 모델 비교

Website Fingerprinting 데이터(`mon_standard.pkl`, `unmon_standard10.pkl`)에서 **k-NN**으로 세 가지 과제를 풀고, **PCA**로 특징 구조와 차원 축소 효과를 분석한 모델 페이지입니다. 팀 공통 규칙(앞 41개 패킷 제거, baseline과 같은 분할)을 따릅니다.

| 과제 | 라벨 | 설명 |
| :--- | :--- | :--- |
| **Closed-world** | 사이트 `0~94` | Monitored 샘플만 사용하는 95-class 분류 |
| **Open-world binary** | Monitored = `1`, Unmonitored = `-1` | Monitored 여부 판정, 점수 = `P(Monitored)` |
| **Open-world multi** | `0~94` = Monitored 사이트, `-1` = Unmonitored | 96-class 분류 |

---

## 1. 최종 모델 설정 (재현용)

### 1.1 모델
세 과제 모두 `sklearn.neighbors.KNeighborsClassifier`이며, 아래에 적지 않은 인자는 모두 `scikit-learn` 기본값입니다. (`algorithm='auto'`, `leaf_size=30`, `p=2`, `n_jobs=None`; `metric='manhattan'`일 때 `p`는 쓰이지 않습니다.)

| 과제 | `n_neighbors` | `metric` | `weights` | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| **Closed-world** | `5` | `'manhattan'` | `'distance'` | - |
| **Open-world binary** | `11` | `'manhattan'` | `'distance'` | 점수 = `predict_proba`의 Monitored(`1`) 열 |
| **Open-world multi** | `5` | `'manhattan'` | `'distance'` | 별도 튜닝 없이 Closed 설정을 그대로 사용 (3절 참고) |

```python
KNeighborsClassifier(n_neighbors=5,  metric='manhattan', weights='distance')   # closed, multi
KNeighborsClassifier(n_neighbors=11, metric='manhattan', weights='distance')   # binary
```

### 1.2 전처리

| 단계 | 내용 |
| --- | --- |
| **앞부분 제거** | 모든 trace의 앞 41개 패킷 제거, 42번째 패킷의 시각을 `0`으로 재설정 (팀 공통 규칙). 방향 부호는 그대로 보존 |
| **방향** | 타임스탬프 부호가 양수 = outgoing, 음수(또는 `0`) = incoming |
| **스케일러** | `StandardScaler()` (기본값) — Train에만 `fit`, Test에는 `transform`만 |
| **스케일러 fit 대상** | Closed: Monitored Train / Open(binary, multi): Monitored + Unmonitored Train 전체 |
| **기타** | log 변환, PCA, 특징 가중치 없음 (PCA는 분석에만 사용, 최종 모델에는 미사용: 5절) |

### 1.3 특징 (24개)

특징 선택 실험(`knn-model.ipynb` Chapter 9)에서 고른 24개입니다.

| 그룹 | 개수 | 특징 |
| --- | --- | --- |
| **기본** | 5 | `length`, `duration`, `incoming_frac`, `n_in`, `n_out` |
| **T 시간 분포** | 6 | `t_p25`, `t_p50`, `t_p75`, `gap_mean`, `gap_std`, `gap_max` |
| **B 버스트** | 7 | `n_bursts`, `burst_mean`, `burst_max`, `burst_mean_in`, `burst_max_in`, `burst_mean_out`, `burst_max_out` |
| **F 처음·끝 30개** | 2 | `n_in_first30`, `n_in_last30` (앞 41개 제거 후 기준, 즉 원본 42~71번째 패킷 등) |
| **O 위치 통계** | 4 | `pos_mean_in`, `pos_std_in`, `pos_mean_out`, `pos_std_out` |

* 위 표는 `knn-model.ipynb` Chapter 9의 특징(자체 추출 코드) 목록입니다.
* **팀 취합용 최종 점수**(`kNN_final_export_npz.ipynb`)는 baseline의 104개 특징에서 24개 열을 이름으로 골라 씁니다. 이때 `B` 그룹의 `burst_max_in`, `burst_max_out` 대신 `n_bursts_in`, `n_bursts_out`이 들어가므로 24개 중 2개가 위 표와 다릅니다.
* 초당 패킷 수 그룹(`P`)도 후보였지만 선택에서 제외되었습니다(4절).

### 1.4 분할 (팀 baseline과 동일)

| 분할 | 방법 |
| --- | --- |
| **random (기본)** | mon+unmon 전체를 `y_multi`로 stratify, 8:2, `random_state=42` → 사이트당 160/40개, unmon 8,000/2,000개 |
| **url (엄격)** | 사이트당 서브페이지 2개를 테스트 전용으로 분리 (`np.random.RandomState(42)`로 선택). mon 학습 15,200 / 테스트 3,800, unmon은 random과 같음 |

> **주의:** URL 분할의 난수는 `np.random.RandomState(42)`입니다. `np.random.default_rng(42)`는 다른 URL을 뽑으므로 baseline과 같은 테스트셋이 되지 않습니다.

---

## 2. 결과 (Test, 한 번만 평가)

### 2.1 최종 모델 (24개 특징)

팀 합본 노트북 [`final_comparison.ipynb`](../final_comparison.ipynb)과 같은 값입니다. 점수 파일은 `kNN_final_export_npz.ipynb`로 만든 `results_npz/kNN_*.npz`입니다.

**Closed-world**

| 분할 | Accuracy (95% CI) | Macro F1 |
| --- | --- | --- |
| `random` | `0.773` `[0.759, 0.786]` | `0.772` |
| `url` | `0.495` `[0.479, 0.511]` | `0.473` |

**Open-world binary (임계값 0.5)**

| 분할 | TPR | FPR | Precision | ROC-AUC (95% CI) | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| `random` | `0.953` | `0.518` | `0.778` | `0.886` `[0.878, 0.895]` | `0.929` |
| `url` | `0.881` | `0.505` | `0.768` | `0.813` `[0.802, 0.824]` | `0.887` |

**Open-world multi (`n_neighbors=5`)**

| 분할 | TPR | FPR | Precision | Accuracy |
| --- | --- | --- | --- | --- |
| `random` | `0.738` | `0.358` | `0.680` | `0.705` |
| `url` | `0.450` | `0.357` | `0.469` | `0.517` |

> *(참고, `knn-model.ipynb`의 자체 특징 추출 기준: `n_neighbors=11`로 하면 `random`은 TPR `0.704` / FPR `0.300` / Precision `0.690` / Accuracy `0.702`, `url`은 TPR `0.447` / FPR `0.310` / Precision `0.494` / Accuracy `0.531`입니다. 오탐을 줄이고 정확도는 비슷한 대신 TPR이 낮아집니다.)*

> **아래 2.2~5절의 수치**는 `knn-model.ipynb`의 자체 특징 추출로 낸 실험 기록입니다. 최종 점수(2.1)와 특징이 조금 달라 값이 약간 다릅니다.

### 2.2 Open-world binary 임계값 동작점

임계값은 Train의 교차 검증 예측 점수(out-of-fold)로 정하고 Test에는 적용만 했습니다. (`url` 분할은 URL 단위로 fold를 나눔)

| 분할 | 동작점 | 임계값 | TPR | `1 − FPR` | Precision | Balanced Acc |
| --- | --- | --- | --- | --- | --- | --- |
| `random` | default | `0.500` | `0.953` | `0.477` | `0.776` | `0.715` |
| `random` | balanced (`TPR−FPR` 최대) | `0.742` | `0.801` | `0.806` | `0.887` | `0.803` |
| `random` | `FPR ≤ 20%` | `0.739` | `0.807` | `0.799` | `0.884` | `0.803` |
| `random` | `FPR ≤ 40%` | `0.597` | `0.913` | `0.597` | `0.812` | `0.755` |
| `random` | `Recall ≥ 90%` | `0.624` | `0.903` | `0.629` | `0.822` | `0.766` |
| `url` | default | `0.500` | `0.889` | `0.481` | `0.765` | `0.685` |
| `url` | balanced | `0.731` | `0.694` | `0.784` | `0.859` | `0.739` |
| `url` | `FPR ≤ 20%` | `0.741` | `0.672` | `0.808` | `0.869` | `0.740` |
| `url` | `FPR ≤ 40%` | `0.587` | `0.830` | `0.600` | `0.798` | `0.715` |
| `url` | `Recall ≥ 90%` | `0.448` | `0.915` | `0.424` | `0.751` | `0.669` |

Monitored가 `65.5%`인 데이터라 기본 임계값 `0.5`는 Monitored 쪽으로 치우칩니다. Precision도 이 클래스 비율에서의 값입니다.

### 2.3 같은 분할에서의 비교 (Closed Accuracy / Open ROC-AUC)

| 모델 (특징 수) | Closed (`random`) | Closed (`url`) | Open AUC (`random`) | Open AUC (`url`) |
| --- | --- | --- | --- | --- |
| k-NN, 기본 5개 | `0.540` | `0.318` | `0.760` | `0.699` |
| **k-NN, 24개 (최종)** | **`0.772`** | **`0.499`** | **`0.884`** | **`0.817`** |
| k-NN, 104개 전체 (PCA 없음) | `0.832` | `0.478` | `0.899` | `0.809` |
| RandomForest 기본값, 28개 | `0.839` | `0.511` | `0.923` | `0.864` |
| RandomForest 기본값, 104개 | `0.875` | `0.508` | `0.949` | `0.877` |

* 기본 분할에서는 특징이 많을수록 좋지만, 처음 보는 URL에서는 24개와 104개 k-NN이 구분되지 않습니다 (Closed `0.499` 대 `0.478`, 95% 구간이 일부 겹침).
* Open-world에서 k-NN의 오탐률(FPR)은 특징 수와 상관없이 `0.30` 안팎인 반면, RandomForest(28개 이상)는 `0.02~0.04`로 훨씬 낮습니다.

---

## 3. 설정을 고른 이유

> **원칙:** 선택은 모두 Train 교차 검증으로 했고, Test는 최종 평가에서만 한 번 사용했습니다. 이 문서의 Test 비교(24개 대 28개 등)는 선택에 쓰지 않았습니다.

| 항목 | 선택 방법 | 근거 |
| --- | --- | --- |
| **선택 기준** | Closed = Macro F1, Open = ROC-AUC | Open-world에서 Monitored F1은 전부 Monitored로 찍어도 `0.792`(모델 `0.784`보다 높음)라 착시를 만들고, Balanced Accuracy는 한 임계값의 점수만 봐서 순위 품질(AUC)을 놓침. 모델은 AUC로 고르고 임계값은 따로 정함 |
| **특징 24개** | 5개 총량 특징에 그룹 5개를 더해 그룹 단위 전진 선택 (Train 5-fold CV, 이득 `≤ 0.002`이면 중단) | Closed는 `O → F → B → T`, Open은 `B → F → O → T` 순으로 선택. 두 월드가 같은 집합(24개)에 도달. 초당 패킷 그룹(`P`)은 하나 빼기 실험에서 오히려 성능을 떨어뜨림(Closed `−0.016`, Open `−0.008`) |
| **K, 거리, 가중치** | Train 5-fold × 3회 반복 CV, K → 거리 → 가중치 순서로 하나씩 | Closed: `K=1~31` 중 `5`, Open-binary: `K=3~71` 중 `11`. `Manhattan`과 `Distance` 가중치가 두 월드 모두 가장 높았음 |
| **하이퍼파라미터 출처** | 기본 5개 특징에서 정한 값을 24개에도 그대로 사용 | 24개에서 다시 조정하지 않음 (재조정은 향후 과제) |
| **Open-multi** | Closed와 같은 설정(`K=5`) | 별도 CV 없이 복사. 오탐률 기준으로는 `K=11`이 더 낫다는 참고 결과가 있음(2.1절) |
| **PCA** | 최종 모델에는 미사용 | 5개(`0.474 → 2성분 0.259`), 24개(`0.738 → 8성분 0.638`), 104개(`0.808 → 15성분 0.721`) 모두 PCA로 줄이면 CV 성능이 떨어짐. 분산이 작은 방향에 분류 정보가 남아 있음 |

---

## 4. 특징 그룹별 효과 (Train 5-fold CV, 기본 5개 대비)

| 구성 | 특징 수 | Closed Macro F1 | Open ROC-AUC |
| --- | --- | --- | --- |
| 기본 | 5 | `0.534` | `0.762` |
| + `T` 시간 분포 | 11 | `0.604` | `0.805` |
| + `P` 초당 패킷 | 9 | `0.513` | `0.768` |
| + `B` 버스트 | 12 | `0.568` | `0.824` |
| + `F` 처음·끝 30개 | 7 | `0.652` | `0.818` |
| + `O` 위치 통계 | 9 | `0.680` | `0.820` |
| 전체 | 28 | `0.723` | `0.870` |
| **선택 (`P` 제외)** | **24** | **`0.738`** | **`0.878`** |

---

## 5. PCA 분석 요약

* **기본 5개 특징:** 설명 분산 PC1 `45.7%`, PC2 `34.8%`, PC3 `19.6%`. PC1은 Length와 Incoming Fraction, PC2는 Duration, PC3은 Length와 Incoming Fraction의 차이 방향.
* **104개 특징:** 누적 설명 분산 70%에 4개, 80%에 7개, 90%에 15개, 95%에 23개, 99%에 37개 성분. PC1은 크기(패킷 총수, 수신 패킷 수, 누적 패킷 수 등), PC2는 시간(duration, 시간 최댓값·분위수).
* 직접 구현한 PCA는 `scikit-learn`과 주성분·설명 분산이 일치합니다.
* **결론:** PCA는 중복 정보를 확인하고 시각화하는 데는 유용했지만 분류용 차원 축소로는 성능을 떨어뜨렸습니다.

---

## 6. 재현 방법

### 6.1 환경

Python 3, `numpy`, `pandas`, `scikit-learn`(1.x), `matplotlib`, `scipy`. (Colab 기본 환경에서 실행했습니다.)

### 6.2 데이터 위치

`mon_standard.pkl`, `unmon_standard10.pkl`이 들어 있는 `DataSet/` 폴더가 필요합니다.

### 6.3 두 가지 실행 방법

1. **테스트 점수 파일만 만들기**
`kNN_final_export_npz.ipynb`를 위에서부터 실행합니다. 설정 셀의 `COLAB_DATA_DIR`만 본인 경로로 고치면 됩니다. `final_npz/`에 파일 6개와 `kNN_npz.zip`이 생깁니다.
2. **전체 실험 재현**
`knn-model.ipynb`를 위에서부터 실행합니다. 설정 셀의 `COLAB_DATA_DIR`(또는 환경변수 `WF_DATA_DIR`)만 본인 경로로 고치면 됩니다. 교차 검증이 오래 걸리면 `N_REPEATS`를 `1`로 줄입니다.

### 6.4 출력 파일 (레포의 [`results_npz/`](../results_npz/))

| 파일 | 키 | 내용 |
| --- | --- | --- |
| `kNN_{random,url}_closed.npz` | `te`, `pred_te` | Closed 테스트 샘플의 전체 인덱스(`X_all` 기준)와 예측 사이트 |
| `kNN_{random,url}_binary.npz` | `te`, `score_te` | Open 테스트 샘플 인덱스와 `P(Monitored)` 점수 |
| `kNN_{random,url}_multi.npz` | `te`, `P_te`, `classes`, `pred_te` | Open 테스트 샘플 인덱스, 96-class 확률 행렬, 열 순서(`classes`: `-1, 0, 1, ..., 94`), 예측 |

* `te`는 전체 29,000개 기준 인덱스입니다(`0~18,999` = Monitored, `19,000~28,999` = Unmonitored).
* `te`가 baseline의 테스트셋과 같은지는 `final_comparison.ipynb`가 검사합니다.

---

## 7. 노트북 구성 (`knn-model.ipynb`)

| 부분 | 내용 |
| --- | --- |
| **Chapter 0~1** | 설정, 로더, 특징 추출, 분할(`get_task`) |
| **Chapter 2** | PCA 직접 구현과 `scikit-learn` 비교 |
| **Chapter 3** | k-NN 직접 구현(부분 집합에서 `scikit-learn`과 예측 일치율 `1.0` 확인) |
| **Chapter 4** | 특징 조합 A~L 비교(5-fold × 3회 반복 CV) |
| **Chapter 5** | K, 거리, 가중치 비교 |
| **Chapter 6~7** | 최종 평가(random + url), 임계값 동작점, 통합 평가표, baseline 비교 |
| **Chapter 8** | 104개 특징으로 PCA + k-NN |
| **Chapter 9** | 특징 그룹 추가 실험(그룹 전진 선택, PCA, 시작 부분 점검) |

---

## 8. 한계와 주의

* **Open-world 결과는 사이트 구분 능력으로 단정할 수 없습니다.** 팀 baseline에서 앞 41개를 제거한 뒤에도 mon/unmon 차이가 남아 있고 원인은 미확인입니다. 구조를 보는 특징(`F`, `B`, `O`)은 이 차이도 잡을 수 있습니다. trace 앞쪽 절반을 더 버리고 같은 실험을 해도 이득의 일부(Open AUC `+0.116 → +0.055`)가 남지만, Closed도 비슷한 비율(약 51%)로 줄어 원인을 가려내지는 못했습니다.
* **처음 보는 URL에서는 성능이 크게 떨어집니다.** Closed Accuracy `0.773 → 0.495`. 기본 분할은 같은 URL의 방문이 학습에 섞여 낙관적입니다.
* 최종 Test는 한 번의 고정 분할이고, 95% 구간은 Test 표본의 불확실성만 반영합니다. `1%p` 이내의 차이는 해석하지 않았습니다.
* K, 거리, 가중치는 24개 특징에서 다시 조정하지 않았고, Open-multi는 별도로 튜닝하지 않았습니다.
* k-NN은 모든 특징에 같은 비중으로 거리를 계산해 관련 없는 특징이 노이즈가 됩니다(예: 초당 패킷 그룹).
* Open-world의 Precision은 Monitored 비율이 `65.5%`인 이 데이터에서의 값입니다. Monitored 비율이 낮은 환경에서는 같은 모델도 Precision이 크게 낮아집니다.

---

## 9. 파일

| 파일 | 설명 |
| --- | --- |
| `knn-model.ipynb` | 전체 실험 노트북 |
| `kNN_final_export_npz.ipynb` | 최종 설정의 테스트 점수 `.npz` 6개 생성 노트북 |
| `../results_npz/kNN_*.npz` | 팀 합본에서 읽는 테스트 점수 파일 6개 |
