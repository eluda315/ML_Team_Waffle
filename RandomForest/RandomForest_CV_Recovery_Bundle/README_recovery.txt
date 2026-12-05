# Random Forest CV 복구 자료

이 폴더는 업로드된 `RandomForest_CV_Final(3).ipynb`의 저장된 CV 출력과 사용자가 제공한 Fold 로그를 바탕으로 복구했습니다.

## 포함 파일
- `rf_group_cv_fold_results.csv`: 90개 Fold의 주 평가 지표 및 학습 시간
- `rf_group_cv_summary.csv`: 후보별 CV 평균/표준편차
- `rf_group_cv_selected_models.csv`: 6개 Split × Task 최종 선택 결과
- `rf_group_cv_best_params.json`: 최종 모델 파라미터
- `RandomForest_CV_Recovery.ipynb`: CV를 재실행하지 않고 선택 결과를 복구한 뒤 최종 모델을 학습하는 노트북

## 최종 NPZ 생성 방법
1. Google Colab에서 `RandomForest_CV_Recovery.ipynb`를 엽니다.
2. 3번 셀의 `COLAB_DATA_DIR`을 원본 PKL 파일이 있는 Google Drive 폴더로 확인합니다.
3. 데이터 준비 셀 3, 5, 6, 분할 셀 12를 실행합니다.
4. 복구 CV 셀 16을 실행합니다. 이 셀은 90회 CV 학습을 다시 하지 않고 기록된 결과를 복원합니다.
5. 마지막 최종 학습 셀 33을 실행합니다.

최종 NPZ는 아래 경로에 저장됩니다.
`MyDrive/RandomForest_CV_Recovery/results/cv_final/`

## 중요한 한계
이 복구 자료에는 CV 지표와 선택된 하이퍼파라미터가 들어 있습니다. 반면 최종 NPZ의 `te`, `y_te`, `pred_te`, `score_te`, `P_te`는 실제 데이터에 대한 예측 배열입니다. 이 배열들은 Fold별 점수 로그나 노트북 출력만으로 재구성할 수 없으므로, 마지막 최종 학습 셀에서 원본 데이터로 모델을 다시 학습하고 생성해야 합니다. 이 과정은 90회 CV를 반복하지 않습니다.

로그에 기록되지 않은 보조 지표(예: CV fold별 TPR/FPR/precision)는 CSV에서 비어 있습니다. 기록된 주 평가 지표와 학습 시간은 모두 포함했습니다.
