# 일봉 변동성 확대 실험 — v0.1

## 목적과 현재 상태

기존 수익률 예측 파이프라인의 가격·재무 팩터 생성 함수를 재사용해,
장 마감 시점의 정보로 미래 5일/20일 변동성 확대를 예측한다.
상위 종목에 과거 유사 상태를 붙여 설명한다. 인과관계 식별이나 옵션 수익 검증은 아니다.

현재 구현: 일봉 목표값, 학습 구간 전처리, Ridge, 순차 검증, 일별 순위,
전체 결과 유형을 포함하는 과거 유사 사례, 결측 감사, 합성 데이터 테스트.
실제 WRDS 데이터는 이 checkout에 없으므로 실증 성능·현재 종목 추천은 아직 산출하지 않았다.
원격 main/주문 코드 변경 없이 별도 연구 모듈과 실행 스크립트로 구현했다.

## 확인한 기존 구조

- 기존 파이프라인 역시 일봉 기반. `close[t] -> 장 마감 후 신호 -> 다음 거래일 시가`.
- 현재 저장소는 Compustat/WRDS 전용. 오래된 Massive 자료/보고서 캐시와 혼용하지 않는다.
- `volatility_10/20/63/126`은 일간 로그수익률의 과거 rolling 표준편차이며 연율화 전 값이다.
- `parkinson_vol_20`은 현재 코드에서 제곱근 전 분산형 값이다. 이름만 보고 표준편차로 비교하면 안 된다.
- 기존 `X.npy`는 전체 저장 기간의 coverage/correlation으로 컬럼을 선택할 수 있다.
  새 실험은 이를 그대로 받지 않고, 저장된 일봉/재무에서 기존 함수를 호출해 원시 팩터를 재생성한다.
- 원래 계수는 수익률 팩터 보상이다. 새 계수는 미래 변동성 확대와의 예측 관계이므로 재학습한다.

## 목표값과 시점

일봉 종가 C[t], 로그수익률 r[t] = log(C[t]/C[t-1]).

    past_RV[t]   = sqrt(252/L * sum(r[t-L+1:t]^2))
    future_RV[t] = sqrt(252/H * sum(r[t+1:t+H]^2))
    y[t] = log(max(future_RV[t],0.01) / max(past_RV[t],0.01))

위 합계 구간의 양 끝은 포함한다. L=20, H=5 또는 20.
RMS 정의를 쓰므로 짧은 기간의 일방향 큰 움직임도 포착한다. 평균을 빼는 표본표준편차와 다르다.
연율화 0.30은 30%이며, 기존 `volatility_*` 입력값과 단위를 혼동하지 않는다.
0.01은 거의 정지한 가격에서 비율이 폭발하지 않게 하는 사전 고정 floor다.

예: 과거 RV=20%, 미래 RV=30%이면 확대배수=1.5, y=log(1.5).
현재 과거변동성 입력을 유지하는 것은 누수가 아니다. 미래 RV/비율/label_end는 입력하지 않는다.
미래 H일이 없거나 중간 가격이 결측이면 라벨은 NaN. 가격을 forward-fill하거나 0수익률로 채우지 않는다.

장 마감 t의 예측은 연구 타임스탬프다. t 종가를 보고 동일 종가에 매수했다고 가정할 수 없다.
향후 옵션 체결 검증은 다음 거래 가능 호가에 맞춰 수익 구간과 라벨을 다시 정렬한다.
특히 당일 장 마감 직후 실적은 t 종가 신호로 체결할 수 있다고 가정하지 않는다.

## 기본 세팅

| 항목 | 기본값 | 의미/이유 |
|---|---|---|
| 데이터·예측 빈도 | 일봉·매 거래일 장 마감 | 틱·분봉 스트리밍 없음 |
| 미래 기간 | `--horizon 5` | 20일 실험은 별도 실행 |
| 과거 비교 기간 | `--lookback 20` | 최근 한 달의 기준 움직임 |
| 최초 학습 대기 | `--min-train-sessions 252` | 최소 약 1년 경과 후 평가 시작; 실제 유효 행수는 별도 |
| 재학습 간격 | `--test-sessions 21` | 약 월 1회 재학습, 그 사이 매일 새 입력으로 예측 |
| 학습 기간 | expanding | 당시까지 결과가 확정된 과거 전부 |
| 학습/유사 사례 표본 | 고정 그리드 H일 간격 | 동일 종목의 결과 구간 중복을 감소시킴; 평가 예측은 매일 |
| 성숙 조건 | label_end < fit_cutoff | 경계일 결과까지 보수적으로 제외 |
| 컬럼 관측률 | `--min-coverage 0.5` | 학습 행의 50% 미만 관측 컬럼 제외 |
| 이상치 | 학습값 1%/99% clipping | 검증값에도 학습 경계만 적용; 목표값은 자르지 않음 |
| 결측 입력 | 학습 중앙값 + 결측 지시변수 | 최신 데이터로 중앙값을 재계산하지 않음 |
| 스케일 | 학습 평균/표준편차 | 단위 차이를 줄이고 절대 시장상태도 보존 |
| Ridge | `--alpha 0.01` | 평균 제곱오차 + alpha × 계수 제곱합; 절편 비정규화 |
| 확대 사건 | `--expansion-threshold 1.5` | 사전 고정한 50% 이상 확대; 최적값이라는 뜻 아님 |
| 유사 사례 | `--neighbors 30` | 가능한 범위에서 서로 다른 최대 30종목 |
| 유사 사례 설명 대상 | `--top-n 10` | 예측 순위 상위 10종목만 상세 검색 |
| 재무정보 시점 | available_date + 1일 후 첫 거래일 | 발표 시각이 없어 발표 당일 사용을 보수적으로 배제 |

Ridge는 명시적 역행렬 대신 증강 최소제곱을 `numpy.linalg.lstsq`로 푼다.
출력 `exp(predicted log expansion)`은 로그회귀의 기하적 수준 예측이다.
이를 산술평균 기대변동성 또는 옵션의 공정가격이라고 부르지 않는다.

## 유니버스와 데이터 정책

기존 정책 유지: 역사적 NASDAQ 구성(Compustat EXCHG=14), 당일 시총 하위 ceil(20%) 제외,
양수 가격·거래량, 안정적인 gvkey_iid ID, 확인된 종목 종료 이후 제외.
미래 생존 여부로 현재 적격 종목을 삭제하지 않는다.

원래 주식 백테스트의 50% 종료 회수율은 변동성 라벨에 넣지 않는다.
종료/누락 때문에 완전한 가격 창이 없는 사례는 미관측으로 기록한다.
이는 결측 편향을 해결했다는 뜻이 아니다. `label_coverage.csv`와
manifest의 mature_missing_future를 확인하고, 제출 전 종료종목/연도별 누락률을 추가 감사해야 한다.
모든 종목이 누락된 거래일은 현재 bars 기반 날짜축만으로 검출할 수 없으므로 원천 거래일 완전성도 확인해야 한다.

Compustat 표준 fundq의 사후 재작성 이력은 해결되지 않는다. 엄격한 vintage PIT라고 주장하지 않는다.
기존 성장률 함수는 공개된 일별 재무값의 252거래일 lag를 비교한다. 정확한 회계분기 YoY는 향후 별도 개선 항목이다.

## 비교 실험과 유사 사례

1. persistence: 미래 RV = 최근 RV, log-expansion=0.
2. price: 기존 가격·거래량 팩터 + log past RV + 당일 적격 종목 RV 중앙값.
3. full: price + 기존 재무 팩터.

세 모델은 같은 일자·같은 평가 행을 사용한다. Ridge는 고정 alpha이며 튜닝 완료 모델이 아니다.
alpha/기간/threshold를 바꾸는 최적화는 과거 내부 validation에서만 하고 최종 구간은 미사용으로 남겨야 한다.
일별 출력이 있으므로 마지막 6~12개월을 따로 보관해 최종 평가할 수 있다.

유사 사례는 full 모델이 학습 구간에서 선택·표준화한 피처 공간의 RMS 거리로 검색한다.
확대된 사례만 검색하지 않는다. 현재 종목 자신의 과거는 제외하고 종목당 가장 가까운 1건만 남긴다.
모든 사례는 질의 시점 전에 결과가 확정되어야 한다.
사례별 거리·날짜·실제 확대배수를 저장하며, 확대 비율과 중앙값을 요약한다.
업종/같은 날짜 집중은 현재 자동 제거하지 않는다. 독립 표본 또는 보정된 확률로 해석하지 않는다.
유사도가 예측 순위를 개선하는지는 아직 검증하지 않았으므로 임의 가중합 점수를 만들지 않는다.

평가: 일별 log MAE, 확대배수 rank IC, 상위 10%의 실제 1.5배 확대 비율, 당일 전체 비율.
동일 점수인 persistence의 순위·상위선별 지표는 NaN으로 두며 임의 타이브레이크 성과를 만들지 않는다.
일별 미래 라벨은 겹친다. 현재 요약은 기술통계이며 IID t-test/p-value를 제공하지 않는다.
유의성은 최소 H 이상의 날짜 블록 bootstrap과 업종·시장국면별 안정성 분석으로 후속 검증한다.

## 파일 구조

- `factor_pipeline/price_volume_factors.py`, `fundamental_factors.py`: 기존 입력 생성 함수 재사용.
- `factor_pipeline/volatility_research.py`: 목표값, 표본, 학습 전처리/Ridge, 시간 순 검증, 유사 사례.
- `scripts/run_volatility_research.py`: 저장된 WRDS 자료 읽기, 실험 실행, CSV와 manifest 출력.
- `tests/test_volatility_research.py`: 목표 구간, 미래 입력 불변성, purge, 미래 컬럼 거부, 유사 사례, 전체 실행 검사.

## 실행

Python 환경에 저장소 requirements를 설치한다. 기존 데이터 생성은 기존 스크립트를 사용한다.
연구 실행은 아래 입력을 로컬에서 읽으며 네트워크나 브로커 연결을 하지 않는다.

    python scripts/run_volatility_research.py \
      --input-dir data/processed_wrds \
      --output-dir reports/volatility/h5 \
      --horizon 5 --lookback 20 --min-train-sessions 252 \
      --test-sessions 21 --alpha 0.01 --min-coverage 0.5 \
      --expansion-threshold 1.5 --neighbors 30 --top-n 10

20일은 `--horizon 20 --output-dir reports/volatility/h20`으로 별도 실행한다.
같은 output-dir 재실행은 해당 연구 출력 파일을 덮어쓴다. 비교 실험은 다른 폴더를 쓴다.

필수 입력: pipeline_summary.json, tickers.csv, dates.csv, daily_bars.parquet,
nasdaq_membership.parquet, financials_ttm.parquet.
X.npy/r.npy/factor_returns.npy나 옵션 데이터는 이 단계에서 읽지 않는다.

| 출력 | 용도 |
|---|---|
| walk_forward_predictions.csv | 모든 평가일의 종목별 예측/실제값과 학습 cutoff |
| metrics_by_date.csv / metrics_summary.csv | 모델 간 비교; 일별 지표를 동일 가중 평균 |
| latest_research_ranking.csv | 마지막 일자의 확대 순위, 절대 RV, 관측률, 유사 사례 요약 |
| historical_neighbors.csv | 상위 후보의 실제 과거 사례 원문 행 |
| latest_coefficients.csv | 마지막 full 모델의 계수; 인과적 원인으로 해석 금지 |
| label_coverage.csv | 미래창 미성숙/가격 결측/과거창 부족을 구분할 기초 감사 |
| experiment_manifest.json | 실행 세팅, 데이터 시점, 선택 컬럼, 한계 |

## 다음 단계

실데이터 경로 연결 → 기간/식별자/결측 감사 → 5일/20일 비교 → 시장·업종별 안정성 및
내부 validation → 실적 일정 피처 → 옵션 호가/만기 정렬/비용 포함 백테스트.
이 단계의 순위는 관찰 후보이며 스트래들 매수 목록이 아니다.
방향성 큰 움직임과 왕복 변동성은 무헤지 스트래들에서 다른 결과를 낼 수 있으므로
옵션 단계에는 절대 누적수익률과 실제 옵션 청산가격도 필요하다.
