# R2R steady-state identification for changing condition

Roll-to-Roll 웹 공정에서 **운전 조건이 바뀔 때** 필름 장력의 정상상태(steady state)를 식별하는
연구 저장소. 최종 목표는 **저속 데이터만 학습하고 미학습 고속 신호에 적용**하는 것이다.

- **원시 데이터는 추적하지 않는다** (`data/rawdata/`, `.gitignore`). 병합 결과만 `outputs/` 에 둔다.
- **외부 비교군 저장소는 clone 만 하고 추적하지 않는다.** 커밋 hash 는
  `code/03_baselines/external_versions.csv` 에 기록한다. **원본은 한 줄도 수정하지 않고** 필요한
  변경은 런타임 shim 으로 처리한다.
- 모든 설정값은 출처(`[원논문]`/`[저장소]`/`[데이터]`/`[구조]`/`[임의]`)와 함께
  `docs/hyperparameters.md` 에 기록한다.

## 문서 — 여기서 시작

| 문서 | 내용 |
|---|---|
| **`docs/research_plan.md`** | 연구 전제·가정·한계, 진행 현황(9절), 결정이 필요한 사항 |
| **`docs/hyperparameters.md`** | **설정값 전체 + 열려 있는 문제(§11) + 앞으로 할 일(§13)**. §13.0 이 최종 목표 |
| **`docs/split_description.md`** | **fold 가 어떤 설정값 조건으로 나뉘는가** — A·C 전 fold 의 학습/검증 조건 + 라벨 개수 |
| **`docs/idea/proposed_ideas_already_implemented.md`** | **제안 방법 아이디어 전체 개요** — 맨 앞에 전체 결과 요약(19개 변형), 검토·기각·구현 내역과 측정 근거. 개별 설계는 `docs/idea/0*.md` |
| **`docs/proposed_final_v1_experimental_settings.md`** | **★ 제안방법 실험 설정** — 하이퍼파라미터, 분할 샘플 수·비율, 지표 정의·수식, 그림 축·라벨·컬러바 |
| **`docs/proposed_final_v1_module_desciption.md`** | **★ 제안방법 모듈 설명** — 4개 모듈의 정의·수식·코드와 **R2R 적용 의미** |
| **`docs/proposed_final_v1_ablation_effect.md`** | **★ ablation 효과** — 구성 요소별 차이와 실험적 검증 결과 |
| **`outputs/07_proposed_final_v1/README.md`** | **★ Proposed (final v1)** — 확정판의 정의·실행 명령·논문 표 2종·재실험 명령 |
| `docs/research_experiments_plan.md` | 비교군 실험 설계, ablation 설계 |
| **`docs/baseline_cases.md`** | **비교군 24종이 각각 무엇인가** — 무엇/왜/설정 출처/주의사항 |
| `docs/outputs_guide.md` | 지표 정의, CSV 컬럼, 그림 읽는 법, 방법별 로직 |
| `docs/periodic_disturbance.md` | 주기 외란의 출처와 창 길이 유도(규칙 1b) |
| `docs/tstcc_config_choice.md` | TS-TCC config 를 Epilepsy 로 택한 근거 |
| `docs/data_dictionary.md` | 컬럼 설명 |
| `docs/coding_guidelines.md` | 코드 작성 규칙 (재현성·공정성·플롯) |
| `docs/worklog.md` | 날짜별 작업·결정 이력 |

## 데이터

210 run = **Film Tension 5수준 x ReWinder Tension 6수준 x Web Speed 7수준**, 조건당 run 정확히 1개.
run 길이 1,275~1,300 샘플 (약 140 s, 9.174 Hz). 입력은 단일 채널
`e = Film Tension #1 - Film-Tension Setting Value`.

## 평가 — 트랙 A (라벨 없음)

```
표현  ->  2-군집 GMM (학습 fold)  ->  |e 평균| 작은 군집 = steady  ->  판정
                                                     채점: Trigger 4 (ambiguous 제외)
```

전 방법이 `code/03_baselines/evaluation.py` 하나를 공유한다. **`Trigger 4` 라벨을 읽는 코드는
그 파일의 `_labels()` 한 곳뿐**이고, 비교군 어댑터는 `usecols` 에서 라벨을 제외한다.

## 실험

| 실험 | 질문 | 분할 | 상태 |
|---|---|---|---|
| **A** | 새 **장력** 설정값에 일반화되는가 | 210 run, 장력 leave-one-level-out 5-fold x seed 5 | ✅ **완료** (비교군 9개 / 변형 **24종** — 2026-11-30 SimTS 추가) |
| **B** | 새 **속도** 설정값에 일반화되는가 | 210 run, 속도 leave-one-level-out **7-fold** x seed 5 | ✅ **완료** (2026-11-11) — 비교군 **24종** + 제안 방법 5종 (2026-12-01 SimTS 추가) |
| **C** | **저속만 학습**해도 **미학습 고속**에 되는가 | 저속 50~125 학습+CV(7 fold) / 고속 150~200 **final test** | ✅ **완료** (같은 **24종**, 8 fold x seed 5. 2026-12-01 SimTS 추가) |
| **E** | 외삽 **거리**가 멀어지면 성능이 어떻게 떨어지는가 | 속도 끝 블록 연속 학습 x 외삽 거리 x 양방향 — **12 fold = 42 케이스** x seed 5 | 🔄 **진행 중** (2026-12-09 착수). 범위 14종 중 **12종 완료**, **표 (2) 7행 완성** (2026-12-14) |

**B 실험** (2026-11-09 시작) — 모델 자체 검증을 위한 **속도 축 leave-one-level-out**이다. A 와 같은
내삽 CV 이고 unseen 축만 장력 -> 속도로 바꾼 것이라, `splits.py` 에 `'b'` 분할을 더한 것 외에
어댑터는 고치지 않았다 (`folds.csv` 의 `fold_speed` 컬럼을 읽는다. 학습 180 / 검증 30 / 미사용 0).
범위는 **비교군 24종 + 제안 방법·ablation 5종 = 29종**, ambiguous **제외** 채점만 한다
(포함 재채점은 보류 — 체크포인트가 남아 있어 재학습 없이 가능하다).
**29종 전부 완료**(2026-11-11 에 28종, 2026-12-01 에 SimTS)이고 집계표는 30행이다 — 29종 +
`CoST-W144-noscaleshift` 재현 검증 사본 1 (`01_cost_order.py` 가 한 호출로 2종을 돌리기 때문.
두 어댑터 값 차이는 F1 0.0035 이내).
경과는 `docs/worklog.md` 2026-11-09·11-10·11-11·12-09 참조.

**E 실험 — 외삽 사다리** (2026-12-09 시작). B 가 **7 fold 중 5개가 내삽**이라는 지적에서 나왔다.
학습을 속도 축 **한쪽 끝에서 시작하는 연속 블록**(k=1~6수준)으로 두고 **블록 바깥 전 수준**을
검증한다. 방향 2개(up: 저속→고속 / dn: 고속→저속). 학습이 (방향, k) 로만 정해지고 외삽 거리와
무관하므로 **fold 12개로 케이스 42개**(up 21 + dn 21)를 덮는다. 채점 단위가 fold 가 아니라
**(fold, 테스트 속도) = 케이스**라 전용 집계(`14_summary_tables_ladder.py`)를 쓴다.
**같은 테스트 속도가 여러 (k, 거리) 조합에서 측정되므로 외삽 거리 효과와 테스트 속도 난이도를
떼어낼 수 있다.** B 와 달리 `splits.py` 에 `'e'` 를 더한 것 외에 어댑터는 고치지 않았다.

범위는 **논문 표 (1) 9행 ∪ 표 (2) 7행 = 14종**이고 방법당 60회(12 fold x seed 5)다. 현재
**12종 완료** — `MovStd-Slope-fixed`·`MOMENT`·`TS2Vec`(2026-12-09) + `CoST-W144`·
`CoST-W144-noscaleshift`·`CoST-dual-T144-S144-noord-frz`(2026-12-10) + `CoST-W144-order`·
`CoST-dual-T144-S144-noord`·`CoST-dual-T144-S144-frz`·`CoST-dual-T144-S144`·
`SoftCLT-ref`(2026-12-11) + `SimTS`(2026-12-14).
**표 (2) ablation 7행은 이것으로 완성**됐고, 표 (1) 은 9행 중 7행이다.
남은 것은 `TS-TCC`(2.81 h)·`SimMTM`(0.86 h) 2종이다.
설계·시간 산정은 `docs/hyperparameters.md` §13.11, 분석 요구사항은
§13.11a, 경과는 `docs/worklog.md` 2026-12-09 (2)·12-10·12-11·12-14.

**⚠ `01_cost_order.py`·`04_cost_dual_trunk.py` 는 `nrot=1` 을 붙여야 창 144 다** (기본값
`N_ROT = 2` → 창 288). 2026-12-10 에 이것을 빠뜨려 창 288 로 돈 산출물 3종이 남아 있고,
`14_summary_tables_ladder.py` 의 `EXCLUDE_METHODS` 로 집계에서 제외한다.

**보조 평가 — ambiguous 포함** (2026-10-28). 위 두 실험은 `Trigger 4 == 2` (ambiguous, 6.6%)를
채점에서 뺀다. 같은 체크포인트로 **채점만 다시 해서** ambiguous 를 포함한 2클래스 결과도 둔다 —
ambiguous 를 **시간상 가장 가까운 라벨로 흡수**한다(앞뒤가 transient·steady 면 정확히 1/2 분할).
**재학습하지 않는다.** 규칙·주의사항은 `docs/hyperparameters.md` §13.9.

## 코드

```
code/01_merge.py                  원시 zip -> 병합 CSV
code/02_eda/01_rotation_frequency.py   주기 외란 분석 -> 창 길이 규칙 1b
code/03_baselines/
  00_folds.py          fold 배정 (1회 생성 후 고정). 인자 `ladder` 를 주면 E 의 `folds_ladder.csv` 만 쓴다
  evaluation.py        공통 평가 — 트랙 A 후단·채점·그림. 라벨을 읽는 유일한 지점
  01_stat_ssd.py       R-test 4종 + 이동창 std/기울기 4종
  02_ts2vec.py  03_moment.py  04_cost.py  05_softclt.py  07_tstcc.py  08_simmtm.py
  06_cost_ablation.py  CoST 성분 분해 2종 + 증강 제거 1종
  13_simts.py          SimTS (CoST 직계 후속, ICASSP 2024) — 2026-11-30 추가. **A·B·C 전부 실행**
  09_summary_tables.py 집계 표 4개 생성 (A·B). `EXCLUDE_STAGES` 로 **A 는 비교군만** 집계한다
  12_summary_tables_c.py  C 전용 집계 — 묶음을 가로질러 평균하지 않는다.
                       `EXCLUDE_STAGES` 로 **C 도 비교군만** 집계한다 (2026-12-09 추가)
  14_summary_tables_ladder.py  E 전용 집계 — 채점 단위가 fold 가 아니라 **(fold, 테스트 속도)
                       = 42 케이스**다. `EXCLUDE_METHODS` 로 창 288 산출물 3종을 뺀다 (2026-12-10)
  10_embeddings.py / 11_embedding_plots.py   임베딩 좌표 -> 그림
```

**실험은 인자로 고른다** — `python code/03_baselines/04_cost.py` (A, 기본값) /
`... 04_cost.py b` (B) / `... 04_cost.py c` (C) / `... 04_cost.py e` (E).
분할 해석은 `splits.py` 한 곳에 모여 있다.

**한 호출이 여러 종을 만든다** — 실행 계획을 세울 때 주의한다. `01_stat_ssd.py` 8종,
`04_cost.py` 5종(창 144/160/256/306/512), `05_softclt.py` 3종, `06_cost_ablation.py` 3종,
`01_cost_order.py` 2종(`-order` + `-noscaleshift` 재현 사본). 각 스크립트는
`<방법>_fold_metrics.csv` 가 이미 있으면 그 종을 건너뛴다.

**`05_softclt.py` 는 `only=` 로 변형을 골라 돌릴 수 있다** (2026-12-11 추가) —
`... 05_softclt.py e only=SoftCLT-ref` (쉼표로 여러 개). **주지 않으면 3종 전부 돈다**
(기존 호출의 동작은 바뀌지 않는다). E 범위는 표 (1) 의 `SoftCLT-ref` 한 종인데 3종을 다
돌리면 덤 2종에 약 4시간이 더 들어서 더했다. 다른 어댑터에는 이 인자가 없다.

**분할 이름 뒤에 `amb` 를 붙이면** ambiguous 포함 재추론이다 — `... 04_cost.py c amb`.
학습을 생략하고 기존 체크포인트를 불러 쓰므로 **그 분할의 학습이 이미 끝나 있어야** 한다.
붙이지 않으면 기존 동작 그대로다 (기존 결과를 덮지 않는다).

```
# A 실험 전체 -> outputs/05_ambiguous_included_A/
for s in 01_stat_ssd 02_ts2vec 03_moment 04_cost 05_softclt 06_cost_ablation 07_tstcc 08_simmtm; do
  python code/03_baselines/$s.py tension amb
done
python code/03_baselines/09_summary_tables.py   amb      # 집계표 (방법이 전부 끝난 뒤)
python code/03_baselines/10_embeddings.py     tension amb
python code/03_baselines/11_embedding_plots.py tension amb

# C 실험 전체 -> outputs/06_ambiguous_included_C/   (12 는 A 집계표를 읽으므로 A 를 먼저 끝낼 것)
#   위와 같되 'tension' -> 'c', 09 대신 `python code/03_baselines/12_summary_tables_c.py amb`
```

## 결과

```
outputs/03_baselines/_paper_table.csv              논문 표에 바로 붙이는 형태 (평균±표준편차)
outputs/03_baselines/_all_methods_full_table.csv   전 지표 + 설정값
outputs/03_baselines/_all_methods_by_fold.csv      방법 x fold
outputs/03_baselines/_all_methods_by_fold_seed.csv 방법 x fold x seed
outputs/03_baselines/<단계>/<방법>_*.csv|png|pdf   방법별 run/fold/summary/config + heatmap + 손실곡선
  단계 폴더 이름에 역할 표시 (2026-10-29) — `04_cost (ablation)`, `06_cost_ablation (ablation)`,
  `09_…_seasonal (ablation)`, `12_…_dual_trunk (final v1)` / `12_…_dual_trunk (ablation)`.
  4개 출력 루트(03_/04_/05_/06_)를 모두 통일했고 코드 7곳도 함께 고쳤다.
  C·ambiguous 쪽 `(ablation)` 은 **이름 통일용**이고 실제로는 비교군이다 (hyperparameters.md §13.10)

outputs/04_speed_extrap/_paper_table_c.csv         C 논문 표 — 지표마다 cv_T / cv_S1 / cv_S2 / final_test 4열
outputs/04_speed_extrap/_all_methods_by_group.csv  방법 x 묶음 (묶음 안에서만 평균)
outputs/04_speed_extrap/_final_test_by_speed.csv   최종 test 를 속도 150/175/200 으로 쪼갠 표
outputs/04_speed_extrap/_final_test_by_speed.png   같은 것의 성능 곡선 (`table_role == 'main'` 9종)
outputs/04_speed_extrap/<단계>/<방법>_embedding_*.png  seen/unseen + 테스트 속도별 임베딩

outputs/05_ambiguous_included_A/   A 를 ambiguous 포함으로 재채점 (구조는 03_baselines 와 동일)
outputs/06_ambiguous_included_C/   C 를 ambiguous 포함으로 재채점 (구조는 04_speed_extrap 과 동일)

outputs/08_speed_loo_B/            B 실험 (속도 leave-one-level-out 7-fold). 구조는 03_baselines 와 동일
  _paper_table.csv 외 집계 4종      30행 = 비교군 24 + 제안 5 + 재현 검증 사본 1
  _embeddings_fold7_seed0.npz      임베딩 좌표 — fold 7 (속도 200) seed 0, 10종 (비교군 9 + final v1)
                                   C 쪽 `_embeddings_foldfinal_test_seed0.npz` 도 같은 10종
                                   (2026-12-09 재생성 — SimTS + final v1 추가)

outputs/10_speed_extrap_ladder/    E 실험 (외삽 사다리). 구조는 03_baselines 와 같되 **집계 단위가 다르다**
  folds_ladder.csv                 12 fold 역할 배정 (`role__up_k1` … `role__dn_k6`)
  00_folds_ladder_cases.csv        **42 케이스 정의의 단일 출처** (fold x 테스트 속도 -> 방향·k·외삽거리)
  00_folds_ladder_summary.csv      fold별 학습/테스트 run 수 + 속도 목록
  _all_methods_by_case_seed.csv    방법 x 42 케이스 x seed — 원자료
  _all_methods_by_case.csv         방법 x 42 케이스 (seed 평균 + 표준편차). **k 고정 비교는 이것으로**
  _paper_table_ladder.csv          방법당 1행, (방향 x 외삽거리) 를 열로 펼친 표
  _effect_decomposition.csv        방법 x 방향 — `r2_test_speed` / `r2_extrap_steps` / `r2_k`
  _ladder_curve_up.png|pdf  _ladder_curve_dn.png|pdf   외삽 거리별 곡선 (현재 `table_role == 'main'` 4종)

★ outputs/07_proposed_final_v1/                    **Proposed (final v1) 모아둔 곳**
  README.md                                        final v1 정의·실행 명령·표 설명·재실험 명령
  table1_model_comparison_final_v1.csv             논문 표 (1) A 실험 — 모델별 비교 (8행 x 34열)
  table1_model_comparison_C_final_v1.csv           논문 표 (1) C 실험 — 지표마다 cv_T/cv_S1/cv_S2/final_test 4단위 (8행 x 122열)
  table2_ablation_study_final_v1.csv               논문 표 (2) 제안 방법 ablation (7행, 전 지표)
  baselines_A/ , baselines_C/                      final v1 의 A·C 산출물 사본 (csv+plot)
  baselines_A_ablations/                           표 (2) ablation 7종의 산출물 사본
  code/ , code_ablations/                          final v1 / ablation 코드 사본
```

**ambiguous 포함 폴더의 AUPRC(ns) 는 기존 폴더와 직접 비교하면 안 된다** — 기준선이 유병률이라
non-steady 비율이 0.081 에서 0.106 으로 올라간다. 진입 오차도 참 진입 시점이 앞당겨져 달라진다.
학습을 하지 않으므로 그 폴더에는 손실 곡선과 학습량 컬럼이 없다.

**C 는 네 단위를 가로질러 평균하지 않는다** — `cv_T`(저속 안 새 장력) / `cv_S1`·`cv_S2`(1수준 속도
외삽, 학습량이 다름) / `final_test`(최종 목표)는 **묻는 질문이 서로 다르다.**

읽는 법은 `docs/outputs_guide.md`, 각 행이 무엇인지는 `docs/baseline_cases.md`.

## 현재 결론

### A 실험 (장력 축)

**가장 강한 비교군은 CoST (창 144)** 이고 AUPRC(ns) 0.832±0.147 이다. 그 다음이
**2차원 통계 기준선(이동창 std+기울기)** 으로 0.718±0.049 — 표현학습 7종 중 CoST·SimMTM 을 뺀
나머지는 이 단순 기준선보다 못하다. Ablation 에서 **CoST 의 scaling/shift 증강을 제거하면
전 종합 지표가 개선**된다(0.853±0.157).

**2026-11-30 — CoST 직계 후속 `SimTS`(ICASSP 2024)를 더했고, 성능이 '방법' 이 아니라
'문맥 길이' 로 설명된다.** SimTS 는 AUPRC(ns) **0.552±0.148** 로 24종 중 11위다. CoST-W144 에
−0.281(0/25, p<.0001) 로 지고 2차원 통계 기준선에도 −0.166(0/25) 으로 진다. 그런데
**`CoST-W256` 과 fold 단위로 거의 평행**하고(+0.019, 25/0), SimTS 의 유효 문맥이 **256**
(수용 영역)이다. 그래서 효과가 분해된다 — **문맥 효과(144→256) −0.299 / 방법 효과(문맥 256
고정) +0.019.** 즉 후속 연구가 이 과제에서 CoST 를 못 이긴 이유는 방법의 우열이 아니라
**아키텍처가 고정한 수용 영역이 이 데이터에 너무 길다**는 것이다. 자세한 것은
`docs/worklog.md` 2026-11-30 §4.

**2026-12-01 — SimTS 를 B·C 에서도 실행했고(연구자 지시로 보류를 해제), 위 분해가 두 축에서
그대로 재현된다.** 집계표 반영은 2026-12-09 (`docs/worklog.md` 2026-12-09).

| | A (5 fold) | **B (7 fold)** | **C `final_test`** |
|---|---|---|---|
| SimTS AUPRC(ns) | 0.552±0.148 | **0.558±0.090** (29종 중 17위) | **0.563±0.004** (24종 중 12위) |
| vs `CoST-W256` | **+0.019** (25/0) | **+0.019** (34/1, p<.0001) | **+0.012** |
| vs `CoST-W144` | −0.281 (0/25) | −0.296 (5/30, p<.0001) | −0.344 |
| vs `CoST-W144-noscaleshift` | −0.301 (0/25) | −0.321 (0/35, p<.0001) | — |
| vs `MovStd-Slope-fixed` | −0.166 (0/25) | −0.149 (10/25, p=.0018) | −0.283 |

B 의 짝지은 Wilcoxon 은 n=35 다. **fold 단위 평행성이 더 선명해진다** — B 7 fold 에서
SimTS 와 `CoST-W256` 의 상관이 **0.996** 인데 `CoST-W144` 와는 **−0.209** 다. 즉 SimTS 는
창 144 의 CoST 가 아니라 **창 256 의 CoST 와 같은 fold 난이도 구조**를 갖고, 이는 수용 영역
256 이 성능을 지배한다는 A 의 해석을 **조건 축을 바꿔도 지지**한다.

### B 실험 (속도 축 내삽 CV) — **제안 방법의 이득이 재현된다**

29종 전부 끝났고(2026-11-11 에 28종, 2026-12-01 에 SimTS), **A 에서 baseline 을 넘은 변형
3종이 B 에서도 넘는다.**
baseline 은 `CoST-W144-noscaleshift`, 짝지은 Wilcoxon n=35 이다.

| 방법 | B F1(ns) | ΔF1 | 승/패 | p | A 의 ΔF1 (p) |
|---|---|---|---|---|---|
| **`CoST-dual-T144-S144-frz`** (final v1) | **.9492** | **+.0155** | 28/7 | **<.0001** | +.0171 (<.0001) |
| `CoST-W144-order` | .9485 | +.0148 | 27/8 | .0001 | +.0124 (.0056) |
| `CoST-dual-T144-S144` | .9484 | +.0147 | 25/10 | .0002 | +.0153 (.0001) |
| `CoST-dual-T144-S144-noord` | .9371 | +.0033 | 18/17 | .5223 | +.0018 (.1336) |
| `CoST-dual-T144-S144-noord-frz` | .9327 | −.0010 | 17/18 | .2726 | +.0001 (1.000) |

final v1 이 29종(집계표 30행) 전체에서도 AUPRC(ns) **0.907±0.053** 로 1위다 (baseline 0.878).
SimTS 를 더한 뒤에도 순위는 그대로다. 그리고
**"차수가 있을 때만 trunk 분리가 유효하다" 가 재현된다** — 차수를 뺀 두 변형은 B 에서도
baseline 과 구분되지 않는다.

**단 A 의 사다리는 사라졌다.** A 는 order < dual < frz 로 개입을 더할 때마다 올라갔지만
B 에서는 셋이 사실상 같다 (+.0148 / +.0147 / +.0155). **B 에서는 분리·동결이 차수 정규화 위에
더해 주는 것이 거의 없다** — 주장은 "차수 정규화가 효과의 본체" 까지만 하는 것이 정확하다.

### C 실험 (속도 축) — **최종 목표는 성립한다**

저속만 학습하고 미학습 고속에서 평가한 `final_test` 에서 **CoST-W144 가 AUPRC(ns) 0.907,
오염률 0.001, 진입 오차 4.2 s** 다. **순위 구조는 A 와 같다** — CoST 1위, 2차원 통계 기준선이
2위(0.847)로 표현학습 5종을 이긴다. 조건 축을 바꿔도 같은 관찰이 재현된다.

예상과 달랐던 것 2가지:

- **미학습 고속이 저속 CV 보다 오히려 쉽다** (24종 중 19종, 평균 +0.078 — SimTS 를 더한 뒤
  재집계한 값이다. SimTS 도 같은 방향으로 +0.043). 미안정 구간 처짐이
  속도에 비례해 커져 non-steady 가 뚜렷해지는 것으로 보인다. 단 학습량도 96 -> 120 run 으로 달라
  교란이 섞여 있다.
- **어려운 조건은 속도 150 이었다.** `MovStd-Slope-fixed` 보존률이 150 에서 0.710, 175·200 에서
  0.971·0.984 인 반면 **CoST·SimMTM 은 세 속도 모두 0.98 이상**이다. 속도를 뭉뚱그려 보고했으면
  보이지 않았을 차이다.

### E 실험 (외삽 거리) — **진행 중. 해석은 보류한다**

1차 10종(통계 8 + `MOMENT` + `TS2Vec`)에서 `r2_test_speed` 가 up 0.856 / dn 0.820 인데
`r2_extrap_steps` 는 0.232 / 0.152 다 — 즉 **외삽 거리보다 테스트 속도가 성능을 설명**한다
(`R-test` 2종은 속도를 고정하면 흩어짐이 **정확히 0.000**). 같은 테스트 속도가 여러 (k, 거리)
조합에서 측정되므로 이 분해가 가능하다.

**단 이 10종은 인코더가 학습 데이터에서 거의 배우지 않는 방법들이다** — 통계량은 고정이고
`MOMENT` 는 zero-shot 이라 학습 데이터가 쓰이는 곳이 GMM 적합뿐이다. 그래서 이것은
**예상된 대조군(부동 기준선)** 결과이고, 진짜 질문은 CoST 계열에서 갈린다.
**2026-12-11 에 표 (2) ablation 7행이 다 차서 A3("차수 정규화가 외삽에서 손해인가")에
답할 재료는 갖춰졌다** — `-order` 와 `-noord` 계열, `-frz` 와 비동결이 모두 들어왔다.
그래도 **결과 분석은 14종이 다 찬 뒤에 한다** (연구자 지시).
요구사항은 `hyperparameters.md` §13.11a.

### ambiguous 포함 재채점 — **결론이 바뀌지 않는다**

ambiguous 6.6% 를 빼고 채점한 것이 결과를 만든 것 아닌가 — 이 물음에 답하기 위해 같은
체크포인트로 ambiguous 를 포함해 다시 채점했다(2026-10-28, `hyperparameters.md` §13.9).

**23종 AUPRC 순위 상관이 A 0.989 / C final_test 0.981 로 순위 구조가 그대로다**
(SimTS 는 ambiguous 포함 재채점을 돌리지 않아 이 23종에 들어가지 않는다).
CoST 계열이 상위, 2차원 통계 기준선이 그 뒤라는 관찰도 유지된다. 절대값은 채점 대상이
6.6% 늘면서 전반적으로 조금 낮아진다 — 예: `CoST-W144` final_test 오염률 0.001 → 0.007,
보존률 0.992 → 0.980, AUROC 0.989 → 0.964.

즉 **ambiguous 제외가 유리한 쪽으로 결과를 만든 것이 아니다.**

**알려진 한계**: 저장소 기본값을 그대로 쓰는 As-published 방침 때문에 **데이터 통과 횟수가
방법마다 3.17~38.1회로 다르고, 통과 횟수와 AUPRC 가 거의 역순**이다 — 방법 간 성능차에 학습량
효과가 섞여 있다 (`hyperparameters.md` §11 문제 2·9, §13.2).
