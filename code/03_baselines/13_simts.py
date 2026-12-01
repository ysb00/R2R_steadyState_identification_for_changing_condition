# =============================================================================
# 03_baselines/13_simts.py : SimTS 비교군 어댑터
#
# 방법 : SimTS (Zheng et al., ICASSP 2024 / arXiv 2303.18205) — **CoST 의 직계 후속**이다.
#        과거 구간(길이 K)의 표현에서 **미래 구간의 잠재를 예측**하도록 학습한다.
#        음성 쌍을 쓰지 않고 양성 쌍만 쓰며, 저장소 기본 실행 경로에 **증강이 없다**.
#
# 왜 추가했나 (2026-11-30 연구자 결정) — 가장 강한 비교군 CoST 가 2022년이라
#   "그 뒤 4년의 후속 연구와 비교했는가" 에 답할 비교군이 필요했다. SimTS 는
#   ① CoST 를 명시적으로 비판한 같은 계열의 후속이고
#   ② As-published 가 증강 없음이라, LaST 제외로 비어 있던 "증강 없는 대조학습" 자리도 메운다
#      (research_plan.md §3.1 (3-1) ④ 의 "증강이 진폭 정보를 지운다" 와 분리해 볼 수 있는 비교군).
#   선별 4검사를 통과했다 — 상세는 code/03_baselines/external_versions.csv 의 SimTS 행.
#
# 외부 저장소 : https://github.com/xingyu617/SimTS_Representation_Learning
#   clone 위치 : code/03_baselines/external/SimTS  (git 추적 제외)
#   커밋       : 3e98448dd6434eadbe4c0abbc41543afb349d163
#   원본은 한 줄도 수정하지 않는다. 본 파일이 어댑터(데이터 변환 + 호출 + 평가)다.
#
# 구조가 강제하는 제약 (임의 선택이 아니다 — 2026-11-30 선별 검사로 실측)
#   1) `encode()` 는 **창의 마지막 시점 1개만** 내놓는다 — `_eval_with_pooling`(simts.py:297)
#      이 `net(...)` 의 2번째 반환값 `trend_h_repr = trend_h[:, -1, :]` 를 쓰고 unsqueeze 한다.
#      실측: encode(x) -> (3, 1, 320).
#      **그래서 `encode()` 를 쓰지 않고 `net` 을 직접 호출한다** (아래 `encode_full`).
#      net 의 **1번째 반환값 `trend_h` 가 이미 (B, T, 320) 시점별 표현**이고, 선별 검사에서
#      **인과적**임을 확인했다 (원거리 교란 민감도: 과거 0.988 / 미래 **정확히 0.0**).
#      따라서 TS2Vec·SoftCLT 와 같은 **'창 없이 run 전체'** 규약을 쓸 수 있다
#      (research_experiments_plan.md 3절: "시점 단위 표현 방법은 그대로; CoST 는 마지막 시점만
#      내놓으므로 이동창"). SimTS 는 시점 단위를 내놓으므로 TS2Vec 쪽에 해당한다.
#      원본은 수정하지 않는다 — 저장소의 net 을 그대로 호출할 뿐이다.
#      **이동창을 쓰지 않는 이유는 비용이기도 하다** (연구자 결정 2026-11-30): 이동창은 창 144 를
#      1 시점씩 전진시키며 매번 전체를 재계산해 **144배 중복**이고, 실측 회당 938 s 중 **677 s**
#      가 추론이었다 (약 20 PFLOP). run 전체 1회 인코딩은 약 65 TFLOP 로 300배 적다.
#   2) `max_train_length` 는 **모델 파라미터 shape 이다** — `timestep = max_train_length - K` 이고
#      `LinearPred` 의 `nn.Linear(1, timestep)` 가 그 길이로 고정된다. 학습 루프가 주는
#      `x2 = x[:, K:max_train_length]` 의 길이와 **반드시 같아야** 한다.
#      그래서 저장소 기본값 3000 은 **쓸 수 없다** — run 길이 1300 에서 x2 가 1099 인데
#      timestep 이 2799 로 고정돼 차원 불일치 크래시가 난다 (실측). CoST 가 같은 이유로
#      3000 을 못 쓴 것과 같은 자리다 (external_versions.csv 의 CoST 행).
#   3) 인코더의 최장 커널이 **256** 이다 (CoST 는 128). multi_cnn 은 **병렬**이라 쌓이지 않으므로
#      수용 영역이 곧 256 샘플(27.9 s)이다. 창을 씌우지 않으므로 이것이 유효 문맥이 된다.
#   4) `LinearPred.__init__`(simts.py:78) 이 `SimTS(device=)` 를 무시하고 GPU 가 있으면 거기
#      올린다 (원본 하드코딩). 그래서 DEVICE='cuda' 가 아니면 device 불일치가 난다.
#   5) `raw_length` 인자는 받기만 하고 쓰지 않는다 (simts.py:100). 참값을 넘겨 둔다.
#
# 창 : **씌우지 않는다** (연구자 결정 2026-11-30). TS2Vec·SoftCLT 와 같은 처리다.
#   한 번 창 144(규칙 1b)로 돌렸다가 바꿨다. 바꾼 이유 2가지 —
#     ① **규약 일관성**: 창은 CoST 처럼 '마지막 시점만 내놓는' 방법에 **어쩔 수 없이** 씌우는
#        것이다. SimTS 의 net 은 시점별을 내놓으므로 창 144 는 우리가 임의로 씌운 제약이 되고,
#        같은 성질의 TS2Vec·SoftCLT 에 씌우지 않은 것과 비일관적이다.
#     ② **비용**: 이동창 144 는 A+B+C 가 약 26 h, 창 없음은 약 2 h 다 (제약 1 참조).
#   대가 — baseline `CoST-W144` 와 **유효 문맥이 다르다** (SimTS 256 = 수용 영역 / CoST 144).
#   논문에 반드시 적는다: "SimTS 는 시점별 표현을 내놓으므로 TS2Vec·SoftCLT 와 같이 창 없이
#   run 전체를 인코딩했고, 유효 문맥은 인코더 수용 영역 256 샘플이다."
#   규칙 1b(§12)와 충돌하지 않는다 — 1b 는 **우리가 창을 고를 때** 의 규칙이고, 여기서는
#   창을 고르지 않는다. 수용 영역 256 은 저장소 기본 커널이 정한 아키텍처 속성이다.
#
# max_train_length : **1300 = 패딩 후 run 길이** ([데이터], 연구자 결정 2026-11-30).
#   제약 2)가 허용하는 값 중 데이터가 주는 최대이고, crop 이 일어나지 않아 난수 오프셋도 없다.
#   **학습량은 이 값과 무관하다** — 저장소가 만드는 조각 수가 `index = [i*K for i in
#   range(T // K)]` 로 **K=201 만으로** 정해져 어떤 값에서도 6조각(학습 instance 1008,
#   126 iter/epoch)이다. 즉 CoST 를 괴롭힌 "창이 학습량을 바꾼다"(§11 문제 9) 교란이
#   SimTS 에는 없다. 실측 근거는 worklog.md 2026-11-30.
#
# hyperparameter : 창·max_train_length 를 뺀 나머지는 저장소 기본값 그대로 (train_simts.py argparse).
#   반복수도 저장소 기본 규칙을 쓴다 (`300 if train_data.size <= 100000 else 600`).
#
# 입력 : outputs/merged_data.csv        (`Trigger 4` 는 읽지 않는다 — 채점은 evaluation.py 안에서만)
#        splits.py 가 분할에 맞는 fold 파일을 읽는다 (A: folds.csv / B: folds.csv / C: folds_c.csv)
# 출력 : A -> outputs/03_baselines/13_simts/ , B -> outputs/08_speed_loo_B/13_simts/ ,
#        C -> outputs/04_speed_extrap/13_simts/
#        run/fold/summary/config csv + heatmap + 손실곡선
# 실험 : 인자로 고른다 — 'tension' (A) / 'b' (B) / 'c' (C)
# 실행 : python code/03_baselines/13_simts.py           (A 실험, 기본값)
#        python code/03_baselines/13_simts.py b         (B 실험)
#        python code/03_baselines/13_simts.py c         (C 실험)
# =============================================================================
import os, sys, time, random
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'external', 'SimTS'))
import evaluation as ev
import splits
from simts import SimTS                                                 # 외부 저장소 원본
from utils import init_dl_program                                       # 외부 저장소 원본의 시드 초기화

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'tension'   # 'tension' (A) | 'b' (B) | 'c' (C)
INFER = splits.set_amb_mode(sys.argv[2:])   # 2번째 인자 'amb' -> ambiguous 포함 채점 + 재학습 없이 추론만
# =============================================================================
# hyperparameter
# =============================================================================
SEED = 0                        # 난수 시드 (seed 반복의 시작값)
N_SEEDS = 5                     # seed 반복 횟수

RECEPTIVE_FIELD = 256           # 최장 커널 = 유효 문맥 (창을 씌우지 않으므로 이것이 문맥이다)
N_ITERS = None if SPLIT == 'tension' else 600
# A 실험 : 저장소 기본값 None. 내부 규칙(학습 데이터 원소 수 > 100,000 이면 600, 아니면 300)이
#          적용되고, 학습 168 run x 1300 = 218,400 이라 **항상 600** 이 선택된다.
# B·C 실험 : **600 으로 고정한다** (CoST 와 같은 정책 — docs/hyperparameters.md §13.0).
#          C 의 cv_S1 은 학습 60 run = 78,000 으로 **자동 규칙이 300 을 고르는 유일한 fold** 다.
#          두면 cv_S1 만 혼자 절반 학습해서 '외삽이 어려워서' 인지 '덜 학습해서' 인지 분리되지 않는다.
#          600 은 다른 fold 에서 저장소 규칙이 실제로 고른 값이므로 임의값을 새로 들인 것이 아니다.

DEVICE = 'cuda'                 # 저장소 기본값 (train_simts.py --gpu 0). 제약 4) 때문에 필수다
BATCH_SIZE = 8                  # 저장소 기본값 (train_simts.py --batch-size)
LR = 0.001                      # 저장소 기본값 (train_simts.py --lr)
REPR_DIMS = 320                 # 저장소 기본값 (train_simts.py --repr-dims)
K_HIST = 201                    # 저장소 기본값 (train_simts.py --K) — 과거 구간 길이
KERNELS = [1, 2, 4, 8, 16, 32, 64, 128, 256,
           1, 2, 4, 8, 16, 32, 64, 128, 256]       # 저장소 기본값 (train_simts.py --kernels, 18종)
ENCODE_BATCH = 16               # **[임의]** — 추론 instance 배치. 결과에 영향 없다 (GPU 메모리용).
                                # multi_cnn 이 커널 18개의 출력을 **동시에** 쌓아 평균하므로
                                # 18 x B x 1300 x 320 x 4 B 가 필요하다 — B=16 에서 약 0.5 GB

METHOD = 'SimTS'
STAGE = '13_simts'
IN_PATH = 'outputs/merged_data.csv'
OUT_DIR = splits.resolve(SPLIT, STAGE)
CKPT_DIR = splits.ckpt_dir(SPLIT, STAGE)   # 인코더를 읽는 곳 (추론 모드에서도 기존 실험 것을 쓴다)

T1 = 'Film Tension #1 (kg)'     # 원본 컬럼명 (변경하지 않음)
TS, RS, VS = ev.TS, ev.RS, ev.VS

# =============================================================================
# Step 1. 데이터 로드 (`Trigger 4` 는 읽지 않는다) + fold 배정
# =============================================================================
t0 = time.time()
df = pd.read_csv(IN_PATH, usecols=['run_id', 'k', T1, TS, RS, VS])
df['e'] = df[T1] - df[TS]
sp = splits.load(SPLIT)
df = df.sort_values(['run_id', 'k']).reset_index(drop=True)
run_ids = sp.run_ids                                                    # run 순서는 분할 파일을 따른다
print(f'[Step 1] rows = {len(df)}, runs = {len(run_ids)} ({time.time() - t0:.1f} s)')

# =============================================================================
# Step 2. 저장소 입력 형식으로 변환 : (n_instance, n_timestamps, n_features)
#         run 마다 길이가 1275~1300 으로 다르므로 최대 길이에 맞춰 NaN 으로 채운다
#         (SimTS 는 TS2Vec 계열이라 결측을 NaN 으로 받도록 설계되어 있다)
# =============================================================================
t0 = time.time()
by_run = {r: g for r, g in df.groupby('run_id', sort=False)}
lengths = np.array([len(by_run[r]) for r in run_ids])
x = np.full((len(run_ids), lengths.max(), 1), np.nan)
for i, r in enumerate(run_ids):
    x[i, :lengths[i], 0] = by_run[r].e.to_numpy()
e_flat = np.concatenate([by_run[r].e.to_numpy() for r in run_ids])      # 패딩을 제거한 시점 순서 (표현과 같은 순서)
id_flat = pd.concat([by_run[r][['run_id', 'k', TS, RS, VS]] for r in run_ids], ignore_index=True)
MAX_TRAIN_LENGTH = int(lengths.max())           # = 1300. 제약 2) 가 요구하는 값 (위 설명 참조)
print(f'[Step 2] 입력 배열 {x.shape}, run 길이 {lengths.min()}~{lengths.max()}, '
      f'패딩 비율 {np.isnan(x).mean():.3f}, max_train_length = {MAX_TRAIN_LENGTH} '
      f'({time.time() - t0:.1f} s)')


def unpad(z):
    # 역할 : (n_run, t_max, d) 표현에서 패딩 구간을 떼어내고 시점 순서로 이어 붙인다.
    # 입력 : z (n_run, t_max, d) encode 결과 / 전역 lengths 를 쓴다
    # 출력 : (sum(lengths), d) — e_flat, id_flat 과 같은 순서
    return np.concatenate([z[i, :lengths[i]] for i in range(len(lengths))])


def encode_full(model, data):
    # 역할 : run 전체를 한 번에 인코딩해 **시점별** 표현을 얻는다 (창 없음).
    #        `model.encode()` 를 쓰지 않는다 — 제약 1) 참조. net 의 1번째 반환값을 쓴다.
    #        원본은 수정하지 않고 저장소의 net 을 그대로 호출한다.
    # 입력 : data (n_run, t_max, 1) — 뒤쪽이 NaN 패딩일 수 있다
    # 출력 : (n_run, t_max, d) float32
    # 주의 2건
    #   ① `CausalCNNEncoder.forward` 가 입력 텐서를 **제자리에서** 고친다 (NaN -> 0,
    #      encoder.py:207~208). 그래서 반드시 복사본을 넘긴다.
    #   ② 그 NaN -> 0 치환이 뒤쪽 패딩에만 걸리고, 인코더가 **인과적**이라 패딩보다 앞선
    #      시점의 표현은 영향을 받지 않는다 (선별 검사 2b: 미래 민감도 0.0). 패딩 구간의
    #      표현은 unpad() 가 떼어낸다.
    model.net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(data), ENCODE_BATCH):
            xb = torch.tensor(data[i:i + ENCODE_BATCH], dtype=torch.float32, device=DEVICE)
            trend_h, _, _ = model.net(xb, x_f=None, mask=None, train=False)
            out.append(trend_h.cpu().numpy())
    return np.concatenate(out, axis=0)


# =============================================================================
# Step 3. fold × seed 별로 학습 fold 에서 인코더를 자기지도 학습하고,
#         학습 fold 표현으로 트랙 A 후단(GMM)을 적합한 뒤 검증 fold 에 적용한다
# =============================================================================
#         중간 결과(fold×seed 지표, 학습 손실, 인코더 가중치)는 하나 끝날 때마다 바로 저장한다
if not INFER:                                                   # 추론 모드는 체크포인트를 쓰지 않는다
    os.makedirs(f'{OUT_DIR}/checkpoints', exist_ok=True)

if os.path.exists(f'{OUT_DIR}/{METHOD}_fold_metrics.csv'):       # 이미 돌렸으면 건너뛴다
    print(f'[Step 3] {METHOD}: 이미 결과가 있어 건너뛴다', flush=True)
    sys.exit(0)

run_m, fold_m, loss_m = [], [], []
for f in sp.folds:
    # C 실험에서는 '학습 = 검증 아닌 전부' 가 아니다 (고속 run 은 CV fold 에서 미사용)
    is_train_run, is_val_run = sp.run_role(f)
    is_train_pt, is_val_pt = sp.point_role(f, lengths)
    for seed in range(SEED, SEED + N_SEEDS):
        t0 = time.time()
        # 저장소 원본의 시드 초기화 경로를 그대로 따른다 (train_simts.py:54~59)
        random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
        init_dl_program(0 if DEVICE == 'cuda' else 'cpu', seed=seed)
        # 손실은 **iteration 단위**로도 받는다. 저장소의 fit 은 epoch 누적만 반환한다.
        # after_iter_callback / after_epoch_callback 은 저장소가 제공하는 확장점이므로 원본 수정이 아니다
        # (simts.py:269, :292 에서 호출된다).
        iter_loss, epoch_iters = [], []
        model = SimTS(input_dims=1, raw_length=MAX_TRAIN_LENGTH, K=K_HIST, kernel_list=KERNELS,
                      max_train_length=MAX_TRAIN_LENGTH, output_dims=REPR_DIMS,
                      device=DEVICE, lr=LR, batch_size=BATCH_SIZE,
                      after_iter_callback=lambda _m, l: iter_loss.append(l),
                      after_epoch_callback=lambda m, _l: epoch_iters.append(m.n_iters))
        if INFER:                                                   # 재학습 없이 저장된 인코더만 불러온다
            ck = f'{CKPT_DIR}/{METHOD}_fold{f}_seed{seed}.pt'
            assert os.path.exists(ck), f'체크포인트가 없다: {ck} (먼저 같은 분할로 학습을 돌릴 것)'
            model.load(ck)
            loss_log = []
            t_fit = time.time() - t0
        else:
            # 저장소의 fit 은 **(loss_log, best_net) 튜플**을 돌려준다 (CoST 는 리스트만 돌려준다).
            # `best_net` 은 쓰지 않는다 — 저장소 자신도 쓰지 않는다 (`train_simts.py:138` 의
            # `model.net = best_net` 이 **주석 처리**돼 있어 As-published 경로는 최종 net 을 쓴다).
            # 따라서 아래 model.save() 가 담는 self.net 이 저장소와 같은 것이다.
            loss_log, _best_net = model.fit(x[is_train_run], n_iters=N_ITERS, verbose=False)   # 학습 fold 신호만, 라벨 없음
            t_fit = time.time() - t0
            model.save(f'{OUT_DIR}/checkpoints/{METHOD}_fold{f}_seed{seed}.pt')     # 학습된 인코더 (재현·재분석용)

        # 창 없이 run 전체를 인코딩한다 (TS2Vec·SoftCLT 와 같은 규약). 제약 1) 참조.
        z = unpad(encode_full(model, x))
        gmm, sidx, emeans = ev.fit_steady_gmm(z[is_train_pt], e_flat[is_train_pt], seed)
        pred, score = ev.predict_steady(gmm, sidx, z[is_val_pt])
        r, fr = ev.score_fold(id_flat[is_val_pt], pred, score, METHOD, f, seed)
        fr['receptive_field'] = RECEPTIVE_FIELD
        fr['total_sec'] = time.time() - t0
        if INFER:                                       # 학습량 기록은 학습했을 때만 의미가 있다
            fr['steady_cluster'], fr['e_mean_c0'], fr['e_mean_c1'] = sidx, emeans[0], emeans[1]
            run_m.append(r), fold_m.append(fr)
            ev.append_progress(OUT_DIR, METHOD, 'progress_fold', fr)
            ev.append_progress(OUT_DIR, METHOD, 'progress_run', r)
            print(f'[Step 3] fold {f} seed {seed}: 체크포인트 재사용 (학습 생략), '
                  f'전체 {time.time() - t0:.0f} s, '
                  f'군집별 e 평균 {np.round(emeans, 3)} -> steady = 군집 {sidx}, '
                  f'steady 판정 비율 {pred.mean():.3f}, 오염률 {fr.pooled_contamination_rate.iloc[0]:.3f}, '
                  f'보존률 {fr.pooled_retention_rate.iloc[0]:.3f}', flush=True)
            continue
        fr['fit_sec'] = t_fit
        fr['n_epochs'], fr['n_iters'] = model.n_epochs, model.n_iters
        # 1 epoch 의 iteration 수. n_iters // n_epochs 로 구하면 마지막 epoch 이 중간에 끊겨
        # 참값보다 크게 나온다. 첫 epoch 끝의 누적 iter 가 참값이다 (CoST 어댑터와 같은 처리).
        fr['iters_per_epoch'] = epoch_iters[0] if epoch_iters else np.nan
        # SimTS 는 조각 수가 K 로만 정해져 창·max_train_length 와 무관하다 (머리말 참조).
        # 그래도 CoST 와 같은 컬럼을 남겨 학습량 동등성을 감사할 수 있게 둔다.
        fr['data_passes'] = model.n_iters / epoch_iters[0] if epoch_iters else np.nan
        fr['samples_seen'] = model.n_iters * BATCH_SIZE * MAX_TRAIN_LENGTH
        fr['epoch_mean_loss_last'] = loss_log[-1] if len(loss_log) else np.nan   # 저장소가 주는 epoch 누적
        fr['final_loss'] = float(np.mean(iter_loss[-20:])) if iter_loss else np.nan   # 마지막 20 iter 평균
        fr['steady_cluster'], fr['e_mean_c0'], fr['e_mean_c1'] = sidx, emeans[0], emeans[1]
        lo = pd.DataFrame({'fold': f, 'seed': seed,
                           'iter': np.arange(1, len(iter_loss) + 1), 'loss': iter_loss})
        run_m.append(r), fold_m.append(fr), loss_m.append(lo)

        ev.append_progress(OUT_DIR, METHOD, 'progress_fold', fr)     # 중간 저장 (끊겨도 여기까지 남는다)
        ev.append_progress(OUT_DIR, METHOD, 'progress_run', r)
        ev.append_progress(OUT_DIR, METHOD, 'loss', lo)
        loss_txt = f'{loss_log[0]:.4f} -> {loss_log[-1]:.4f}' if len(loss_log) else '기록 없음'
        print(f'[Step 3] fold {f} seed {seed}: 학습 {t_fit:.0f} s, 전체 {time.time() - t0:.0f} s, '
              f'epoch {model.n_epochs} 손실 {loss_txt}, '
              f'군집별 e 평균 {np.round(emeans, 3)} -> steady = 군집 {sidx}, '
              f'steady 판정 비율 {pred.mean():.3f}, 오염률 {fr.pooled_contamination_rate.iloc[0]:.3f}, '
              f'보존률 {fr.pooled_retention_rate.iloc[0]:.3f}', flush=True)

# =============================================================================
# Step 4. 최종 산출물 저장
# =============================================================================
run_m, fold_m = pd.concat(run_m, ignore_index=True), pd.concat(fold_m, ignore_index=True)
if not INFER:                                               # 추론 모드는 학습하지 않아 손실 곡선이 없다
    ev.plot_loss_curves(pd.concat(loss_m, ignore_index=True), OUT_DIR, METHOD, 'SimTS cosine loss')
ev.save_results(OUT_DIR, METHOD, run_m, fold_m,
                {**ev.EVAL_CONFIG, 'SPLIT': SPLIT, 'SEED': SEED, 'N_SEEDS': N_SEEDS,
                 'N_ITERS': N_ITERS, 'MAX_TRAIN_LENGTH': MAX_TRAIN_LENGTH,
                 'K_HIST': K_HIST, 'DEVICE': DEVICE, 'BATCH_SIZE': BATCH_SIZE, 'LR': LR,
                 'REPR_DIMS': REPR_DIMS, 'KERNELS': KERNELS,
                 # 창을 씌우지 않는다 — TS2Vec·SoftCLT 와 같은 규약 (제약 1 참조)
                 'ENCODE': 'full_run_no_window', 'RECEPTIVE_FIELD': RECEPTIVE_FIELD,
                 'ENCODE_BATCH': ENCODE_BATCH,
                 'repo': 'xingyu617/SimTS_Representation_Learning',
                 'commit': '3e98448dd6434eadbe4c0abbc41543afb349d163'})
