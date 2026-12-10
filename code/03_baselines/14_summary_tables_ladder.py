# =============================================================================
# 03_baselines/14_summary_tables_ladder.py : E 실험(외삽 사다리) 결과를 집계한다
#
# 왜 전용 집계가 필요한가 — A·B·C 집계는 **fold 가 채점 단위**다. E 는 다르다.
#   E 의 fold 하나는 "학습 블록" 이고, 검증셋은 **블록 바깥 전 수준**이다. 그래서 fold 를
#   그대로 평균하면 외삽 거리 1~6단계가 한 숫자로 뭉개진다. 채점 단위는
#   **(fold, 테스트 속도) = 케이스** 이고 그것이 42개다 (up 21 + dn 21).
#   fold 12개로 케이스 42개를 덮는 것이 이 설계의 요점이다 (hyperparameters.md §13.11).
#
# 이 설계가 분리해 주는 것 — **외삽 거리와 테스트 속도 난이도**
#   같은 테스트 속도가 여러 (k, 외삽거리) 조합에서 측정된다. 예를 들어 up 방향의 속도 200 은
#   (k=1,거리6) … (k=6,거리1) 로 6번 나온다. 그래서 테스트 속도를 고정하면 외삽 거리만
#   달라지고, 반대로 외삽 거리를 고정하면 속도만 달라진다. 두 효과의 설명력(R²)을 따로 낸다.
#   **같은 k 안에서 거리를 비교하는 것은 학습이 완전히 동일한 모델 하나를 쓰므로
#   학습량 교란이 원리적으로 없다** (§13.11 학습량 정책 안 A).
#
# 출력 (outputs/10_speed_extrap_ladder/)
#   ① `_all_methods_by_case_seed.csv`  방법 x 케이스 x seed — 평균으로 누르기 전 원자료
#   ② `_all_methods_by_case.csv`       방법 x 케이스 (seed 평균 + seed 표준편차)
#   ③ `_paper_table_ladder.csv`        방법당 1행. (방향 x 외삽거리) 를 열로 펼친 표
#   ④ `_effect_decomposition.csv`      방법 x 방향 — 외삽거리 R² vs 테스트속도 R²
#   ⑤ `_ladder_curve_up.png|pdf` / `_ladder_curve_dn.png|pdf`  외삽 거리별 성능 곡선
#
# 지표 복원 — `*_run_metrics.csv` 에서 혼동행렬을 되살려 **케이스 안에서 합산**한다.
#   `*_fold_metrics.csv` 의 `pooled_` 는 fold 전체(= 바깥 전 수준)를 한 덩어리로 계산한 값이라
#   속도별로 쪼갤 수 없다. 복원식과 그 근거는 `12_summary_tables_c.py` 의 `confusion()` /
#   `pooled_from_counts()` 가 정본이고, 여기서는 **같은 식을 그대로 쓴다** (아래 두 함수).
#   AUROC·AUPRC·진입 시점은 점수 분포를 저장하지 않아 복원이 불가능하므로 run 평균을 쓴다
#   (C 쪽 `_final_test_by_speed.csv` 와 같은 규약).
#   복원이 맞는지는 Step 2 에서 fold 전체로 다시 합산해 저장된 `pooled_` 와 대조한다.
#
# 입력 : outputs/10_speed_extrap_ladder/*/*_run_metrics.csv, *_fold_metrics.csv
#        outputs/10_speed_extrap_ladder/00_folds_ladder_cases.csv  (케이스 정의의 단일 출처)
#        outputs/03_baselines/_all_methods_full_table.csv           (방법 분류 — A 집계의 것)
# 실행 : python code/03_baselines/14_summary_tables_ladder.py   (repo 루트에서)
# =============================================================================
import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluation as ev
import splits

OUT_DIR = splits.out_root('e')
CASES = f'{OUT_DIR}/00_folds_ladder_cases.csv'
A_TABLE = f"{splits.out_root('tension')}/_all_methods_full_table.csv"
VS = ev.VS                                                     # 'Web Speed setting value (mm/sec)'

RUNMEAN_COLS = ['auroc', 'auprc', 'auprc_steady', 'entry_err_s']
CURVE_METRICS = [('pooled_contamination_rate', 'Contamination rate'),
                 ('pooled_retention_rate', 'Retention rate'),
                 ('runmean_auprc', 'AUPRC (non-steady), run mean')]

# --- 집계에서 빼는 방법 — **E 실험의 범위는 14종이고 아래 3종은 그 밖이다** (연구자 결정 2026-12-10)
#   2026-12-10 실행에서 `nrot=1` 을 빼고 호출해 N_ROT 기본값 2 (창 288) 로 돌아간 산출물이다.
#   목표였던 창 144 판은 다시 돌렸고(`CoST-W144-order` / `CoST-dual-T144-S144-noord-frz`),
#   이 3종은 **지우지 않고 남기되 집계에만 넣지 않는다.**
#   `09_summary_tables.py` 의 `EXCLUDE_STAGES` 와 같은 규약이되 **단계가 아니라 방법 단위**다 —
#   `CoST-W144-order` 와 `CoST-W288-order` 가 같은 단계 폴더에 있어 폴더로는 가를 수 없다.
#   (제외해도 산출물은 지워지지 않는다 — 방법별 CSV·heatmap·체크포인트는 그대로 있다.)
EXCLUDE_METHODS = ('CoST-W288-order', 'CoST-W288-noscaleshift',
                   'CoST-dual-T144-S288-noord-frz')

# --- 방법 분류를 A 집계 결과에서 읽는다 (정의를 중복해 두지 않는다. C 집계와 같은 방식) ---
a_tbl = pd.read_csv(A_TABLE, usecols=['method', 'category', 'table_role'])
CATEGORY = dict(zip(a_tbl.method, a_tbl.category))
ROLE = dict(zip(a_tbl.method, a_tbl.table_role))


def confusion(run_m):
    # 역할 : run 별 지표에서 혼동행렬 4칸을 복원한다 (steady = positive).
    #        케이스 안에서 합산하면 pooled 지표가 된다.
    #        **정본은 `12_summary_tables_c.py` 의 같은 이름 함수다** — 식을 바꾸지 않는다.
    #        오염률이 아니라 f1 로 푸는 이유: TP=0 이고 FP>0 인 run 에서 오염률이 1 이 되어 식이 깨진다.
    # 입력 : run_m  [n_scored, n_nonsteady, retention_rate, f1_nonsteady] 를 가진 DataFrame
    # 출력 : 같은 길이의 DataFrame [tp, fp, fn, tn] (float)
    n_ns = run_m.n_nonsteady.to_numpy(float)
    n_s = run_m.n_scored.to_numpy(float) - n_ns
    tp = run_m.retention_rate.to_numpy(float) * n_s
    fn = n_s - tp
    f1 = run_m.f1_nonsteady.to_numpy(float)
    fp = np.where(n_ns > 0, (2 * n_ns * (1 - f1) - f1 * fn) / (2 - f1), 0.0)
    return pd.DataFrame({'tp': tp, 'fp': fp, 'fn': fn, 'tn': n_ns - fp}, index=run_m.index)


def pooled_from_counts(c):
    # 역할 : 합산된 혼동행렬에서 pooled 지표를 만든다.
    #        **정본은 `12_summary_tables_c.py` 의 같은 이름 함수다.**
    # 입력 : c  tp/fp/fn/tn 을 속성으로 갖는 Series
    # 출력 : 지표 dict ({'pooled_...': 값})
    tp, fp, fn, tn = c.tp, c.fp, c.fn, c.tn
    pred_st, true_st, true_ns = tp + fp, tp + fn, fp + tn
    return {'pooled_contamination_rate': fp / pred_st if pred_st else np.nan,
            'pooled_retention_rate': tp / true_st if true_st else np.nan,
            'pooled_precision_steady': tp / pred_st if pred_st else np.nan,
            'pooled_recall_steady': tp / true_st if true_st else np.nan,
            'pooled_f1_steady': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
            'pooled_precision_nonsteady': tn / (tn + fn) if (tn + fn) else np.nan,
            'pooled_recall_nonsteady': tn / true_ns if true_ns else np.nan,
            'pooled_f1_nonsteady': 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else np.nan,
            'n_scored': tp + fp + fn + tn, 'n_nonsteady': true_ns}


def style_of(method):
    # 역할 : 방법 이름에 맞는 고정 스타일을 찾는다 (접두사가 가장 길게 일치하는 키).
    keys = [k for k in ev.METHOD_STYLE if method.startswith(k)]
    assert keys, f'METHOD_STYLE 에 등록되지 않은 방법: {method}'
    return ev.METHOD_STYLE[max(keys, key=len)]


def r2_by(df, col, key):
    # 역할 : `key` 로 묶은 집단 평균이 `col` 의 분산을 얼마나 설명하는지 (R²) 낸다.
    #        1 에 가까우면 그 변수만으로 성능이 거의 결정된다는 뜻이다.
    # 입력 : df DataFrame / col 대상 지표 컬럼 / key 묶는 컬럼 이름
    # 출력 : R² (분산이 0 이면 NaN)
    v = df[col].to_numpy(float)
    tot = np.nanvar(v)
    if not tot:
        return np.nan
    resid = v - df.groupby(key)[col].transform('mean').to_numpy(float)
    return 1 - np.nanmean(resid ** 2) / tot


# =============================================================================
# Step 1. 케이스 정의를 읽는다 (00_folds.py ladder 가 만든 것. 정의의 단일 출처)
# =============================================================================
cases = pd.read_csv(CASES)
assert len(cases) == 42, f'케이스 수 오류 {len(cases)} (기대 42)'
CASE_KEY = cases.set_index(['fold', 'test_speed'])[['direction', 'k', 'extrap_steps', 'n_train']]
print(f'[Step 1] 케이스 {len(cases)}개 — 1단계 {(cases.extrap_steps == 1).sum()} / '
      f'2단계 이상 {(cases.extrap_steps >= 2).sum()}, fold {cases.fold.nunique()}개')

# =============================================================================
# Step 2. run_metrics 를 (fold, 테스트 속도, seed) 로 쪼개 집계한다
#         검증 : 속도로 쪼개지 않고 fold 전체로 합산한 값이 저장된 pooled_ 와 같은가
# =============================================================================
rows, recon_err, missing, skipped = [], [], [], []
for path in sorted(glob.glob(f'{OUT_DIR}/*/*_run_metrics.csv')):
    method = os.path.basename(path).replace('_run_metrics.csv', '')
    stage = os.path.basename(os.path.dirname(path))
    if method in EXCLUDE_METHODS:                   # 위 EXCLUDE_METHODS 참조
        skipped.append(f'{stage}/{method}')
        continue
    r = pd.read_csv(path)
    r = pd.concat([r, confusion(r)], axis=1)
    stored = pd.read_csv(path.replace('_run_metrics.csv', '_fold_metrics.csv'))

    for (fold, seed), g in r.groupby(['fold', 'seed']):
        # --- 검증 : fold 전체로 합산한 복원값 vs 저장된 pooled_ ---
        got = pooled_from_counts(g[['tp', 'fp', 'fn', 'tn']].sum())
        ref = stored[(stored.fold == fold) & (stored.seed == seed)]
        if len(ref):
            ref = ref.iloc[0]
            for c in ['pooled_contamination_rate', 'pooled_retention_rate', 'pooled_f1_steady',
                      'pooled_f1_nonsteady', 'pooled_precision_nonsteady', 'pooled_recall_nonsteady']:
                if c in ref and pd.notna(ref[c]) and pd.notna(got[c]):
                    recon_err.append(abs(got[c] - ref[c]))

        # --- 케이스(= 테스트 속도) 단위로 쪼갠다 ---
        for spd, gs in g.groupby(VS):
            if (fold, int(spd)) not in CASE_KEY.index:
                missing.append((method, fold, int(spd)))
                continue
            meta = CASE_KEY.loc[(fold, int(spd))]
            row = {'stage': stage, 'category': CATEGORY.get(method, 'unregistered'),
                   'table_role': ROLE.get(method, 'unregistered'), 'method': method,
                   'fold': fold, 'direction': meta.direction, 'k': int(meta.k),
                   'test_speed': int(spd), 'extrap_steps': int(meta.extrap_steps),
                   'n_train_run': int(meta.n_train), 'seed': int(seed), 'n_runs': len(gs)}
            row.update(pooled_from_counts(gs[['tp', 'fp', 'fn', 'tn']].sum()))
            for c in RUNMEAN_COLS:                        # 복원 불가 — run 평균을 쓴다
                if c in gs.columns:
                    row[f'runmean_{c}'] = gs[c].mean()
            if 'entry_err_s' in gs.columns:
                row['runmae_entry_err_s'] = gs.entry_err_s.abs().mean()
            rows.append(row)

cs = pd.DataFrame(rows)
assert len(cs), f'{OUT_DIR} 아래에 run_metrics 가 없다'
if skipped:      # 조용히 빼지 않는다 — 무엇이 빠졌는지 로그에 남긴다 (09_summary_tables.py 와 같은 규약)
    print(f'[제외] EXCLUDE_METHODS 로 {len(skipped)}종을 빼고 집계했다: {skipped}')
if missing:
    print(f'[주의] 케이스 정의에 없는 (fold, 속도) {len(missing)}건: {sorted(set(missing))[:5]}')
print(f'[Step 2] 혼동행렬 복원 오차 (pooled 재합산 vs 저장값): 최대 {max(recon_err):.2e}, '
      f'{len(recon_err)}건' if recon_err else '[Step 2] 복원 검증 대상 없음')

# =============================================================================
# Step 3. ① 케이스 x seed 원자료  ② 케이스 (seed 평균 + seed 표준편차)
# =============================================================================
FRONT = ['stage', 'category', 'table_role', 'method', 'direction', 'k', 'fold',
         'test_speed', 'extrap_steps', 'n_train_run']
num = [c for c in cs.select_dtypes(include=[np.number]).columns
       if c not in ('seed', 'k', 'test_speed', 'extrap_steps', 'n_train_run')]
cs = cs[FRONT + ['seed'] + [c for c in cs.columns if c not in FRONT + ['seed']]]

agg = cs.groupby(FRONT, sort=False)[num].agg(['mean', 'std'])
agg.columns = [f'{a}__{b}' for a, b in agg.columns]
by_case = agg.reset_index()
by_case.insert(len(FRONT), 'n_seeds', cs.groupby(FRONT, sort=False).seed.nunique().to_numpy())

# =============================================================================
# Step 4. ③ 논문 표 — 방법당 1행, (방향 x 외삽거리) 를 열로 펼친다
#         k 를 가로질러 평균한다. **학습량이 k 에 따라 달라지므로 그 사실을 열 이름에 남긴다**
#         (§13.11 학습량 정책 안 A — n_iters 600 고정이라 data_passes 가 k 에 반비례한다).
#         k 고정 비교는 ② `_all_methods_by_case.csv` 로 한다.
# =============================================================================
SHOW = [('pooled_retention_rate', 'retention'), ('pooled_contamination_rate', 'contamination'),
        ('pooled_f1_nonsteady', 'f1_ns'), ('runmean_auprc', 'auprc_ns'),
        ('runmean_auroc', 'auroc'), ('runmae_entry_err_s', 'entry_mae_s')]
prows = []
for (method,), g in cs.groupby(['method']):
    r = {'method': method, 'category': g.category.iloc[0], 'table_role': g.table_role.iloc[0],
         'n_cases': g.groupby(['fold', 'test_speed']).ngroups, 'n_rows': len(g)}
    for d in ['up', 'dn']:
        for steps in range(1, 7):
            sub = g[(g.direction == d) & (g.extrap_steps == steps)]
            for col, name in SHOW:
                if col in g.columns and len(sub):
                    r[f'{name}_{d}_d{steps}_mean'] = sub[col].mean()
                    r[f'{name}_{d}_d{steps}_std'] = sub[col].std()
                else:
                    r[f'{name}_{d}_d{steps}_mean'] = r[f'{name}_{d}_d{steps}_std'] = np.nan
    prows.append(r)
paper = pd.DataFrame(prows).sort_values('method')

# =============================================================================
# Step 5. ④ 효과 분해 — 외삽 거리 vs 테스트 속도, 어느 쪽이 성능을 설명하는가
#         같은 테스트 속도가 여러 (k, 거리) 에서 측정되므로 둘을 따로 뗄 수 있다.
# =============================================================================
drows = []
for (method, d), g in cs.groupby(['method', 'direction']):
    gm = g.groupby(['fold', 'test_speed']).agg(
        {'runmean_auprc': 'mean', 'pooled_f1_nonsteady': 'mean',
         'extrap_steps': 'first', 'test_speed': 'first', 'k': 'first'}).reset_index(drop=True)
    r = {'method': method, 'direction': d, 'n_cases': len(gm)}
    for col, name in [('runmean_auprc', 'auprc_ns'), ('pooled_f1_nonsteady', 'f1_ns')]:
        r[f'{name}__r2_test_speed'] = r2_by(gm, col, 'test_speed')
        r[f'{name}__r2_extrap_steps'] = r2_by(gm, col, 'extrap_steps')
        r[f'{name}__r2_k'] = r2_by(gm, col, 'k')
        rng = gm.groupby('test_speed')[col].agg(lambda s: s.max() - s.min())
        r[f'{name}__max_range_at_fixed_speed'] = rng.max()
    drows.append(r)
decomp = pd.DataFrame(drows).sort_values(['method', 'direction'])

paths = {'case_seed': f'{OUT_DIR}/_all_methods_by_case_seed.csv',
         'case': f'{OUT_DIR}/_all_methods_by_case.csv',
         'paper': f'{OUT_DIR}/_paper_table_ladder.csv',
         'decomp': f'{OUT_DIR}/_effect_decomposition.csv'}
cs.to_csv(paths['case_seed'], index=False)
by_case.to_csv(paths['case'], index=False)
paper.to_csv(paths['paper'], index=False)
decomp.to_csv(paths['decomp'], index=False)
for k, p in paths.items():
    s = pd.read_csv(p)
    print(f'[save] {p}  {s.shape[0]} 행 x {s.shape[1]} 컬럼')

unreg = sorted(set(cs.loc[cs.category == 'unregistered', 'method']))
if unreg:
    print(f'[주의] A 집계 표에 없는 방법: {unreg}')

# =============================================================================
# Step 6. ⑤ 외삽 거리별 성능 곡선 — 방향마다 그림 1장. 본문 표 후보(`main`)만 그린다
#         (42 케이스 x 전 방법을 한 그림에 두면 읽을 수 없다)
# =============================================================================
main = cs[cs.table_role == 'main']
for d, dlabel in [('up', 'upward (train low speed -> test high speed)'),
                  ('dn', 'downward (train high speed -> test low speed)')]:
    sub = main[main.direction == d]
    if not len(sub):
        print(f'[skip] 방향 {d}: table_role == "main" 인 방법이 없다')
        continue
    fig, axes = plt.subplots(1, len(CURVE_METRICS), figsize=(ev.PAGE_WIDTH, 2.6),
                             layout='constrained')
    for ax, (col, ylabel) in zip(axes, CURVE_METRICS):
        for method, g in sub.groupby('method'):
            color, marker, ls = style_of(method)
            m = g.groupby('extrap_steps')[col].agg(['mean', 'std']).reset_index()
            ax.errorbar(m.extrap_steps, m['mean'], yerr=m['std'], label=method,
                        color=color, marker=marker, linestyle=ls, linewidth=1.4,
                        markersize=4, capsize=2, elinewidth=0.8)
        ax.set_xticks(sorted(sub.extrap_steps.unique()))
        ax.set_ylabel(ylabel)
    fig.supxlabel(f'Extrapolation distance (speed levels) — {dlabel}', fontsize=ev.FONT_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=4, frameon=False)
    for ext in ['png', 'pdf']:
        p = f'{OUT_DIR}/_ladder_curve_{d}.{ext}'
        assert not os.path.exists(p), f'이미 그림 파일이 있다 (덮어쓰기 금지): {p}'
        fig.savefig(p, dpi=ev.DPI)
    plt.close(fig)
    print(f'[save] {OUT_DIR}/_ladder_curve_{d}.png / .pdf  (본문 표 후보 {sub.method.nunique()}종)')

# =============================================================================
# Step 7. 전 비율 지표가 [0, 1] 범위인지 검증 (복원식 오용·집계 실수 탐지)
# =============================================================================
RATIO = ('precision', 'recall', 'retention', 'contamination', 'f1', 'auroc', 'auprc')
bad = [c for c in cs.columns if any(t in c for t in RATIO)
       and pd.api.types.is_numeric_dtype(cs[c])
       and ((cs[c] < -1e-9) | (cs[c] > 1 + 1e-9)).any()]
assert not bad, f'[0,1] 범위를 벗어난 비율 지표: {bad}'
print('[Step 7] 비율 지표 범위 검증: 통과')

print(f'[done] 방법 {cs.method.nunique()}종, 케이스 {cs.groupby(["fold", "test_speed"]).ngroups}개, '
      f'행 {len(cs)}개 -> {OUT_DIR}')
