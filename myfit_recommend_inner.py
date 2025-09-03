import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ===== 0) 파라미터 =====
TOPK = 50                 # 각 기준상품 당 저장할 이웃 수
CREATED_BY = 1            # 배치 실행자(시스템 계정 ID 등)

# ===== 1) CSV 로드 =====
# products.csv: PRODUCT_ID, CATEGORY_ID, BH_TYPE, PRODUCT_NAME, BRAND_NAME, STOCK, PRICE, DISCOUNT_RATE ...
products = pd.read_csv('products.csv')
pe = pd.read_csv('product_effects.csv')            # PRODUCT_ID, EFFECT_ID
compat = pd.read_csv('product_skin_compat.csv')    # PRODUCT_ID, SKIN_TYPE, COMPAT  (스킨 0~5만)

# sanity check
required_cols = {'PRODUCT_ID','CATEGORY_ID','BH_TYPE'}
missing = required_cols - set(products.columns)
if missing:
    raise ValueError(f"products.csv 누락 컬럼: {missing}. 반드시 포함하세요: {sorted(required_cols)}")

# ===== 2) 효과 one-hot 벡터 =====
# 제품-효과 pivot (없으면 0)
if pe.empty:
    # 효과 데이터가 하나도 없을 때 대비
    effect_pivot = pd.DataFrame(index=products['PRODUCT_ID'].unique())
else:
    effect_pivot = (
        pe.assign(val=1)
          .pivot_table(index='PRODUCT_ID', columns='EFFECT_ID', values='val', fill_value=0)
          .sort_index()
    )

# 제품 목록과 정렬 동기화 (효과 없는 제품도 0 벡터로 채움)
all_pids = products['PRODUCT_ID'].tolist()
effect_pivot = effect_pivot.reindex(all_pids, fill_value=0)

# 행렬
X = effect_pivot.values.astype(np.float32)

# ===== 3) 전제품 글로벌 코사인 유사도 & Top-K (BH_TYPE 동일한 쌍만 저장) =====
sim = cosine_similarity(X)
rows = []
snapshot_at = pd.Timestamp.now()

# 빠른 룩업용 맵
pid_to_cat = dict(zip(products['PRODUCT_ID'], products['CATEGORY_ID']))
pid_to_bt  = dict(zip(products['PRODUCT_ID'], products['BH_TYPE']))

for i, base_pid in enumerate(all_pids):
    base_bt = pid_to_bt.get(base_pid, None)

    sim_i = sim[i].copy()
    sim_i[i] = -1.0  # 자기 자신 제외

    # 일단 상위 후보 인덱스 뽑기
    # (이 단계에서는 BH_TYPE을 고려하지 않고 넉넉히 뽑은 뒤, 아래에서 필터링)
    # TOPK보다 조금 더 넉넉히 뽑고 싶은 경우 3*TOPK 같은 팩터를 써도 좋음
    k = min(TOPK * 3, len(all_pids) - 1)
    top_idx = np.argpartition(sim_i, -k)[-k:]
    top_idx = top_idx[np.argsort(-sim_i[top_idx])]

    rank = 0
    for j in top_idx:
        neighbor_pid = all_pids[j]
        # ★ BH_TYPE 동일한 쌍만 허용
        if base_bt is not None and pid_to_bt.get(neighbor_pid, None) != base_bt:
            continue

        # 랭크 증가 및 기록
        rank += 1
        rows.append({
            'BASE_PRODUCT_ID'   : base_pid,
            'NEIGHBOR_PRODUCT_ID': neighbor_pid,
            'CATEGORY_ID'       : int(pid_to_cat.get(neighbor_pid, -1)),  # 후보 카테고리
            'SIM_OVERALL'       : float(sim_i[j]),
            'RANK_ORDER'        : rank,
            'SNAPSHOT_AT'       : snapshot_at,
            'CREATED_AT'        : snapshot_at,
            'CREATED_BY'        : CREATED_BY
        })

        # 최종 저장 개수 TOPK 충족 시 중단
        if rank >= TOPK:
            break

# ===== 4) CSV로 저장 (DB 적재용) =====
result = pd.DataFrame(rows)
# 타임스탬프 문자열화
for col in ('SNAPSHOT_AT','CREATED_AT'):
    if col in result.columns:
        result[col] = result[col].astype(str)

result.to_csv('recommend_result.csv', index=False)

print("Rows:", len(result))
print(result.head(5))