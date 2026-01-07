"""
🔄 전처리 코드 (제곱근 변환 버전)

변경사항:
- 기존: 로그 변환 사용
- 변경: 제곱근(sqrt) 변환 사용
- 이유: 실험 결과 MAE 12.97억으로 최고 성능
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import joblib
import os

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 1. 데이터 로드
# ============================================
print("="*70)
print("⚙️ 데이터 전처리 (제곱근 변환)")
print("="*70)

df = pd.read_csv("data/raw_sales_data.csv")

print(f"\n1️⃣ 원본 데이터")
print("-"*70)
print(f"전체 행 수: {len(df):,}")
print(f"컬럼 수: {len(df.columns)}")

# ============================================
# 2. 타겟 변수 선택
# ============================================
print(f"\n2️⃣ 타겟 변수 설정")
print("-"*70)

TARGET_COL = 'THSMON_SELNG_AMT'  # 당월 매출 금액
print(f"타겟: {TARGET_COL} (당월 매출 금액)")

# 숫자형 변환
df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors='coerce')
df['STDR_YYQU_CD'] = pd.to_numeric(df['STDR_YYQU_CD'], errors='coerce')

# ============================================
# 3. 결측치 처리
# ============================================
print(f"\n3️⃣ 결측치 처리")
print("-"*70)

print(f"처리 전 결측치: {df[TARGET_COL].isnull().sum():,}개")

# 결측치 제거 (매출 0원 포함)
df = df[df[TARGET_COL].notna()]
df = df[df[TARGET_COL] > 0]

print(f"처리 후 행 수: {len(df):,}개")

# ============================================
# 4. 이상치 처리 (Winsorization)
# ============================================
print(f"\n4️⃣ 이상치 처리 (Winsorization)")
print("-"*70)

def winsorize(series, lower=0.01, upper=0.99):
    """상위/하위 1% 값을 경계값으로 대체"""
    lower_val = series.quantile(lower)
    upper_val = series.quantile(upper)
    return series.clip(lower=lower_val, upper=upper_val)

before = df[TARGET_COL].copy()
df[TARGET_COL] = winsorize(df[TARGET_COL])
changed = (before != df[TARGET_COL]).sum()

print(f"조정된 값: {changed:,}개")
print(f"처리 전 범위: {before.min():,.0f} ~ {before.max():,.0f}원")
print(f"처리 후 범위: {df[TARGET_COL].min():,.0f} ~ {df[TARGET_COL].max():,.0f}원")

# ============================================
# 5. 제곱근 변환 ⭐ 핵심 변경!
# ============================================
print(f"\n5️⃣ 제곱근 변환 적용")
print("-"*70)

# 원본 저장 (나중에 역변환용)
df['ORIGINAL_SALES'] = df[TARGET_COL].copy()

# 제곱근 변환
df[TARGET_COL] = np.sqrt(df[TARGET_COL])

print(f"✅ 제곱근 변환 완료")
print(f"   원본 범위: {df['ORIGINAL_SALES'].min():,.0f} ~ {df['ORIGINAL_SALES'].max():,.0f}원")
print(f"   변환 후 범위: {df[TARGET_COL].min():,.2f} ~ {df[TARGET_COL].max():,.2f}")

# ============================================
# 6. 자치구+업종별 그룹 생성
# ============================================
print(f"\n6️⃣ 자치구+업종 그룹 생성")
print("-"*70)

# 고유 ID 생성
df['GROUP_ID'] = df['SIGNGU_CD_NM'] + '_' + df['SVC_INDUTY_CD_NM']

print(f"총 그룹 수: {df['GROUP_ID'].nunique():,}개")
print(f"자치구 × 업종 조합")

# 그룹별 데이터 개수 확인
group_counts = df.groupby('GROUP_ID').size()
print(f"\n그룹별 데이터 개수 분포:")
print(f"  평균: {group_counts.mean():.1f}개")
print(f"  최소: {group_counts.min()}개")
print(f"  최대: {group_counts.max()}개")

# ============================================
# 7. 시퀀스 데이터 생성
# ============================================
SEQ_LEN = 8  # 과거 8분기 사용

print(f"\n7️⃣ 시퀀스 데이터 생성")
print("-"*70)
print(f"시퀀스 길이: {SEQ_LEN}분기")

def make_sequences(df, target_col, seq_len=8):
    """자치구+업종별로 시퀀스 생성"""
    X_list, y_list, group_list = [], [], []
    
    for group_id, g in df.groupby('GROUP_ID'):
        g = g.sort_values('STDR_YYQU_CD')
        values = g[target_col].values
        
        # 시퀀스 길이보다 짧으면 스킵
        if len(values) <= seq_len:
            continue
        
        # 슬라이딩 윈도우
        for i in range(len(values) - seq_len):
            X_list.append(values[i:i+seq_len])
            y_list.append(values[i+seq_len])
            group_list.append(group_id)
    
    return np.array(X_list), np.array(y_list), np.array(group_list)

X_raw, y_raw, group_ids = make_sequences(df, TARGET_COL, SEQ_LEN)

print(f"생성된 시퀀스:")
print(f"  X shape: {X_raw.shape} (samples, timesteps)")
print(f"  y shape: {y_raw.shape} (samples,)")
print(f"  그룹 수: {len(np.unique(group_ids)):,}개")

# ============================================
# 8. 스케일링
# ============================================
print(f"\n8️⃣ 스케일링 (StandardScaler)")
print("-"*70)

scaler = StandardScaler()

# X 스케일링 (2D로 변환 → 스케일링 → 다시 원래 shape)
X_2d = X_raw.reshape(-1, 1)
X_scaled_2d = scaler.fit_transform(X_2d)
X_scaled = X_scaled_2d.reshape(X_raw.shape)

# y 스케일링
y_scaled = scaler.transform(y_raw.reshape(-1, 1)).flatten()

print(f"스케일링 완료:")
print(f"  평균: {X_scaled.mean():.6f} (≈ 0)")
print(f"  표준편차: {X_scaled.std():.6f} (≈ 1)")

# ⚠️ 중요: 역변환 정보 저장
transform_info = {
    'method': 'sqrt',
    'description': '제곱근 변환 사용 (y_original = y_transformed ** 2)'
}
joblib.dump(transform_info, "models/transform_info.pkl")
print(f"\n✅ 변환 정보 저장: models/transform_info.pkl")

# ============================================
# 9. LSTM 입력 형태로 변환
# ============================================
print(f"\n9️⃣ LSTM 입력 형태 변환")
print("-"*70)

# (samples, timesteps, features) 형태로 변환
X = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
y = y_scaled

print(f"LSTM 입력:")
print(f"  X shape: {X.shape} (samples, timesteps, features)")
print(f"  y shape: {y.shape} (samples,)")

# ============================================
# 10. Train/Val/Test 분리
# ============================================
print(f"\n🔟 데이터 분할")
print("-"*70)

from sklearn.model_selection import train_test_split

# 1차: Train+Val vs Test (80:20)
X_train_val, X_test, y_train_val, y_test, group_train_val, group_test = train_test_split(
    X, y, group_ids, test_size=0.2, shuffle=False, random_state=42
)

# 2차: Train vs Val (80:20)
X_train, X_val, y_train, y_val, group_train, group_val = train_test_split(
    X_train_val, y_train_val, group_train_val, test_size=0.2, shuffle=False, random_state=42
)

print(f"Train: {X_train.shape[0]:,}개 ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Val:   {X_val.shape[0]:,}개 ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"Test:  {X_test.shape[0]:,}개 ({X_test.shape[0]/len(X)*100:.1f}%)")

# ============================================
# 11. 시각화: 변환 전후 비교
# ============================================
print(f"\n1️⃣1️⃣ 변환 시각화")
print("-"*70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 원본 분포
axes[0, 0].hist(df['ORIGINAL_SALES'] / 1e8, bins=50, alpha=0.7, edgecolor='black')
axes[0, 0].set_title('원본 매출 분포', fontsize=14, weight='bold')
axes[0, 0].set_xlabel('매출 금액 (억원)', fontsize=12)
axes[0, 0].set_ylabel('빈도', fontsize=12)
axes[0, 0].grid(alpha=0.3)

# 제곱근 변환 후
sqrt_values = df[TARGET_COL].values
axes[0, 1].hist(sqrt_values, bins=50, alpha=0.7, edgecolor='black', color='orange')
axes[0, 1].set_title('제곱근 변환 후', fontsize=14, weight='bold')
axes[0, 1].set_xlabel('sqrt(매출)', fontsize=12)
axes[0, 1].set_ylabel('빈도', fontsize=12)
axes[0, 1].grid(alpha=0.3)

# 스케일링 전 (제곱근)
axes[1, 0].hist(X_raw.flatten(), bins=50, alpha=0.7, edgecolor='black', color='green')
axes[1, 0].set_title('스케일링 전 (제곱근)', fontsize=14, weight='bold')
axes[1, 0].set_xlabel('sqrt(매출)', fontsize=12)
axes[1, 0].set_ylabel('빈도', fontsize=12)
axes[1, 0].grid(alpha=0.3)

# 스케일링 후 (StandardScaler)
axes[1, 1].hist(X_scaled.flatten(), bins=50, alpha=0.7, edgecolor='black', color='purple')
axes[1, 1].set_title('스케일링 후 (StandardScaler)', fontsize=14, weight='bold')
axes[1, 1].set_xlabel('Scaled Value', fontsize=12)
axes[1, 1].set_ylabel('빈도', fontsize=12)
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
os.makedirs('images', exist_ok=True)
plt.savefig('images/08_scaling_sqrt.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 시각화 저장: images/08_scaling_sqrt.png")

# ============================================
# 12. 저장
# ============================================
print(f"\n1️⃣2️⃣ 데이터 저장")
print("-"*70)

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# NumPy 배열 저장
np.save("data/X_train.npy", X_train)
np.save("data/X_val.npy", X_val)
np.save("data/X_test.npy", X_test)
np.save("data/y_train.npy", y_train)
np.save("data/y_val.npy", y_val)
np.save("data/y_test.npy", y_test)

# 그룹 ID 저장 (추후 분석용)
np.save("data/group_train.npy", group_train)
np.save("data/group_val.npy", group_val)
np.save("data/group_test.npy", group_test)

# 스케일러 저장
joblib.dump(scaler, "models/scaler.pkl")

# 처리된 DataFrame 저장
df.to_csv("data/processed_data.csv", index=False, encoding='utf-8-sig')

print("저장 완료:")
print("  - 학습 데이터: data/X_train.npy, y_train.npy")
print("  - 검증 데이터: data/X_val.npy, y_val.npy")
print("  - 테스트 데이터: data/X_test.npy, y_test.npy")
print("  - 스케일러: models/scaler.pkl")
print("  - 변환 정보: models/transform_info.pkl ⭐")
print("  - 처리된 CSV: data/processed_data.csv")

# ============================================
# 13. 요약
# ============================================
print(f"\n{'='*70}")
print("📊 전처리 요약 (제곱근 변환)")
print(f"{'='*70}")

summary = f"""
1. 원본 데이터
   - 행 수: {len(pd.read_csv('data/raw_sales_data.csv')):,}개
   
2. 결측치/이상치 제거 후
   - 행 수: {len(df):,}개
   
3. 제곱근 변환 ⭐
   - 방법: sqrt(매출)
   - 이유: 실험 결과 MAE 12.97억으로 최고 성능
   - 원본 범위: {df['ORIGINAL_SALES'].min():,.0f} ~ {df['ORIGINAL_SALES'].max():,.0f}원
   - 변환 후 범위: {df[TARGET_COL].min():.2f} ~ {df[TARGET_COL].max():.2f}
   
4. 시퀀스 생성
   - 시퀀스 길이: {SEQ_LEN}분기
   - 생성된 시퀀스: {len(X):,}개
   - 그룹 수: {len(np.unique(group_ids)):,}개
   
5. 데이터 분할
   - Train: {len(X_train):,}개 ({len(X_train)/len(X)*100:.1f}%)
   - Val:   {len(X_val):,}개 ({len(X_val)/len(X)*100:.1f}%)
   - Test:  {len(X_test):,}개 ({len(X_test)/len(X)*100:.1f}%)
   
6. 스케일링
   - 방법: StandardScaler (제곱근 변환 후 적용)
   - 평균: {X_scaled.mean():.6f}
   - 표준편차: {X_scaled.std():.6f}
   
⚠️ 역변환 방법
   - 예측값 (스케일링된 sqrt): y_pred_scaled
   - StandardScaler 역변환: y_pred_sqrt = scaler.inverse_transform(y_pred_scaled)
   - 제곱근 역변환: y_pred_original = y_pred_sqrt ** 2
"""

print(summary)

os.makedirs('report', exist_ok=True)
with open('report/preprocessing_summary_sqrt.txt', 'w', encoding='utf-8') as f:
    f.write(summary)

print(f"\n✅ 전처리 완료!")
print(f"   - 데이터 저장: data/ 폴더")
print(f"   - 스케일러 저장: models/scaler.pkl")
print(f"   - 변환 정보 저장: models/transform_info.pkl ⭐")
print(f"   - 요약 저장: report/preprocessing_summary_sqrt.txt")
print(f"\n💡 다음 단계: python 4_model_training_sqrt.py")