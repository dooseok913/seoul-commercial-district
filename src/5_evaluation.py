"""
📊 모델 평가 (제곱근 변환 버전)

변경사항:
- 역변환: y_pred ** 2 (제곱)
- transform_info.pkl 로드
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
import joblib
import os

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 1. 모델 및 데이터 로드
# ============================================
print("="*70)
print("📊 모델 평가 (제곱근 변환)")
print("="*70)

print(f"\n1️⃣ 모델 및 데이터 로드")
print("-"*70)

# 모델 로드
model = keras.models.load_model('models/final_model_sqrt.keras')
print("✅ 모델 로드: models/final_model_sqrt.keras")

# 스케일러 및 변환 정보 로드
scaler = joblib.load('models/scaler.pkl')
transform_info = joblib.load('models/transform_info.pkl')
print(f"✅ 변환 방법: {transform_info['method']}")

# 데이터 로드
X_test = np.load('data/X_test.npy')
y_test = np.load('data/y_test.npy')
print(f"✅ 테스트 데이터: {X_test.shape}")

# ============================================
# 2. 예측 및 역변환
# ============================================
print(f"\n2️⃣ 예측 및 역변환")
print("-"*70)

# 예측 (스케일링된 제곱근 값)
y_pred_scaled = model.predict(X_test, verbose=0).flatten()

# 1단계: StandardScaler 역변환
y_pred_sqrt = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_test_sqrt = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

# 2단계: 제곱근 역변환 ⭐
y_pred = y_pred_sqrt ** 2
y_test_original = y_test_sqrt ** 2

print(f"✅ 역변환 완료")
print(f"   방법: y_pred_sqrt ** 2")
print(f"   예측 범위: {y_pred.min():,.0f} ~ {y_pred.max():,.0f}원")
print(f"   실제 범위: {y_test_original.min():,.0f} ~ {y_test_original.max():,.0f}원")

# ============================================
# 3. 전체 성능 평가
# ============================================
print(f"\n3️⃣ 전체 성능 평가")
print("-"*70)

UNIT = 1e8

mae = mean_absolute_error(y_test_original, y_pred) / UNIT
rmse = np.sqrt(mean_squared_error(y_test_original, y_pred)) / UNIT
r2 = r2_score(y_test_original, y_pred)
mape = np.mean(np.abs((y_test_original - y_pred) / (y_test_original + 1e-10))) * 100

print(f"MAE:  {mae:>8.2f} 억원")
print(f"RMSE: {rmse:>8.2f} 억원")
print(f"R²:   {r2:>8.4f}")
print(f"MAPE: {mape:>8.2f} %")

# ============================================
# 4. 구간별 성능 평가
# ============================================
print(f"\n4️⃣ 구간별 성능 평가")
print("-"*70)

# 구간 정의
high_mask = y_test_original >= 1000e8
mid_mask = (y_test_original >= 100e8) & (y_test_original < 1000e8)
low_mask = y_test_original < 100e8

# 구간별 MAE
mae_high = mean_absolute_error(y_test_original[high_mask], y_pred[high_mask]) / UNIT if high_mask.sum() > 0 else 0
mae_mid = mean_absolute_error(y_test_original[mid_mask], y_pred[mid_mask]) / UNIT if mid_mask.sum() > 0 else 0
mae_low = mean_absolute_error(y_test_original[low_mask], y_pred[low_mask]) / UNIT if low_mask.sum() > 0 else 0

print(f"{'구간':<20} {'샘플 수':<10} {'MAE (억원)':<15} {'비율 (%)'}")
print("-"*70)
print(f"{'고매출(1000억+)':<20} {high_mask.sum():<10} {mae_high:>10.2f} {high_mask.sum()/len(y_test)*100:>10.1f}")
print(f"{'중매출(100~1000)':<20} {mid_mask.sum():<10} {mae_mid:>10.2f} {mid_mask.sum()/len(y_test)*100:>10.1f}")
print(f"{'저매출(100억-)':<20} {low_mask.sum():<10} {mae_low:>10.2f} {low_mask.sum()/len(y_test)*100:>10.1f}")

# ============================================
# 5. 오차율 분석
# ============================================
print(f"\n5️⃣ 오차율 분석")
print("-"*70)

error_rate = np.abs((y_test_original - y_pred) / (y_test_original + 1e-10)) * 100

# 오차율 구간별 분포
bins = [0, 10, 20, 30, 50, 100, np.inf]
labels = ['0-10%', '10-20%', '20-30%', '30-50%', '50-100%', '100%+']

error_dist = pd.cut(error_rate, bins=bins, labels=labels).value_counts()

print(f"{'오차율 구간':<15} {'샘플 수':<10} {'비율'}")
print("-"*70)
for label in labels:
    count = error_dist.get(label, 0)
    pct = count / len(error_rate) * 100
    print(f"{label:<15} {count:<10} {pct:>6.1f}%")

# ============================================
# 6. 실패 케이스 분석
# ============================================
print(f"\n6️⃣ 실패 케이스 분석 (오차율 상위 10)")
print("-"*70)

# 오차율 상위 10개
failure_indices = np.argsort(error_rate)[-10:][::-1]

print(f"{'순위':<5} {'실제 매출':<15} {'예측 매출':<15} {'오차':<15} {'오차율'}")
print("-"*70)

for rank, idx in enumerate(failure_indices, 1):
    actual = y_test_original[idx] / UNIT
    pred = y_pred[idx] / UNIT
    error = abs(actual - pred)
    error_pct = error_rate[idx]
    
    print(f"{rank:<5} {actual:>10.2f}억 {pred:>10.2f}억 {error:>10.2f}억 {error_pct:>10.1f}%")

# ============================================
# 7. 시각화
# ============================================
print(f"\n7️⃣ 시각화 생성")
print("-"*70)

os.makedirs('images/evaluation', exist_ok=True)

# 7-1. 오차율 분포
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(error_rate, bins=50, alpha=0.7, edgecolor='black')
ax.axvline(20, color='red', linestyle='--', linewidth=2, label='20% 기준')
ax.set_title('오차율 분포', fontsize=14, weight='bold')
ax.set_xlabel('오차율 (%)', fontsize=12)
ax.set_ylabel('빈도', fontsize=12)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/evaluation/error_rate_dist.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 오차율 분포: images/evaluation/error_rate_dist.png")

# 7-2. 구간별 성능 비교
fig, ax = plt.subplots(figsize=(10, 6))

segments = ['고매출\n(1000억+)', '중매출\n(100~1000)', '저매출\n(100억-)']
maes = [mae_high, mae_mid, mae_low]
counts = [high_mask.sum(), mid_mask.sum(), low_mask.sum()]

colors = ['#e74c3c', '#f39c12', '#3498db']
bars = ax.bar(segments, maes, color=colors, alpha=0.7, edgecolor='black')

# 샘플 수 표시
for bar, count in zip(bars, counts):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height,
            f'{count:,}개\n{height:.2f}억',
            ha='center', va='bottom', fontsize=11, weight='bold')

ax.set_title('구간별 MAE 비교', fontsize=14, weight='bold')
ax.set_ylabel('MAE (억원)', fontsize=12)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('images/evaluation/segment_mae.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 구간별 MAE: images/evaluation/segment_mae.png")

# 7-3. Scatter Plot (예측 vs 실제)
fig, ax = plt.subplots(figsize=(10, 10))

# 구간별 색상
colors_map = np.where(high_mask, '#e74c3c',
                      np.where(mid_mask, '#f39c12', '#3498db'))

ax.scatter(y_test_original / UNIT, y_pred / UNIT,
           alpha=0.5, s=30, c=colors_map, edgecolors='black', linewidth=0.5)

# Perfect prediction line
max_val = y_test_original.max() / UNIT
ax.plot([0, max_val], [0, max_val], 'k--', linewidth=2, label='Perfect Prediction')

ax.set_xlabel('실제 매출 (억원)', fontsize=12)
ax.set_ylabel('예측 매출 (억원)', fontsize=12)
ax.set_title(f'예측 vs 실제 (제곱근 변환)\nR² = {r2:.4f}, MAE = {mae:.2f}억',
             fontsize=14, weight='bold')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/evaluation/scatter_detailed.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Scatter Plot: images/evaluation/scatter_detailed.png")

# ============================================
# 8. 결과 저장
# ============================================
print(f"\n8️⃣ 결과 저장")
print("-"*70)

results = {
    'overall': {
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
        'mape': float(mape)
    },
    'by_segment': {
        'high': {
            'mae': float(mae_high),
            'count': int(high_mask.sum()),
            'ratio': float(high_mask.sum() / len(y_test) * 100)
        },
        'mid': {
            'mae': float(mae_mid),
            'count': int(mid_mask.sum()),
            'ratio': float(mid_mask.sum() / len(y_test) * 100)
        },
        'low': {
            'mae': float(mae_low),
            'count': int(low_mask.sum()),
            'ratio': float(low_mask.sum() / len(y_test) * 100)
        }
    },
    'error_rate': {
        '0-10%': int(error_dist.get('0-10%', 0)),
        '10-20%': int(error_dist.get('10-20%', 0)),
        '20-30%': int(error_dist.get('20-30%', 0)),
        '30-50%': int(error_dist.get('30-50%', 0)),
        '50-100%': int(error_dist.get('50-100%', 0)),
        '100%+': int(error_dist.get('100%+', 0))
    }
}

import json
os.makedirs('report', exist_ok=True)
with open('report/evaluation_results_sqrt.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("✅ 결과 저장: report/evaluation_results_sqrt.json")

# ============================================
# 9. 요약
# ============================================
print(f"\n{'='*70}")
print("📊 평가 완료 (제곱근 변환)")
print(f"{'='*70}")

summary = f"""
📊 전체 성능
   - MAE:  {mae:.2f} 억원
   - RMSE: {rmse:.2f} 억원
   - R²:   {r2:.4f}
   - MAPE: {mape:.2f} %

📊 구간별 MAE
   - 고매출(1000억+): {mae_high:.2f}억 ({high_mask.sum():,}개, {high_mask.sum()/len(y_test)*100:.1f}%)
   - 중매출(100~1000): {mae_mid:.2f}억 ({mid_mask.sum():,}개, {mid_mask.sum()/len(y_test)*100:.1f}%)
   - 저매출(100억-):   {mae_low:.2f}억 ({low_mask.sum():,}개, {low_mask.sum()/len(y_test)*100:.1f}%)

📊 오차율 분포
   - 10% 이내: {error_dist.get('0-10%', 0):,}개 ({error_dist.get('0-10%', 0)/len(error_rate)*100:.1f}%)
   - 20% 이내: {(error_dist.get('0-10%', 0) + error_dist.get('10-20%', 0)):,}개 ({(error_dist.get('0-10%', 0) + error_dist.get('10-20%', 0))/len(error_rate)*100:.1f}%)
   - 30% 이내: {(error_dist.get('0-10%', 0) + error_dist.get('10-20%', 0) + error_dist.get('20-30%', 0)):,}개 ({(error_dist.get('0-10%', 0) + error_dist.get('10-20%', 0) + error_dist.get('20-30%', 0))/len(error_rate)*100:.1f}%)

🎯 핵심 인사이트
   - 전체 샘플의 {(error_dist.get('0-10%', 0) + error_dist.get('10-20%', 0))/len(error_rate)*100:.1f}%가 20% 이내 오차
   - 저매출 구간이 {low_mask.sum()/len(y_test)*100:.1f}%로 가장 많음
   - 고매출 구간 MAE가 {mae_high:.2f}억으로 높지만, 비율로는 약 {mae_high/(y_test_original[high_mask].mean()/UNIT)*100:.1f}%로 양호
"""

print(summary)

with open('report/evaluation_summary_sqrt.txt', 'w', encoding='utf-8') as f:
    f.write(summary)

print(f"\n✅ 요약 저장: report/evaluation_summary_sqrt.txt")
print(f"\n🎉 평가 완료!")