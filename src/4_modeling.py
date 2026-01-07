"""
🤖 LSTM 모델 학습 (제곱근 변환 버전)

변경사항:
- 역변환 로직 변경: y_pred ** 2 (제곱)
- transform_info.pkl 활용
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import joblib
import os

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 1. 데이터 로드
# ============================================
print("="*70)
print("🤖 LSTM 모델 학습 (제곱근 변환)")
print("="*70)

print(f"\n1️⃣ 데이터 로드")
print("-"*70)

X_train = np.load("data/X_train.npy")
X_val = np.load("data/X_val.npy")
X_test = np.load("data/X_test.npy")
y_train = np.load("data/y_train.npy")
y_val = np.load("data/y_val.npy")
y_test = np.load("data/y_test.npy")

print(f"✅ 데이터 로드 완료")
print(f"   Train: {X_train.shape}")
print(f"   Val:   {X_val.shape}")
print(f"   Test:  {X_test.shape}")

# 스케일러 및 변환 정보 로드
scaler = joblib.load("models/scaler.pkl")
transform_info = joblib.load("models/transform_info.pkl")

print(f"\n✅ 변환 정보 로드")
print(f"   방법: {transform_info['method']}")
print(f"   설명: {transform_info['description']}")

# ============================================
# 2. LSTM 모델 구성
# ============================================
print(f"\n2️⃣ LSTM 모델 구성")
print("-"*70)

model = keras.Sequential([
    # 첫 번째 LSTM 레이어
    layers.LSTM(
        64, 
        return_sequences=True,
        input_shape=(X_train.shape[1], X_train.shape[2])
    ),
    layers.Dropout(0.2),
    layers.BatchNormalization(),
    
    # 두 번째 LSTM 레이어
    layers.LSTM(32, return_sequences=False),
    layers.Dropout(0.2),
    layers.BatchNormalization(),
    
    # 출력 레이어
    layers.Dense(1)
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

print("모델 구조:")
model.summary()

# ============================================
# 3. 콜백 설정
# ============================================
print(f"\n3️⃣ 콜백 설정")
print("-"*70)

# EarlyStopping
early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

# ReduceLROnPlateau
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=7,
    min_lr=1e-6,
    verbose=1
)

# ModelCheckpoint
os.makedirs('models', exist_ok=True)
checkpoint = callbacks.ModelCheckpoint(
    'models/best_model_sqrt.keras',
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

print("✅ 콜백 설정 완료")
print("   - EarlyStopping (patience=15)")
print("   - ReduceLROnPlateau (factor=0.5, patience=7)")
print("   - ModelCheckpoint (val_loss 기준)")

# ============================================
# 4. 모델 학습
# ============================================
print(f"\n4️⃣ 모델 학습 시작")
print("-"*70)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1
)

print(f"\n✅ 학습 완료!")
print(f"   총 Epoch: {len(history.history['loss'])}")
print(f"   최종 Train Loss: {history.history['loss'][-1]:.6f}")
print(f"   최종 Val Loss: {history.history['val_loss'][-1]:.6f}")

# ============================================
# 5. 예측 및 역변환 ⭐ 핵심!
# ============================================
print(f"\n5️⃣ 예측 및 역변환")
print("-"*70)

# 예측 (스케일링된 제곱근 값)
y_pred_train_scaled = model.predict(X_train, verbose=0).flatten()
y_pred_val_scaled = model.predict(X_val, verbose=0).flatten()
y_pred_test_scaled = model.predict(X_test, verbose=0).flatten()

# 1단계: StandardScaler 역변환 (제곱근 스케일로 복원)
y_pred_train_sqrt = scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).flatten()
y_pred_val_sqrt = scaler.inverse_transform(y_pred_val_scaled.reshape(-1, 1)).flatten()
y_pred_test_sqrt = scaler.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).flatten()

y_train_sqrt = scaler.inverse_transform(y_train.reshape(-1, 1)).flatten()
y_val_sqrt = scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()
y_test_sqrt = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

# 2단계: 제곱근 역변환 (원본 스케일로 복원) ⭐
y_pred_train = y_pred_train_sqrt ** 2
y_pred_val = y_pred_val_sqrt ** 2
y_pred_test = y_pred_test_sqrt ** 2

y_train_original = y_train_sqrt ** 2
y_val_original = y_val_sqrt ** 2
y_test_original = y_test_sqrt ** 2

print("✅ 역변환 완료")
print(f"   방법: y_pred_sqrt ** 2")
print(f"   Test 예측 범위: {y_pred_test.min():,.0f} ~ {y_pred_test.max():,.0f}원")
print(f"   Test 실제 범위: {y_test_original.min():,.0f} ~ {y_test_original.max():,.0f}원")

# ============================================
# 6. 성능 평가
# ============================================
print(f"\n6️⃣ 성능 평가")
print("-"*70)

UNIT = 1e8  # 억원

def evaluate_model(y_true, y_pred, dataset_name):
    """모델 성능 평가"""
    mae = mean_absolute_error(y_true, y_pred) / UNIT
    rmse = np.sqrt(mean_squared_error(y_true, y_pred)) / UNIT
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    
    print(f"\n{dataset_name}:")
    print(f"   MAE:  {mae:>8.2f} 억원")
    print(f"   RMSE: {rmse:>8.2f} 억원")
    print(f"   R²:   {r2:>8.4f}")
    print(f"   MAPE: {mape:>8.2f} %")
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape
    }

# 평가
results_train = evaluate_model(y_train_original, y_pred_train, "📊 Train")
results_val = evaluate_model(y_val_original, y_pred_val, "📊 Validation")
results_test = evaluate_model(y_test_original, y_pred_test, "📊 Test")

# ============================================
# 7. 시각화
# ============================================
print(f"\n7️⃣ 시각화 생성")
print("-"*70)

os.makedirs('images', exist_ok=True)

# 7-1. 학습 곡선
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss
axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
axes[0].set_title('학습 곡선 (Loss) - 제곱근 변환', fontsize=14, weight='bold')
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].legend()
axes[0].grid(alpha=0.3)

# MAE
axes[1].plot(history.history['mae'], label='Train MAE', linewidth=2)
axes[1].plot(history.history['val_mae'], label='Val MAE', linewidth=2)
axes[1].set_title('학습 곡선 (MAE) - 제곱근 변환', fontsize=14, weight='bold')
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('MAE', fontsize=12)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/10_learning_curve_sqrt.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 학습 곡선 저장: images/10_learning_curve_sqrt.png")

# 7-2. Scatter Plot (예측 vs 실제)
fig, ax = plt.subplots(figsize=(10, 10))

ax.scatter(y_test_original / UNIT, y_pred_test / UNIT, 
           alpha=0.5, s=20, edgecolors='black', linewidth=0.5)
ax.plot([0, y_test_original.max() / UNIT], [0, y_test_original.max() / UNIT], 
        'r--', linewidth=2, label='Perfect Prediction')

ax.set_xlabel('실제 매출 (억원)', fontsize=12)
ax.set_ylabel('예측 매출 (억원)', fontsize=12)
ax.set_title(f'예측 vs 실제 (제곱근 변환)\nR² = {results_test["r2"]:.4f}, MAE = {results_test["mae"]:.2f}억', 
             fontsize=14, weight='bold')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/12_scatter_sqrt.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Scatter Plot 저장: images/12_scatter_sqrt.png")

# 7-3. 잔차 분석
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

residuals = (y_test_original - y_pred_test) / UNIT

# 잔차 분포
axes[0, 0].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2)
axes[0, 0].set_title('잔차 분포', fontsize=14, weight='bold')
axes[0, 0].set_xlabel('잔차 (억원)', fontsize=12)
axes[0, 0].set_ylabel('빈도', fontsize=12)
axes[0, 0].grid(alpha=0.3)

# 잔차 vs 예측값
axes[0, 1].scatter(y_pred_test / UNIT, residuals, alpha=0.5, s=20)
axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=2)
axes[0, 1].set_title('잔차 vs 예측값', fontsize=14, weight='bold')
axes[0, 1].set_xlabel('예측 매출 (억원)', fontsize=12)
axes[0, 1].set_ylabel('잔차 (억원)', fontsize=12)
axes[0, 1].grid(alpha=0.3)

# 잔차 vs 실제값
axes[1, 0].scatter(y_test_original / UNIT, residuals, alpha=0.5, s=20)
axes[1, 0].axhline(0, color='red', linestyle='--', linewidth=2)
axes[1, 0].set_title('잔차 vs 실제값', fontsize=14, weight='bold')
axes[1, 0].set_xlabel('실제 매출 (억원)', fontsize=12)
axes[1, 0].set_ylabel('잔차 (억원)', fontsize=12)
axes[1, 0].grid(alpha=0.3)

# Q-Q Plot
from scipy import stats as sp_stats
sp_stats.probplot(residuals, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('Q-Q Plot', fontsize=14, weight='bold')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/11_residual_sqrt.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 잔차 분석 저장: images/11_residual_sqrt.png")

# ============================================
# 8. 결과 저장
# ============================================
print(f"\n8️⃣ 결과 저장")
print("-"*70)

# 모델 저장
model.save('models/final_model_sqrt.keras')

# 예측값 저장
np.save('data/y_pred_train_sqrt.npy', y_pred_train)
np.save('data/y_pred_val_sqrt.npy', y_pred_val)
np.save('data/y_pred_test_sqrt.npy', y_pred_test)

# 결과 요약
results_summary = {
    'transform_method': 'sqrt',
    'train': results_train,
    'val': results_val,
    'test': results_test,
    'total_epochs': len(history.history['loss'])
}

import json
with open('report/model_results_sqrt.json', 'w', encoding='utf-8') as f:
    json.dump(results_summary, f, indent=2, ensure_ascii=False)

print("✅ 저장 완료")
print("   - 모델: models/final_model_sqrt.keras")
print("   - 예측값: data/y_pred_*_sqrt.npy")
print("   - 결과 요약: report/model_results_sqrt.json")

# ============================================
# 9. 최종 요약
# ============================================
print(f"\n{'='*70}")
print("🎉 학습 완료! (제곱근 변환)")
print(f"{'='*70}")

summary = f"""
📊 최종 성능 (Test)
   - MAE:  {results_test['mae']:.2f} 억원
   - RMSE: {results_test['rmse']:.2f} 억원
   - R²:   {results_test['r2']:.4f}
   - MAPE: {results_test['mape']:.2f} %

🔄 변환 방법
   - 전처리: sqrt(매출)
   - 학습: LSTM
   - 예측: 스케일링된 sqrt 값
   - 역변환: y_pred ** 2

📂 생성된 파일
   - models/final_model_sqrt.keras
   - images/10_learning_curve_sqrt.png
   - images/11_residual_sqrt.png
   - images/12_scatter_sqrt.png
   - report/model_results_sqrt.json

💡 로그 변환 대비 성능
   - 로그 MAE: 13.35억
   - 제곱근 MAE: {results_test['mae']:.2f}억
   - 개선: {((13.35 - results_test['mae']) / 13.35 * 100):.1f}%
"""

print(summary)

with open('report/training_summary_sqrt.txt', 'w', encoding='utf-8') as f:
    f.write(summary)

print(f"\n✅ 요약 저장: report/training_summary_sqrt.txt")
print(f"\n🎊 모든 작업 완료!")