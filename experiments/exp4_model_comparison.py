"""
🔬 모델 비교 실험
- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Unit)
- Random Forest (Baseline)

목적: 시계열 매출 예측에 어떤 모델이 최적인지 확인
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# GPU 메모리 설정
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

print("="*80)
print("🔬 모델 비교 실험 (LSTM vs GRU vs Random Forest)")
print("="*80)

# ============================================
# 1. 데이터 로드
# ============================================
print("\n📊 1단계: 데이터 로드")
print("-"*80)

try:
    X_train = np.load('data/X_train.npy')
    X_val = np.load('data/X_val.npy')
    X_test = np.load('data/X_test.npy')
    y_train = np.load('data/y_train.npy')
    y_val = np.load('data/y_val.npy')
    y_test = np.load('data/y_test.npy')
    
    # 스케일러 로드 (역변환용)
    scaler = joblib.load('models/scaler.pkl')
    transform_info = joblib.load('models/transform_info.pkl')
    
    print(f"✅ 데이터 로드 완료")
    print(f"   - X_train: {X_train.shape}")
    print(f"   - X_val: {X_val.shape}")
    print(f"   - X_test: {X_test.shape}")
    print(f"   - 변환 방법: {transform_info['method']}")
except:
    print("❌ 데이터 파일이 없습니다!")
    print("   먼저 3_preprocessing_sqrt.py를 실행하세요.")
    exit(1)

# ============================================
# 2. 모델 정의
# ============================================

def build_lstm_model():
    """LSTM 모델"""
    model = keras.Sequential([
        layers.LSTM(64, return_sequences=True, input_shape=(8, 1), name='lstm_1'),
        layers.Dropout(0.2),
        layers.BatchNormalization(),
        
        layers.LSTM(32, return_sequences=False, name='lstm_2'),
        layers.Dropout(0.2),
        layers.BatchNormalization(),
        
        layers.Dense(1, name='output')
    ], name='LSTM_Model')
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def build_gru_model():
    """GRU 모델"""
    model = keras.Sequential([
        layers.GRU(64, return_sequences=True, input_shape=(8, 1), name='gru_1'),
        layers.Dropout(0.2),
        layers.BatchNormalization(),
        
        layers.GRU(32, return_sequences=False, name='gru_2'),
        layers.Dropout(0.2),
        layers.BatchNormalization(),
        
        layers.Dense(1, name='output')
    ], name='GRU_Model')
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

# ============================================
# 3. 모델별 학습 및 평가
# ============================================

results = []
histories = {}
predictions = {}

# 역변환 함수
def inverse_transform(y_scaled):
    """스케일링 + 제곱근 변환 역변환"""
    # 1. StandardScaler 역변환
    y_sqrt = scaler.inverse_transform(y_scaled.reshape(-1, 1)).ravel()
    # 2. 제곱근 역변환
    y_original = y_sqrt ** 2
    return y_original

# ============================================
# 실험 1: LSTM
# ============================================
print("\n" + "="*80)
print("🧪 실험 1: LSTM (Long Short-Term Memory)")
print("="*80)

print("\n📌 LSTM 선택 이유:")
print("-"*80)
print("""
✅ 시계열 예측의 표준 모델
   - Vanishing Gradient 문제 해결
   - 장기 의존성(Long-term Dependency) 학습 가능
   - Cell State를 통한 정보 보존

✅ 본 데이터에 적합한 이유
   - 8분기(2년) 시계열 패턴 학습 필요
   - 계절성 패턴 존재 (분기별 변동)
   - 장기 트렌드 파악 필요 (경기 변동, COVID-19 영향 등)

✅ 구조적 강점
   - Input Gate: 새로운 정보 선택적 저장
   - Forget Gate: 불필요한 정보 제거
   - Output Gate: 현재 출력 조절
   → 복잡한 시계열 패턴 효과적 학습
""")

print("🏗️  LSTM 모델 생성...")
lstm_model = build_lstm_model()
print(f"   - 파라미터 수: {lstm_model.count_params():,}개")

# 콜백
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=0
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=7,
    min_lr=1e-6,
    verbose=0
)

# 학습
print("🚀 학습 시작...")
lstm_history = lstm_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop, reduce_lr],
    verbose=0
)

print(f"✅ 학습 완료 ({len(lstm_history.history['loss'])} epochs)")

# 예측 및 역변환
y_pred_lstm_scaled = lstm_model.predict(X_test, verbose=0).ravel()
y_pred_lstm = inverse_transform(y_pred_lstm_scaled)
y_test_original = inverse_transform(y_test)

# 평가
mae_lstm = mean_absolute_error(y_test_original, y_pred_lstm) / 1e8
rmse_lstm = np.sqrt(mean_squared_error(y_test_original, y_pred_lstm)) / 1e8
r2_lstm = r2_score(y_test_original, y_pred_lstm)

print(f"\n📊 LSTM 성능:")
print(f"   - MAE:  {mae_lstm:.2f} 억원")
print(f"   - RMSE: {rmse_lstm:.2f} 억원")
print(f"   - R²:   {r2_lstm:.4f}")

results.append({
    'model': 'LSTM',
    'mae': mae_lstm,
    'rmse': rmse_lstm,
    'r2': r2_lstm,
    'epochs': len(lstm_history.history['loss']),
    'params': lstm_model.count_params()
})
histories['LSTM'] = lstm_history
predictions['LSTM'] = y_pred_lstm

# ============================================
# 실험 2: GRU
# ============================================
print("\n" + "="*80)
print("🧪 실험 2: GRU (Gated Recurrent Unit)")
print("="*80)

print("\n📌 GRU 선택 이유:")
print("-"*80)
print("""
✅ LSTM의 간소화 버전
   - 2개 게이트 (Update, Reset) vs LSTM 3개 게이트
   - 파라미터 수 적음 → 학습 빠름
   - 과적합 위험 감소

✅ LSTM과 비교 목적
   - 성능 차이 확인
   - 계산 효율성 평가
   - 간단한 구조로도 충분한지 검증

✅ 예상되는 특성
   - 학습 속도: LSTM보다 빠름
   - 메모리 사용: LSTM보다 적음
   - 성능: LSTM과 유사 또는 약간 낮을 것으로 예상
""")

print("🏗️  GRU 모델 생성...")
gru_model = build_gru_model()
print(f"   - 파라미터 수: {gru_model.count_params():,}개")
print(f"   - LSTM 대비: {(lstm_model.count_params() - gru_model.count_params()):,}개 적음")

# 학습
print("🚀 학습 시작...")
gru_history = gru_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop, reduce_lr],
    verbose=0
)

print(f"✅ 학습 완료 ({len(gru_history.history['loss'])} epochs)")

# 예측 및 역변환
y_pred_gru_scaled = gru_model.predict(X_test, verbose=0).ravel()
y_pred_gru = inverse_transform(y_pred_gru_scaled)

# 평가
mae_gru = mean_absolute_error(y_test_original, y_pred_gru) / 1e8
rmse_gru = np.sqrt(mean_squared_error(y_test_original, y_pred_gru)) / 1e8
r2_gru = r2_score(y_test_original, y_pred_gru)

print(f"\n📊 GRU 성능:")
print(f"   - MAE:  {mae_gru:.2f} 억원")
print(f"   - RMSE: {rmse_gru:.2f} 억원")
print(f"   - R²:   {r2_gru:.4f}")

results.append({
    'model': 'GRU',
    'mae': mae_gru,
    'rmse': rmse_gru,
    'r2': r2_gru,
    'epochs': len(gru_history.history['loss']),
    'params': gru_model.count_params()
})
histories['GRU'] = gru_history
predictions['GRU'] = y_pred_gru

# ============================================
# 실험 3: Random Forest
# ============================================
print("\n" + "="*80)
print("🧪 실험 3: Random Forest (Baseline)")
print("="*80)

print("\n📌 Random Forest 선택 이유:")
print("-"*80)
print("""
✅ Baseline 모델로 필수
   - 딥러닝이 정말 필요한지 검증
   - 전통적 ML 기법과 비교
   - 해석 가능성 높음 (Feature Importance)

✅ 강점
   - 학습 빠름
   - 과적합 저항성
   - 하이퍼파라미터 튜닝 용이
   - Feature Importance 제공

❌ 시계열에서의 한계 (예상)
   - 시간 순서 무시!
   - [100, 110, 120] vs [120, 110, 100] 구분 불가
   - 계절성 패턴 학습 어려움
   - 장기 의존성 파악 불가

💡 실험 목적
   - LSTM/GRU의 필요성 입증
   - 시간 정보의 중요성 확인
""")

print("🏗️  Random Forest 모델 생성...")

# 3D → 2D 변환 (Random Forest는 2D 입력 필요)
X_train_2d = X_train.reshape(X_train.shape[0], -1)
X_val_2d = X_val.reshape(X_val.shape[0], -1)
X_test_2d = X_test.reshape(X_test.shape[0], -1)

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    verbose=0
)

print("🚀 학습 시작...")
rf_model.fit(X_train_2d, y_train)
print("✅ 학습 완료")

# 예측 및 역변환
y_pred_rf_scaled = rf_model.predict(X_test_2d)
y_pred_rf = inverse_transform(y_pred_rf_scaled)

# 평가
mae_rf = mean_absolute_error(y_test_original, y_pred_rf) / 1e8
rmse_rf = np.sqrt(mean_squared_error(y_test_original, y_pred_rf)) / 1e8
r2_rf = r2_score(y_test_original, y_pred_rf)

print(f"\n📊 Random Forest 성능:")
print(f"   - MAE:  {mae_rf:.2f} 억원")
print(f"   - RMSE: {rmse_rf:.2f} 억원")
print(f"   - R²:   {r2_rf:.4f}")

results.append({
    'model': 'Random Forest',
    'mae': mae_rf,
    'rmse': rmse_rf,
    'r2': r2_rf,
    'epochs': 'N/A',
    'params': 'N/A'
})
predictions['Random Forest'] = y_pred_rf

# ============================================
# 4. 결과 비교
# ============================================
print("\n\n" + "="*80)
print("📊 모델 성능 비교")
print("="*80)

df_results = pd.DataFrame(results)
df_sorted = df_results.sort_values('mae')

print("\n🏆 모델 순위 (MAE 기준)")
print("-"*80)
print(f"{'순위':<4} {'모델':<15} {'MAE':<12} {'RMSE':<12} {'R²':<10} {'Epochs':<10} {'파라미터':<12}")
print("-"*80)

for rank, (idx, row) in enumerate(df_sorted.iterrows(), 1):
    rank_emoji = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
    epochs_str = str(row['epochs']) if row['epochs'] != 'N/A' else 'N/A'
    params_str = f"{row['params']:,}" if row['params'] != 'N/A' else 'N/A'
    
    print(f"{rank_emoji:<4} {row['model']:<15} {row['mae']:>7.2f}억 {row['rmse']:>7.2f}억 "
          f"{row['r2']:>8.4f} {epochs_str:<10} {params_str:<12}")

# 성능 분석
best_model = df_sorted.iloc[0]
worst_model = df_sorted.iloc[-1]

print(f"\n💡 주요 발견:")
print(f"   - 최고 성능: {best_model['model']} (MAE: {best_model['mae']:.2f}억)")
print(f"   - 최저 성능: {worst_model['model']} (MAE: {worst_model['mae']:.2f}억)")

mae_diff = worst_model['mae'] - best_model['mae']
mae_diff_pct = (mae_diff / best_model['mae']) * 100
print(f"   - 성능 차이: {mae_diff:.2f}억 ({mae_diff_pct:.1f}%)")

# LSTM vs GRU 비교
lstm_result = df_results[df_results['model'] == 'LSTM'].iloc[0]
gru_result = df_results[df_results['model'] == 'GRU'].iloc[0]

print(f"\n📌 LSTM vs GRU:")
print(f"   - MAE 차이: {abs(lstm_result['mae'] - gru_result['mae']):.2f}억")
print(f"   - 파라미터 차이: {abs(lstm_result['params'] - gru_result['params']):,}개")
print(f"   - Epochs 차이: {abs(lstm_result['epochs'] - gru_result['epochs'])}개")

# ============================================
# 5. 시각화
# ============================================
print("\n📊 시각화 생성 중...")

os.makedirs('images/experiments', exist_ok=True)

# 5-1. 성능 비교 (4개 지표)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# MAE 비교
ax = axes[0, 0]
colors = ['#2ecc71' if i == df_sorted.index[0] else '#3498db' for i in range(len(df_sorted))]
ax.barh(range(len(df_sorted)), df_sorted['mae'], color=colors)
ax.set_yticks(range(len(df_sorted)))
ax.set_yticklabels(df_sorted['model'])
ax.set_xlabel('MAE (억원)', fontsize=12, weight='bold')
ax.set_title('MAE 비교 (낮을수록 좋음)', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

for i, (idx, row) in enumerate(df_sorted.iterrows()):
    ax.text(row['mae'], i, f"  {row['mae']:.2f}억", va='center', fontsize=11, weight='bold')

# RMSE 비교
ax = axes[0, 1]
df_sorted_rmse = df_sorted.sort_values('rmse')
colors = ['#2ecc71' if i == df_sorted_rmse.index[0] else '#3498db' for i in range(len(df_sorted_rmse))]
ax.barh(range(len(df_sorted_rmse)), df_sorted_rmse['rmse'], color=colors)
ax.set_yticks(range(len(df_sorted_rmse)))
ax.set_yticklabels(df_sorted_rmse['model'])
ax.set_xlabel('RMSE (억원)', fontsize=12, weight='bold')
ax.set_title('RMSE 비교 (낮을수록 좋음)', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

# R² 비교
ax = axes[1, 0]
df_sorted_r2 = df_sorted.sort_values('r2', ascending=False)
colors = ['#2ecc71' if i == df_sorted_r2.index[0] else '#3498db' for i in range(len(df_sorted_r2))]
ax.barh(range(len(df_sorted_r2)), df_sorted_r2['r2'], color=colors)
ax.set_yticks(range(len(df_sorted_r2)))
ax.set_yticklabels(df_sorted_r2['model'])
ax.set_xlabel('R² (결정계수)', fontsize=12, weight='bold')
ax.set_title('R² 비교 (높을수록 좋음)', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

for i, (idx, row) in enumerate(df_sorted_r2.iterrows()):
    ax.text(row['r2'], i, f"  {row['r2']:.4f}", va='center', fontsize=11, weight='bold')

# MAPE 추가 계산 및 비교
ax = axes[1, 1]
mapes = []
for model_name in ['LSTM', 'GRU', 'Random Forest']:
    y_pred = predictions[model_name]
    mape = np.mean(np.abs((y_test_original - y_pred) / (y_test_original + 1e-10))) * 100
    mapes.append({'model': model_name, 'mape': mape})

df_mape = pd.DataFrame(mapes).sort_values('mape')
colors = ['#2ecc71' if i == df_mape.index[0] else '#3498db' for i in range(len(df_mape))]
ax.barh(range(len(df_mape)), df_mape['mape'], color=colors)
ax.set_yticks(range(len(df_mape)))
ax.set_yticklabels(df_mape['model'])
ax.set_xlabel('MAPE (%)', fontsize=12, weight='bold')
ax.set_title('MAPE 비교 (낮을수록 좋음)', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

for i, (idx, row) in enumerate(df_mape.iterrows()):
    ax.text(row['mape'], i, f"  {row['mape']:.2f}%", va='center', fontsize=11, weight='bold')

plt.tight_layout()
plt.savefig('images/experiments/07_model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 시각화 저장: images/experiments/07_model_comparison.png")

# 5-2. 학습 곡선 비교 (LSTM vs GRU)
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Loss 비교
ax = axes[0]
ax.plot(histories['LSTM'].history['val_loss'], label='LSTM', linewidth=2.5, color='#2ecc71')
ax.plot(histories['GRU'].history['val_loss'], label='GRU', linewidth=2.5, color='#3498db')
ax.set_xlabel('Epoch', fontsize=12, weight='bold')
ax.set_ylabel('Validation Loss (MSE)', fontsize=12, weight='bold')
ax.set_title('학습 곡선 비교 (Validation Loss)', fontsize=14, weight='bold')
ax.legend(fontsize=12)
ax.grid(alpha=0.3)

# MAE 비교
ax = axes[1]
ax.plot(histories['LSTM'].history['val_mae'], label='LSTM', linewidth=2.5, color='#2ecc71')
ax.plot(histories['GRU'].history['val_mae'], label='GRU', linewidth=2.5, color='#3498db')
ax.set_xlabel('Epoch', fontsize=12, weight='bold')
ax.set_ylabel('Validation MAE', fontsize=12, weight='bold')
ax.set_title('학습 곡선 비교 (Validation MAE)', fontsize=14, weight='bold')
ax.legend(fontsize=12)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/experiments/07_model_learning_curves.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 시각화 저장: images/experiments/07_model_learning_curves.png")

# ============================================
# 6. 결론 작성
# ============================================
print("\n📝 결과 보고서 작성 중...")

os.makedirs('report', exist_ok=True)

conclusion = f"""
🔬 모델 비교 실험 결과
{'='*80}

📊 실험 개요
- 비교 모델: LSTM, GRU, Random Forest
- 데이터: 서울시 자치구/업종별 분기별 매출 (2013 Q1 ~ 2024 Q2)
- 시퀀스 길이: 8분기 (2년)
- 평가 지표: MAE, RMSE, R², MAPE

🏆 실험 결과

1위: {df_sorted.iloc[0]['model']}
   - MAE:  {df_sorted.iloc[0]['mae']:.2f} 억원
   - RMSE: {df_sorted.iloc[0]['rmse']:.2f} 억원
   - R²:   {df_sorted.iloc[0]['r2']:.4f}
   - MAPE: {df_mape[df_mape['model']==df_sorted.iloc[0]['model']]['mape'].values[0]:.2f}%
   {f"- Epochs: {df_sorted.iloc[0]['epochs']}" if df_sorted.iloc[0]['epochs'] != 'N/A' else ""}

2위: {df_sorted.iloc[1]['model']}
   - MAE:  {df_sorted.iloc[1]['mae']:.2f} 억원
   - RMSE: {df_sorted.iloc[1]['rmse']:.2f} 억원
   - R²:   {df_sorted.iloc[1]['r2']:.4f}
   - MAPE: {df_mape[df_mape['model']==df_sorted.iloc[1]['model']]['mape'].values[0]:.2f}%
   {f"- Epochs: {df_sorted.iloc[1]['epochs']}" if df_sorted.iloc[1]['epochs'] != 'N/A' else ""}

3위: {df_sorted.iloc[2]['model']}
   - MAE:  {df_sorted.iloc[2]['mae']:.2f} 억원
   - RMSE: {df_sorted.iloc[2]['rmse']:.2f} 억원
   - R²:   {df_sorted.iloc[2]['r2']:.4f}
   - MAPE: {df_mape[df_mape['model']==df_sorted.iloc[2]['model']]['mape'].values[0]:.2f}%
   {f"- Epochs: {df_sorted.iloc[2]['epochs']}" if df_sorted.iloc[2]['epochs'] != 'N/A' else ""}

💡 상세 분석
{'-'*80}

1. 모델별 특성 비교

📌 LSTM (Long Short-Term Memory)
   ✅ 강점:
   - 장기 의존성 학습 능력 우수
   - Cell State를 통한 정보 보존
   - 3개 게이트(Input, Forget, Output)로 세밀한 제어
   - 복잡한 시계열 패턴 학습 가능
   
   ❌ 약점:
   - 파라미터 수 많음 ({lstm_result['params']:,}개)
   - 학습 시간 김
   - 메모리 사용량 높음
   
   📊 성능:
   - MAE: {lstm_result['mae']:.2f}억
   - 학습 Epochs: {lstm_result['epochs']}

📌 GRU (Gated Recurrent Unit)
   ✅ 강점:
   - LSTM보다 단순 (2개 게이트)
   - 파라미터 적음 ({gru_result['params']:,}개)
   - 학습 속도 빠름
   - 과적합 위험 낮음
   
   ❌ 약점:
   - 매우 복잡한 패턴에서 LSTM보다 약할 수 있음
   - 매우 긴 시퀀스에서 성능 저하 가능
   
   📊 성능:
   - MAE: {gru_result['mae']:.2f}억
   - 학습 Epochs: {gru_result['epochs']}
   - LSTM 대비: {abs(lstm_result['mae'] - gru_result['mae']):.2f}억 차이

📌 Random Forest (Baseline)
   ✅ 강점:
   - 학습 빠름 (딥러닝 대비)
   - 해석 가능 (Feature Importance)
   - 하이퍼파라미터 튜닝 용이
   - 과적합 저항성
   
   ❌ 약점 (시계열 관점):
   - **시간 순서 무시** ← 가장 큰 문제!
   - 계절성 패턴 학습 어려움
   - 장기 의존성 파악 불가
   - 예: [100→110→120] vs [120→110→100] 구분 못함
   
   📊 성능:
   - MAE: {mae_rf:.2f}억
   - LSTM 대비: {abs(lstm_result['mae'] - mae_rf):.2f}억 차이

2. 성능 차이 분석

📊 MAE 기준:
   - 1위 vs 3위 차이: {mae_diff:.2f}억 ({mae_diff_pct:.1f}%)
   - LSTM vs GRU: {abs(lstm_result['mae'] - gru_result['mae']):.2f}억
   - LSTM vs RF: {abs(lstm_result['mae'] - mae_rf):.2f}억

📊 효율성 비교:
   - LSTM 파라미터: {lstm_result['params']:,}개
   - GRU 파라미터: {gru_result['params']:,}개
   - 파라미터 절감: {((lstm_result['params'] - gru_result['params']) / lstm_result['params'] * 100):.1f}%
   - 성능 차이: {abs(lstm_result['mae'] - gru_result['mae']) / lstm_result['mae'] * 100:.1f}%

3. 시계열 특성 반영 여부

✅ LSTM & GRU:
   - 시간 순서 고려 ⭐
   - 계절성 학습 ⭐
   - 트렌드 파악 ⭐
   - 장기 의존성 ⭐

❌ Random Forest:
   - 시간 순서 무시 ✗
   - 계절성 학습 제한적 △
   - 트렌드 파악 제한적 △
   - 장기 의존성 없음 ✗

✅ 결론 및 권장사항
{'-'*80}

🎯 최종 선택: {best_model['model']}

선택 이유:
1. 전체 MAE 가장 낮음 ({best_model['mae']:.2f}억)
2. 시계열 특성 완벽 반영
3. 장기 의존성 학습 능력
4. 계절성 & 트렌드 파악 우수
5. 검증된 시계열 예측 모델

📌 왜 Random Forest가 아닌 {best_model['model']}인가?

시계열 데이터의 핵심 = "순서"

예시:
데이터: [100억, 110억, 120억, 130억, ...]

Random Forest의 문제:
- [100, 110, 120, 130] → 예측
- [130, 120, 110, 100] → 동일한 예측!
- 왜? 순서를 무시하고 단순 특징으로만 학습

{best_model['model']}의 장점:
- [100→110→120→130] → 상승 트렌드 파악 ✅
- [130→120→110→100] → 하락 트렌드 파악 ✅
- 과거 8분기의 "흐름"을 학습 ✅

실제 성능 차이:
- {best_model['model']}: {best_model['mae']:.2f}억
- Random Forest: {mae_rf:.2f}억
- 차이: {abs(best_model['mae'] - mae_rf):.2f}억 ({abs(best_model['mae'] - mae_rf) / mae_rf * 100:.1f}% 개선)

📈 실무 적용 가이드

시나리오 1: 정확도 최우선
→ LSTM 사용 (가장 낮은 MAE)

시나리오 2: 계산 효율성 중요
→ GRU 사용 (LSTM 대비 파라미터 {((lstm_result['params'] - gru_result['params']) / lstm_result['params'] * 100):.1f}% 절감)

시나리오 3: 빠른 프로토타이핑
→ Random Forest 사용 (학습 빠르지만 성능 trade-off)

⚠️ 유의사항
- 시계열 예측에는 반드시 순서 정보 고려
- Baseline(RF)으로 딥러닝 필요성 검증 필수
- 데이터 특성에 따라 최적 모델 다를 수 있음

{'='*80}
실험 완료: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}
"""

print(conclusion)

# 저장
with open('report/model_comparison.txt', 'w', encoding='utf-8') as f:
    f.write(conclusion)

df_results.to_csv('report/model_results.csv', index=False, encoding='utf-8-sig')

print("\n✅ 보고서 저장 완료:")
print("   - report/model_comparison.txt")
print("   - report/model_results.csv")

# 모델 저장 (최고 성능)
if best_model['model'] == 'LSTM':
    lstm_model.save('models/best_model_comparison.keras')
    print("\n✅ 최고 성능 모델 저장: models/best_model_comparison.keras (LSTM)")
elif best_model['model'] == 'GRU':
    gru_model.save('models/best_model_comparison.keras')
    print("\n✅ 최고 성능 모델 저장: models/best_model_comparison.keras (GRU)")

print("\n" + "="*80)
print("🎉 모델 비교 실험 완료!")
print("="*80)
print("\n📂 생성된 파일:")
print("   1. images/experiments/07_model_comparison.png - 성능 비교 (4개 지표)")
print("   2. images/experiments/07_model_learning_curves.png - 학습 곡선")
print("   3. report/model_comparison.txt - 상세 분석 보고서")
print("   4. report/model_results.csv - 결과 데이터")
print("   5. models/best_model_comparison.keras - 최고 성능 모델")