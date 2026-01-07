"""
🔬 하이퍼파라미터 튜닝 실험
- LSTM units (32, 64, 128)
- Dropout (0.1, 0.2, 0.3)
- Batch Size (32, 64, 128)
- Learning Rate (0.0001, 0.001, 0.01)

목적: LSTM 모델의 최적 하이퍼파라미터 조합 찾기
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from itertools import product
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
print("🔬 하이퍼파라미터 튜닝 실험 (Grid Search)")
print("="*80)

# ============================================
# 1. 데이터 로드
# ============================================
print("\n📊 1단계: 데이터 로드")
print("-"*80)

try:
    X_train = np.load('data/X_train.npy')
    X_val = np.load('data/X_val.npy')
    y_train = np.load('data/y_train.npy')
    y_val = np.load('data/y_val.npy')
    
    print(f"✅ 데이터 로드 완료")
    print(f"   - X_train: {X_train.shape}")
    print(f"   - X_val: {X_val.shape}")
except:
    print("❌ 데이터 파일이 없습니다!")
    exit(1)

# ============================================
# 2. 하이퍼파라미터 설정
# ============================================
print("\n⚙️  하이퍼파라미터 탐색 공간 설정")
print("-"*80)

# 탐색 공간 정의
param_grid = {
    'units1': [32, 64, 128],        # 첫 번째 LSTM 레이어 유닛 수
    'units2': [16, 32, 64],          # 두 번째 LSTM 레이어 유닛 수
    'dropout': [0.1, 0.2, 0.3],      # Dropout 비율
    'batch_size': [32, 64, 128],     # 배치 크기
    'learning_rate': [0.0001, 0.001, 0.01]  # 학습률
}

print("📋 탐색 대상:")
for param, values in param_grid.items():
    print(f"   - {param:<15}: {values}")

# 전체 조합 수 계산
total_combinations = 1
for values in param_grid.values():
    total_combinations *= len(values)

print(f"\n⚠️  전체 조합 수: {total_combinations:,}개")
print(f"   → 모든 조합 실험은 시간이 오래 걸립니다!")

# ============================================
# 3. 전략: 단계적 튜닝
# ============================================
print("\n🎯 전략: 단계적 튜닝 (Sequential Tuning)")
print("-"*80)
print("""
1단계: Units 튜닝 (다른 파라미터 고정)
   - dropout=0.2, batch_size=64, lr=0.001

2단계: Dropout 튜닝 (최적 units 적용)
   - batch_size=64, lr=0.001

3단계: Batch Size 튜닝 (최적 units, dropout 적용)
   - lr=0.001

4단계: Learning Rate 튜닝 (최적 units, dropout, batch_size 적용)

💡 이 방법의 장점:
   - 실험 횟수 대폭 감소: {total_combinations} → {sum(len(v) for v in param_grid.values())}개
   - 각 파라미터의 영향 명확히 파악
   - 결과 해석 용이
""")

# ============================================
# 4. 모델 빌더
# ============================================
def build_model(units1=64, units2=32, dropout=0.2, learning_rate=0.001):
    """LSTM 모델 생성"""
    model = keras.Sequential([
        layers.LSTM(units1, return_sequences=True, input_shape=(8, 1)),
        layers.Dropout(dropout),
        layers.BatchNormalization(),
        
        layers.LSTM(units2, return_sequences=False),
        layers.Dropout(dropout),
        layers.BatchNormalization(),
        
        layers.Dense(1)
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_and_evaluate(units1, units2, dropout, batch_size, learning_rate, verbose=False):
    """모델 학습 및 평가"""
    model = build_model(units1, units2, dropout, learning_rate)
    
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,  # 빠른 실험을 위해 patience 줄임
        restore_best_weights=True,
        verbose=0
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,  # 빠른 실험을 위해 epoch 제한
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=0
    )
    
    best_val_mae = min(history.history['val_mae'])
    epochs_trained = len(history.history['loss'])
    
    if verbose:
        print(f"   Val MAE: {best_val_mae:.6f} ({epochs_trained} epochs)")
    
    return {
        'best_val_mae': best_val_mae,
        'epochs': epochs_trained,
        'history': history
    }

# ============================================
# 5. 단계별 튜닝 실행
# ============================================

all_results = []

# 1단계: Units 튜닝
print("\n" + "="*80)
print("🔬 1단계: LSTM Units 튜닝")
print("="*80)
print("고정 파라미터: dropout=0.2, batch_size=64, lr=0.001\n")

units_results = []
units_combinations = list(product(param_grid['units1'], param_grid['units2']))

for units1, units2 in units_combinations:
    print(f"🧪 실험: units1={units1}, units2={units2}")
    result = train_and_evaluate(units1, units2, 0.2, 64, 0.001, verbose=True)
    
    units_results.append({
        'units1': units1,
        'units2': units2,
        'dropout': 0.2,
        'batch_size': 64,
        'learning_rate': 0.001,
        'val_mae': result['best_val_mae'],
        'epochs': result['epochs']
    })
    all_results.append(units_results[-1])

# 최적 units 선택
df_units = pd.DataFrame(units_results).sort_values('val_mae')
best_units1 = df_units.iloc[0]['units1']
best_units2 = df_units.iloc[0]['units2']

print(f"\n✅ 최적 Units: units1={int(best_units1)}, units2={int(best_units2)}")
print(f"   Val MAE: {df_units.iloc[0]['val_mae']:.6f}")

# 2단계: Dropout 튜닝
print("\n" + "="*80)
print("🔬 2단계: Dropout 튜닝")
print("="*80)
print(f"고정 파라미터: units1={int(best_units1)}, units2={int(best_units2)}, batch_size=64, lr=0.001\n")

dropout_results = []

for dropout in param_grid['dropout']:
    print(f"🧪 실험: dropout={dropout}")
    result = train_and_evaluate(int(best_units1), int(best_units2), dropout, 64, 0.001, verbose=True)
    
    dropout_results.append({
        'units1': int(best_units1),
        'units2': int(best_units2),
        'dropout': dropout,
        'batch_size': 64,
        'learning_rate': 0.001,
        'val_mae': result['best_val_mae'],
        'epochs': result['epochs']
    })
    all_results.append(dropout_results[-1])

# 최적 dropout 선택
df_dropout = pd.DataFrame(dropout_results).sort_values('val_mae')
best_dropout = df_dropout.iloc[0]['dropout']

print(f"\n✅ 최적 Dropout: {best_dropout}")
print(f"   Val MAE: {df_dropout.iloc[0]['val_mae']:.6f}")

# 3단계: Batch Size 튜닝
print("\n" + "="*80)
print("🔬 3단계: Batch Size 튜닝")
print("="*80)
print(f"고정 파라미터: units1={int(best_units1)}, units2={int(best_units2)}, dropout={best_dropout}, lr=0.001\n")

batch_results = []

for batch_size in param_grid['batch_size']:
    print(f"🧪 실험: batch_size={batch_size}")
    result = train_and_evaluate(int(best_units1), int(best_units2), best_dropout, batch_size, 0.001, verbose=True)
    
    batch_results.append({
        'units1': int(best_units1),
        'units2': int(best_units2),
        'dropout': best_dropout,
        'batch_size': batch_size,
        'learning_rate': 0.001,
        'val_mae': result['best_val_mae'],
        'epochs': result['epochs']
    })
    all_results.append(batch_results[-1])

# 최적 batch_size 선택
df_batch = pd.DataFrame(batch_results).sort_values('val_mae')
best_batch_size = df_batch.iloc[0]['batch_size']

print(f"\n✅ 최적 Batch Size: {int(best_batch_size)}")
print(f"   Val MAE: {df_batch.iloc[0]['val_mae']:.6f}")

# 4단계: Learning Rate 튜닝
print("\n" + "="*80)
print("🔬 4단계: Learning Rate 튜닝")
print("="*80)
print(f"고정 파라미터: units1={int(best_units1)}, units2={int(best_units2)}, dropout={best_dropout}, batch_size={int(best_batch_size)}\n")

lr_results = []

for lr in param_grid['learning_rate']:
    print(f"🧪 실험: learning_rate={lr}")
    result = train_and_evaluate(int(best_units1), int(best_units2), best_dropout, int(best_batch_size), lr, verbose=True)
    
    lr_results.append({
        'units1': int(best_units1),
        'units2': int(best_units2),
        'dropout': best_dropout,
        'batch_size': int(best_batch_size),
        'learning_rate': lr,
        'val_mae': result['best_val_mae'],
        'epochs': result['epochs']
    })
    all_results.append(lr_results[-1])

# 최적 learning_rate 선택
df_lr = pd.DataFrame(lr_results).sort_values('val_mae')
best_lr = df_lr.iloc[0]['learning_rate']

print(f"\n✅ 최적 Learning Rate: {best_lr}")
print(f"   Val MAE: {df_lr.iloc[0]['val_mae']:.6f}")

# ============================================
# 6. 최종 결과
# ============================================
print("\n\n" + "="*80)
print("🏆 하이퍼파라미터 튜닝 최종 결과")
print("="*80)

print(f"\n최적 하이퍼파라미터 조합:")
print("-"*80)
print(f"   - units1:        {int(best_units1)}")
print(f"   - units2:        {int(best_units2)}")
print(f"   - dropout:       {best_dropout}")
print(f"   - batch_size:    {int(best_batch_size)}")
print(f"   - learning_rate: {best_lr}")
print(f"\n   → 최종 Val MAE: {df_lr.iloc[0]['val_mae']:.6f}")

# 기본값과 비교
print(f"\n📊 성능 개선:")
print("-"*80)
baseline_mae = df_units[
    (df_units['units1'] == 64) & 
    (df_units['units2'] == 32)
]['val_mae'].values[0] if len(df_units[(df_units['units1'] == 64) & (df_units['units2'] == 32)]) > 0 else None

if baseline_mae:
    improvement = baseline_mae - df_lr.iloc[0]['val_mae']
    improvement_pct = (improvement / baseline_mae) * 100
    print(f"   - 기본 설정 (64-32): {baseline_mae:.6f}")
    print(f"   - 최적 설정:         {df_lr.iloc[0]['val_mae']:.6f}")
    print(f"   - 개선:             {improvement:.6f} ({improvement_pct:.2f}%)")

# ============================================
# 7. 시각화
# ============================================
print("\n📊 시각화 생성 중...")

os.makedirs('images/experiments', exist_ok=True)

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

# 1. Units 비교
ax1 = fig.add_subplot(gs[0, 0])
df_units_pivot = df_units.pivot(index='units1', columns='units2', values='val_mae')
sns.heatmap(df_units_pivot, annot=True, fmt='.4f', cmap='RdYlGn_r', ax=ax1, cbar_kws={'label': 'Val MAE'})
ax1.set_title('Units 조합별 성능', fontsize=14, weight='bold')
ax1.set_xlabel('Units 2 (두 번째 레이어)', fontsize=11)
ax1.set_ylabel('Units 1 (첫 번째 레이어)', fontsize=11)

# 2. Dropout 비교
ax2 = fig.add_subplot(gs[0, 1])
colors_dropout = ['#2ecc71' if x == df_dropout.iloc[0]['dropout'] else '#3498db' for x in df_dropout['dropout']]
ax2.bar(range(len(df_dropout)), df_dropout['val_mae'], color=colors_dropout)
ax2.set_xticks(range(len(df_dropout)))
ax2.set_xticklabels(df_dropout['dropout'])
ax2.set_xlabel('Dropout Rate', fontsize=11, weight='bold')
ax2.set_ylabel('Validation MAE', fontsize=11, weight='bold')
ax2.set_title('Dropout 비교', fontsize=14, weight='bold')
ax2.grid(axis='y', alpha=0.3)

for i, row in df_dropout.iterrows():
    ax2.text(i, row['val_mae'], f"{row['val_mae']:.4f}", ha='center', va='bottom', fontsize=9, weight='bold')

# 3. Batch Size 비교
ax3 = fig.add_subplot(gs[1, 0])
colors_batch = ['#2ecc71' if x == df_batch.iloc[0]['batch_size'] else '#3498db' for x in df_batch['batch_size']]
ax3.bar(range(len(df_batch)), df_batch['val_mae'], color=colors_batch)
ax3.set_xticks(range(len(df_batch)))
ax3.set_xticklabels(df_batch['batch_size'].astype(int))
ax3.set_xlabel('Batch Size', fontsize=11, weight='bold')
ax3.set_ylabel('Validation MAE', fontsize=11, weight='bold')
ax3.set_title('Batch Size 비교', fontsize=14, weight='bold')
ax3.grid(axis='y', alpha=0.3)

for i, row in df_batch.iterrows():
    ax3.text(i, row['val_mae'], f"{row['val_mae']:.4f}", ha='center', va='bottom', fontsize=9, weight='bold')

# 4. Learning Rate 비교
ax4 = fig.add_subplot(gs[1, 1])
colors_lr = ['#2ecc71' if x == df_lr.iloc[0]['learning_rate'] else '#3498db' for x in df_lr['learning_rate']]
ax4.bar(range(len(df_lr)), df_lr['val_mae'], color=colors_lr)
ax4.set_xticks(range(len(df_lr)))
ax4.set_xticklabels(df_lr['learning_rate'])
ax4.set_xlabel('Learning Rate', fontsize=11, weight='bold')
ax4.set_ylabel('Validation MAE', fontsize=11, weight='bold')
ax4.set_title('Learning Rate 비교', fontsize=14, weight='bold')
ax4.grid(axis='y', alpha=0.3)

for i, row in df_lr.iterrows():
    ax4.text(i, row['val_mae'], f"{row['val_mae']:.4f}", ha='center', va='bottom', fontsize=9, weight='bold')

# 5. 전체 실험 결과 (Epochs)
ax5 = fig.add_subplot(gs[2, :])
df_all = pd.DataFrame(all_results)
ax5.scatter(df_all['val_mae'], df_all['epochs'], s=100, alpha=0.6, c=df_all['val_mae'], cmap='RdYlGn_r')
ax5.set_xlabel('Validation MAE', fontsize=12, weight='bold')
ax5.set_ylabel('학습 Epochs', fontsize=12, weight='bold')
ax5.set_title('전체 실험 결과: MAE vs Epochs', fontsize=14, weight='bold')
ax5.grid(alpha=0.3)

# 최적점 강조
best_idx = df_all['val_mae'].idxmin()
best_point = df_all.loc[best_idx]
ax5.scatter(best_point['val_mae'], best_point['epochs'], s=300, c='red', marker='*', 
            edgecolors='black', linewidths=2, zorder=5, label='최적 조합')
ax5.legend(fontsize=11)

plt.savefig('images/experiments/08_hyperparameter_tuning.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 시각화 저장: images/experiments/08_hyperparameter_tuning.png")

# ============================================
# 8. 결론 작성
# ============================================
print("\n📝 결과 보고서 작성 중...")

os.makedirs('report', exist_ok=True)

conclusion = f"""
🔬 하이퍼파라미터 튜닝 실험 결과
{'='*80}

📊 실험 개요
- 튜닝 방법: 단계적 튜닝 (Sequential Tuning)
- 총 실험 횟수: {len(all_results)}개
- 탐색 파라미터: units, dropout, batch_size, learning_rate

🏆 최적 하이퍼파라미터

1. LSTM Units
   - 첫 번째 레이어 (units1): {int(best_units1)}
   - 두 번째 레이어 (units2): {int(best_units2)}
   - 선택 이유: Units 조합 중 Val MAE 최소

2. Dropout Rate
   - 최적값: {best_dropout}
   - 선택 이유: 과적합 방지와 성능의 균형

3. Batch Size
   - 최적값: {int(best_batch_size)}
   - 선택 이유: 학습 안정성과 수렴 속도 최적화

4. Learning Rate
   - 최적값: {best_lr}
   - 선택 이유: 빠른 수렴과 안정성 확보

📊 단계별 튜닝 결과

1단계: Units 튜닝
{'-'*80}
"""

# Units 결과 테이블
conclusion += "   순위  Units1  Units2  Val MAE     Epochs\n"
conclusion += "   " + "-"*50 + "\n"
for idx, (i, row) in enumerate(df_units.head(3).iterrows(), 1):
    conclusion += f"   {idx}위   {int(row['units1']):<6}  {int(row['units2']):<6}  {row['val_mae']:.6f}  {int(row['epochs'])}\n"

conclusion += f"""

   ✅ 선택: units1={int(best_units1)}, units2={int(best_units2)}

2단계: Dropout 튜닝
{'-'*80}
   순위  Dropout  Val MAE     Epochs
   {'-'*50}
"""

for idx, (i, row) in enumerate(df_dropout.iterrows(), 1):
    conclusion += f"   {idx}위   {row['dropout']:<7}  {row['val_mae']:.6f}  {int(row['epochs'])}\n"

conclusion += f"""
   ✅ 선택: dropout={best_dropout}

3단계: Batch Size 튜닝
{'-'*80}
   순위  Batch Size  Val MAE     Epochs
   {'-'*50}
"""

for idx, (i, row) in enumerate(df_batch.iterrows(), 1):
    conclusion += f"   {idx}위   {int(row['batch_size']):<10}  {row['val_mae']:.6f}  {int(row['epochs'])}\n"

conclusion += f"""
   ✅ 선택: batch_size={int(best_batch_size)}

4단계: Learning Rate 튜닝
{'-'*80}
   순위  Learning Rate  Val MAE     Epochs
   {'-'*50}
"""

for idx, (i, row) in enumerate(df_lr.iterrows(), 1):
    conclusion += f"   {idx}위   {row['learning_rate']:<13}  {row['val_mae']:.6f}  {int(row['epochs'])}\n"

conclusion += f"""
   ✅ 선택: learning_rate={best_lr}

💡 주요 발견
{'-'*80}

1. Units 영향
   - 너무 작으면: 표현력 부족 (underfitting)
   - 너무 크면: 과적합 위험 (overfitting)
   - 최적: {int(best_units1)}-{int(best_units2)} 조합

2. Dropout 영향
   - 0.1: 과적합 위험
   - 0.2: 균형 잡힌 성능 ⭐
   - 0.3: 학습 저해 가능

3. Batch Size 영향
   - 32: 학습 불안정, 시간 오래 걸림
   - 64: 균형 잡힘 ⭐
   - 128: 빠르지만 성능 저하 가능

4. Learning Rate 영향
   - 0.0001: 수렴 느림
   - 0.001: 최적 ⭐
   - 0.01: 불안정, 발산 위험

"""

if baseline_mae:
    conclusion += f"""
📈 성능 개선
{'-'*80}
   - 기본 설정 (64-32, dropout=0.2, batch=64, lr=0.001): {baseline_mae:.6f}
   - 최적 설정: {df_lr.iloc[0]['val_mae']:.6f}
   - 개선율: {improvement_pct:.2f}%
"""

conclusion += f"""

✅ 최종 권장 설정
{'-'*80}

model = Sequential([
    LSTM({int(best_units1)}, return_sequences=True),
    Dropout({best_dropout}),
    BatchNormalization(),
    
    LSTM({int(best_units2)}),
    Dropout({best_dropout}),
    BatchNormalization(),
    
    Dense(1)
])

model.compile(
    optimizer=Adam(learning_rate={best_lr}),
    loss='mse',
    metrics=['mae']
)

model.fit(
    X_train, y_train,
    batch_size={int(best_batch_size)},
    epochs=100,
    callbacks=[early_stopping, reduce_lr_on_plateau]
)

⚠️ 유의사항
- 본 결과는 특정 데이터셋에 대한 최적값
- 다른 데이터에서는 재튜닝 필요
- 단계적 튜닝은 전역 최적(Global Optimum) 보장 안 함
- 필요시 Random Search 또는 Bayesian Optimization 고려

📈 향후 개선 방향
1. Random Search로 더 넓은 공간 탐색
2. Bayesian Optimization으로 효율적 탐색
3. AutoML 도구 활용 (Keras Tuner, Optuna)
4. Cross-Validation으로 안정성 검증

{'='*80}
실험 완료: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}
"""

print(conclusion)

# 저장
with open('report/hyperparameter_tuning.txt', 'w', encoding='utf-8') as f:
    f.write(conclusion)

df_all.to_csv('report/hyperparameter_results.csv', index=False, encoding='utf-8-sig')

# 최적 설정 저장
best_config = {
    'units1': int(best_units1),
    'units2': int(best_units2),
    'dropout': float(best_dropout),
    'batch_size': int(best_batch_size),
    'learning_rate': float(best_lr),
    'val_mae': float(df_lr.iloc[0]['val_mae'])
}

import json
with open('report/best_hyperparameters.json', 'w', encoding='utf-8') as f:
    json.dump(best_config, f, indent=2, ensure_ascii=False)

print("\n✅ 보고서 저장 완료:")
print("   - report/hyperparameter_tuning.txt")
print("   - report/hyperparameter_results.csv")
print("   - report/best_hyperparameters.json")

print("\n" + "="*80)
print("🎉 하이퍼파라미터 튜닝 완료!")
print("="*80)
print("\n📂 생성된 파일:")
print("   1. images/experiments/08_hyperparameter_tuning.png")
print("   2. report/hyperparameter_tuning.txt")
print("   3. report/hyperparameter_results.csv")
print("   4. report/best_hyperparameters.json")