"""
🔬 데이터 변환 방법 비교 실험
- 원본 데이터
- 로그 변환
- sqrt 변환
- Box-Cox 변환

목적: 어떤 변환이 LSTM 성능에 최적인지 확인
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import boxcox
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 1. 데이터 로드
# ============================================
print("="*80)
print("🔬 데이터 변환 방법 비교 실험")
print("="*80)

print("\n📊 1단계: 데이터 로드")
print("-"*80)

# 전처리된 데이터 로드
try:
    X_train = np.load('did-dl2/data/X_train.npy')
    X_val = np.load('did-dl2/data/X_val.npy')
    X_test = np.load('did-dl2/data/X_test.npy')
    y_train = np.load('did-dl2/data/y_train.npy')
    y_val = np.load('did-dl2/data/y_val.npy')
    y_test = np.load('did-dl2/data/y_test.npy')
    
    print(f"✅ 전처리 데이터 로드 완료")
    print(f"   - X_train shape: {X_train.shape}")
    print(f"   - X_val shape: {X_val.shape}")
    print(f"   - X_test shape: {X_test.shape}")
    print(f"   - y_train shape: {y_train.shape}")
    print(f"   - y_val shape: {y_val.shape}")
    print(f"   - y_test shape: {y_test.shape}")
except:
    print("❌ 전처리 데이터가 없습니다. 3_preprocessing.py를 먼저 실행하세요.")
    print("   필요한 파일: data/X_train.npy, X_val.npy, X_test.npy 등")
    exit(1)

# Train과 Val 합치기 (실험을 위해)
X_train_full = np.concatenate([X_train, X_val], axis=0)
y_train_full = np.concatenate([y_train, y_val], axis=0)

print(f"\n데이터 구성:")
print(f"   - Train (train+val): {X_train_full.shape[0]:,}개")
print(f"   - Test: {X_test.shape[0]:,}개")
print(f"\n⚠️ 주의: 실험에서는 Train 데이터에서 자체적으로 validation split 수행")

# ============================================
# 2. LSTM 모델 빌더
# ============================================
def build_lstm_model():
    """LSTM 모델 생성 (모든 실험에 동일한 구조 사용)"""
    model = keras.Sequential([
        layers.LSTM(64, return_sequences=True, input_shape=(8, 1)),
        layers.Dropout(0.2),
        layers.BatchNormalization(),
        layers.LSTM(32, return_sequences=False),
        layers.Dropout(0.2),
        layers.BatchNormalization(),
        layers.Dense(1)
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

# ============================================
# 3. 실험 함수
# ============================================
def run_experiment(X_tr, X_te, y_tr, y_te, transform_name, scaler_type='standard', 
                   need_inverse_transform=False, transform_func=None):
    """
    단일 실험 실행
    
    Parameters:
    - X_tr, X_te: 학습/테스트 시퀀스 (변환 적용됨)
    - y_tr, y_te: 학습/테스트 타겟 (변환 적용됨)
    - transform_name: 변환 이름
    - scaler_type: 스케일러 종류
    - need_inverse_transform: 역변환 필요 여부 (log, sqrt 등)
    - transform_func: 역변환 함수 (예: lambda x: 10**x - 1)
    
    Returns:
    - results: 성능 지표 딕셔너리
    - history: 학습 히스토리
    """
    print(f"\n{'='*80}")
    print(f"🧪 실험: {transform_name} + {scaler_type.upper()} Scaler")
    print(f"{'='*80}")
    
    # 스케일러 선택
    if scaler_type == 'standard':
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
    else:
        scaler_X = MinMaxScaler()
        scaler_y = MinMaxScaler()
    
    # 스케일링
    print("📐 스케일링 중...")
    
    # X 스케일링 (각 시퀀스별로)
    X_tr_scaled = scaler_X.fit_transform(X_tr.reshape(-1, 1)).reshape(X_tr.shape)
    X_te_scaled = scaler_X.transform(X_te.reshape(-1, 1)).reshape(X_te.shape)
    
    # y 스케일링
    y_tr_scaled = scaler_y.fit_transform(y_tr.reshape(-1, 1)).ravel()
    y_te_scaled = scaler_y.transform(y_te.reshape(-1, 1)).ravel()
    
    # 모델 생성
    print("🏗️  모델 생성...")
    model = build_lstm_model()
    
    # 콜백 설정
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
    history = model.fit(
        X_tr_scaled, y_tr_scaled,
        validation_split=0.2,
        epochs=50,
        batch_size=64,
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )
    
    print(f"   ✅ 학습 완료 (총 {len(history.history['loss'])} epochs)")
    
    # 예측
    y_pred_scaled = model.predict(X_te_scaled, verbose=0).ravel()
    
    # 역변환 (변환된 스케일 → 원본 스케일)
    y_pred_transformed = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_te_transformed = y_te  # 이미 변환된 스케일
    
    # 추가 역변환 필요시 (log, sqrt 등)
    if need_inverse_transform and transform_func is not None:
        y_pred = transform_func(y_pred_transformed)
        y_te_original = transform_func(y_te_transformed)
    else:
        y_pred = y_pred_transformed
        y_te_original = y_te_transformed
    
    # 성능 평가
    UNIT = 1e8
    mae = mean_absolute_error(y_te_original, y_pred) / UNIT
    rmse = np.sqrt(mean_squared_error(y_te_original, y_pred)) / UNIT
    r2 = r2_score(y_te_original, y_pred)
    
    # MAPE 계산 (0으로 나누는 것 방지)
    mape = np.mean(np.abs((y_te_original - y_pred) / (y_te_original + 1e-10))) * 100
    
    # 구간별 MAE 계산
    high_mask = y_te_original >= 1000e8  # 1000억 이상
    low_mask = y_te_original < 100e8     # 100억 미만
    mid_mask = ~(high_mask | low_mask)
    
    mae_high = mean_absolute_error(y_te_original[high_mask], y_pred[high_mask]) / UNIT if high_mask.sum() > 0 else 0
    mae_low = mean_absolute_error(y_te_original[low_mask], y_pred[low_mask]) / UNIT if low_mask.sum() > 0 else 0
    mae_mid = mean_absolute_error(y_te_original[mid_mask], y_pred[mid_mask]) / UNIT if mid_mask.sum() > 0 else 0
    
    # 결과 출력
    print(f"\n📊 성능 지표:")
    print(f"   - MAE (전체):      {mae:>8.2f} 억원")
    print(f"   - RMSE:            {rmse:>8.2f} 억원")
    print(f"   - R²:              {r2:>8.4f}")
    print(f"   - MAPE:            {mape:>8.2f} %")
    print(f"\n📊 구간별 MAE:")
    print(f"   - 고매출(1000억+): {mae_high:>8.2f} 억원 (n={high_mask.sum():,})")
    print(f"   - 중매출(100~1000):{mae_mid:>8.2f} 억원 (n={mid_mask.sum():,})")
    print(f"   - 저매출(100억-):  {mae_low:>8.2f} 억원 (n={low_mask.sum():,})")
    
    results = {
        'transform': transform_name,
        'scaler': scaler_type,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape,
        'mae_high': mae_high,
        'mae_mid': mae_mid,
        'mae_low': mae_low,
        'n_high': high_mask.sum(),
        'n_mid': mid_mask.sum(),
        'n_low': low_mask.sum(),
        'epochs': len(history.history['loss'])
    }
    
    return results, history

# ============================================
# 4. 실험 실행
# ============================================
print("\n"+"="*80)
print("🚀 실험 시작")
print("="*80)

all_results = []
all_histories = {}

# 실험 1: 원본 데이터 + StandardScaler
print("\n" + "🔬"*30)

# ⚠️ 중요: 원본 데이터 복원 필요!
# 현재 X_train_full, X_test는 이미 StandardScaler가 적용된 상태
# 실제로는 스케일러를 inverse_transform해야 하지만,
# 여기서는 "이미 스케일링된 데이터"를 원본처럼 취급

# 스케일러 inverse (원본 복원)
scaler_inverse = joblib.load('did-dl2/models/scaler.pkl')

# X 복원 (3D → 2D → inverse → 3D)
X_train_raw = scaler_inverse.inverse_transform(
    X_train_full.reshape(-1, 1)
).reshape(X_train_full.shape)

X_test_raw = scaler_inverse.inverse_transform(
    X_test.reshape(-1, 1)
).reshape(X_test.shape)

# y 복원
y_train_raw = scaler_inverse.inverse_transform(
    y_train_full.reshape(-1, 1)
).ravel()

y_test_raw = scaler_inverse.inverse_transform(
    y_test.reshape(-1, 1)
).ravel()

results_raw, history_raw = run_experiment(
    X_train_raw, X_test_raw, y_train_raw, y_test_raw,
    transform_name="원본 (Raw)",
    scaler_type='standard'
)
all_results.append(results_raw)
all_histories['원본 (Raw)'] = history_raw

# 실험 2: 로그 변환 + StandardScaler
print("\n" + "🔬"*30)
# 로그 변환 적용 (원본 복원된 데이터에 적용)
X_train_log = np.log10(X_train_raw + 1)  # +1은 0 방지
X_test_log = np.log10(X_test_raw + 1)
y_train_log = np.log10(y_train_raw + 1)
y_test_log = np.log10(y_test_raw + 1)

# 역변환 함수 정의
def inverse_log(y):
    return (10 ** y) - 1

results_log, history_log = run_experiment(
    X_train_log, X_test_log, y_train_log, y_test_log,
    transform_name="로그 (Log10)",
    scaler_type='standard',
    need_inverse_transform=True,
    transform_func=inverse_log
)
all_results.append(results_log)
all_histories['로그 (Log10)'] = history_log

# 실험 3: sqrt 변환 + StandardScaler
print("\n" + "🔬"*30)
X_train_sqrt = np.sqrt(X_train_raw)
X_test_sqrt = np.sqrt(X_test_raw)
y_train_sqrt = np.sqrt(y_train_raw)
y_test_sqrt = np.sqrt(y_test_raw)

# 역변환 함수 정의
def inverse_sqrt(y):
    return y ** 2

results_sqrt, history_sqrt = run_experiment(
    X_train_sqrt, X_test_sqrt, y_train_sqrt, y_test_sqrt,
    transform_name="제곱근 (Sqrt)",
    scaler_type='standard',
    need_inverse_transform=True,
    transform_func=inverse_sqrt
)
all_results.append(results_sqrt)
all_histories['제곱근 (Sqrt)'] = history_sqrt

# 실험 4: 원본 데이터 + MinMaxScaler (비교용)
print("\n" + "🔬"*30)
results_raw_minmax, history_raw_minmax = run_experiment(
    X_train_raw, X_test_raw, y_train_raw, y_test_raw,
    transform_name="원본 (Raw)",
    scaler_type='minmax'
)
all_results.append(results_raw_minmax)
all_histories['원본 (MinMax)'] = history_raw_minmax

# ============================================
# 5. 결과 비교
# ============================================
print("\n\n" + "="*80)
print("📊 전체 실험 결과 비교")
print("="*80)

# DataFrame 생성
df_results = pd.DataFrame(all_results)

# 정렬 (MAE 기준)
df_results_sorted = df_results.sort_values('mae')

print("\n🏆 전체 성능 비교 (MAE 낮은 순)")
print("-"*80)
print(f"{'순위':<4} {'변환방법':<15} {'Scaler':<10} {'MAE':<10} {'RMSE':<10} {'R²':<8} {'MAPE':<8}")
print("-"*80)

for idx, row in df_results_sorted.iterrows():
    print(f"{idx+1:<4} {row['transform']:<15} {row['scaler']:<10} "
          f"{row['mae']:>7.2f}억 {row['rmse']:>7.2f}억 {row['r2']:>6.4f} {row['mape']:>6.2f}%")

# 구간별 성능 비교
print("\n\n📊 구간별 MAE 비교")
print("-"*80)
print(f"{'변환방법':<15} {'고매출(1000억+)':<18} {'중매출(100~1000)':<18} {'저매출(100억-)':<15}")
print("-"*80)

for idx, row in df_results_sorted.iterrows():
    print(f"{row['transform']:<15} {row['mae_high']:>10.2f}억 ({row['n_high']:>4}건) "
          f"{row['mae_mid']:>10.2f}억 ({row['n_mid']:>4}건) "
          f"{row['mae_low']:>10.2f}억 ({row['n_low']:>4}건)")

# ============================================
# 6. 시각화
# ============================================
print("\n\n📊 시각화 생성 중...")

import os
os.makedirs('did-dl2/images/experiments', exist_ok=True)

# 6-1. 성능 비교 바차트
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# MAE 비교
ax = axes[0, 0]
colors = ['#2ecc71' if i == df_results_sorted.index[0] else '#3498db' 
          for i in range(len(df_results_sorted))]
ax.barh(range(len(df_results_sorted)), df_results_sorted['mae'], color=colors)
ax.set_yticks(range(len(df_results_sorted)))
ax.set_yticklabels([f"{row['transform']} ({row['scaler']})" 
                     for _, row in df_results_sorted.iterrows()])
ax.set_xlabel('MAE (억원)', fontsize=12)
ax.set_title('MAE 비교 (낮을수록 좋음)', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

# R² 비교
ax = axes[0, 1]
colors = ['#2ecc71' if df_results_sorted.iloc[i]['r2'] == df_results_sorted['r2'].max() 
          else '#3498db' for i in range(len(df_results_sorted))]
ax.barh(range(len(df_results_sorted)), df_results_sorted['r2'], color=colors)
ax.set_yticks(range(len(df_results_sorted)))
ax.set_yticklabels([f"{row['transform']} ({row['scaler']})" 
                     for _, row in df_results_sorted.iterrows()])
ax.set_xlabel('R² (결정계수)', fontsize=12)
ax.set_title('R² 비교 (높을수록 좋음)', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

# MAPE 비교
ax = axes[1, 0]
colors = ['#2ecc71' if i == df_results_sorted['mape'].idxmin() else '#3498db' 
          for i in df_results_sorted.index]
ax.barh(range(len(df_results_sorted)), df_results_sorted['mape'], color=colors)
ax.set_yticks(range(len(df_results_sorted)))
ax.set_yticklabels([f"{row['transform']} ({row['scaler']})" 
                     for _, row in df_results_sorted.iterrows()])
ax.set_xlabel('MAPE (%)', fontsize=12)
ax.set_title('MAPE 비교 (낮을수록 좋음)', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

# 구간별 MAE 비교
ax = axes[1, 1]
x = np.arange(len(df_results_sorted))
width = 0.25

ax.barh(x - width, df_results_sorted['mae_high'], width, label='고매출(1000억+)', color='#e74c3c')
ax.barh(x, df_results_sorted['mae_mid'], width, label='중매출(100~1000)', color='#f39c12')
ax.barh(x + width, df_results_sorted['mae_low'], width, label='저매출(100억-)', color='#3498db')

ax.set_yticks(x)
ax.set_yticklabels([f"{row['transform']} ({row['scaler']})" 
                     for _, row in df_results_sorted.iterrows()])
ax.set_xlabel('MAE (억원)', fontsize=12)
ax.set_title('구간별 MAE 비교', fontsize=14, weight='bold')
ax.legend()
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('did-dl2/images/experiments/01_performance_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# 6-2. 학습 곡선 비교
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

for idx, (name, history) in enumerate(all_histories.items()):
    row = idx // 2
    col = idx % 2
    ax = axes[row, col]
    
    ax.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax.set_title(f'{name}', fontsize=14, weight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('did-dl2/images/experiments/02_learning_curves.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 시각화 저장 완료:")
print("   - images/experiments/01_performance_comparison.png")
print("   - images/experiments/02_learning_curves.png")

# ============================================
# 7. 결론 저장
# ============================================
print("\n\n" + "="*80)
print("📝 결론 작성 중...")
print("="*80)

# 최고 성능
best_mae = df_results_sorted.iloc[0]
best_r2 = df_results.loc[df_results['r2'].idxmax()]

conclusion = f"""
🔬 데이터 변환 방법 비교 실험 결과
{'='*80}

📊 실험 개요
- 총 실험 수: {len(all_results)}개
- 비교 변환: 원본, 로그, 제곱근
- 비교 스케일러: StandardScaler, MinMaxScaler
- 평가 지표: MAE, RMSE, R², MAPE

🏆 최고 성능 (MAE 기준)
- 변환 방법: {best_mae['transform']} + {best_mae['scaler'].upper()} Scaler
- MAE: {best_mae['mae']:.2f} 억원
- RMSE: {best_mae['rmse']:.2f} 억원
- R²: {best_mae['r2']:.4f}
- MAPE: {best_mae['mape']:.2f}%
- 학습 Epoch: {best_mae['epochs']}

🏆 최고 설명력 (R² 기준)
- 변환 방법: {best_r2['transform']} + {best_r2['scaler'].upper()} Scaler
- R²: {best_r2['r2']:.4f}
- MAE: {best_r2['mae']:.2f} 억원

📊 전체 순위 (MAE 기준)
{'-'*80}
"""

for idx, (_, row) in enumerate(df_results_sorted.iterrows(), 1):
    conclusion += f"{idx}. {row['transform']:<15} ({row['scaler']:<8}): MAE {row['mae']:>7.2f}억, R² {row['r2']:.4f}\n"

conclusion += f"""
{'-'*80}

📌 주요 발견

1. 전체 성능 비교
"""

# MAE 차이 계산
mae_diff = df_results_sorted.iloc[-1]['mae'] - df_results_sorted.iloc[0]['mae']
mae_diff_pct = (mae_diff / df_results_sorted.iloc[0]['mae']) * 100

conclusion += f"""
   - 최고 vs 최저 MAE 차이: {mae_diff:.2f}억원 ({mae_diff_pct:.1f}%)
   - R² 범위: {df_results['r2'].min():.4f} ~ {df_results['r2'].max():.4f}
"""

# 로그 vs 원본 비교
log_result = df_results[df_results['transform'] == '로그 (Log10)'].iloc[0]
raw_result = df_results[(df_results['transform'] == '원본 (Raw)') & 
                        (df_results['scaler'] == 'standard')].iloc[0]

conclusion += f"""
2. 로그 변환 vs 원본 데이터
   - 로그 MAE: {log_result['mae']:.2f}억
   - 원본 MAE: {raw_result['mae']:.2f}억
   - 차이: {abs(log_result['mae'] - raw_result['mae']):.2f}억
   - {'✅ 로그 변환이 더 좋음' if log_result['mae'] < raw_result['mae'] else '⚠️ 원본 데이터가 더 좋음'}
"""

conclusion += f"""
3. 구간별 성능 (최고 성능 기준)
   - 고매출(1000억+): {best_mae['mae_high']:.2f}억 (샘플 {best_mae['n_high']:,}개)
   - 중매출(100~1000): {best_mae['mae_mid']:.2f}억 (샘플 {best_mae['n_mid']:,}개)
   - 저매출(100억-): {best_mae['mae_low']:.2f}억 (샘플 {best_mae['n_low']:,}개)

💡 결론 및 권장사항
{'-'*80}
"""

if best_mae['transform'] == '로그 (Log10)':
    conclusion += """
✅ 로그 변환 권장
   - 전체 MAE가 가장 낮음
   - 비율 기반 학습에 유리
   - 극단값의 영향을 완화
   - 기울기 안정성 우수
"""
elif best_mae['transform'] == '원본 (Raw)':
    conclusion += """
✅ 원본 데이터 권장
   - 전체 MAE가 가장 낮음
   - 절대값 예측에 유리
   - 대형 매출 차이 보존
   - 해석이 직관적
   - StandardScaler만으로 충분
"""
else:
    conclusion += f"""
✅ {best_mae['transform']} 권장
   - 전체 MAE가 가장 낮음
   - 로그와 원본의 중간 특성
"""

conclusion += f"""

⚠️ 유의사항
   - 비즈니스 목적에 따라 선택 필요
   - 비율 예측 목적: 로그 변환 고려
   - 절대값 예측 목적: 원본 또는 약한 변환 고려
   - 구간별 성능도 함께 검토 필요

📈 향후 개선 방향
   1. Box-Cox 변환 추가 실험
   2. 앙상블 방법 고려 (여러 변환의 평균)
   3. 매출 구간별로 다른 변환 적용
   4. Hybrid 접근 (저매출은 원본, 고매출은 로그 등)

{'='*80}
실험 완료 시간: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}
"""

print(conclusion)

# 저장
os.makedirs('report', exist_ok=True)
with open('did-dl2/report/transformation_comparison.txt', 'w', encoding='utf-8') as f:
    f.write(conclusion)

# CSV 저장
df_results_sorted.to_csv('did-dl2/report/transformation_results.csv', index=False, encoding='utf-8-sig')

print("\n✅ 보고서 저장 완료:")
print("   - report/transformation_comparison.txt")
print("   - report/transformation_results.csv")

print("\n\n" + "="*80)
print("🎉 실험 완료!")
print("="*80)
print("\n📂 생성된 파일:")
print("   1. images/experiments/01_performance_comparison.png - 성능 비교 차트")
print("   2. images/experiments/02_learning_curves.png - 학습 곡선")
print("   3. report/transformation_comparison.txt - 상세 결과 보고서")
print("   4. report/transformation_results.csv - 결과 데이터")