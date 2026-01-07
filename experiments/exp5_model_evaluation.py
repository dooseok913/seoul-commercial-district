"""
📊 모델 평가 및 분석
- 성능 지표 계산 (MAE, RMSE, R², MAPE)
- Failure Case 분석
- 구간별 성능 분석
- 업종별 성능 분석
- 잔차 분석
- 시각화
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("="*80)
print("📊 모델 평가 및 상세 분석")
print("="*80)

# ============================================
# 1. 데이터 및 모델 로드
# ============================================
print("\n📂 1단계: 데이터 및 모델 로드")
print("-"*80)

try:
    # 데이터 로드
    X_train = np.load('data/X_train.npy')
    X_val = np.load('data/X_val.npy')
    X_test = np.load('data/X_test.npy')
    y_train = np.load('data/y_train.npy')
    y_val = np.load('data/y_val.npy')
    y_test = np.load('data/y_test.npy')
    
    # 메타데이터 로드
    scaler = joblib.load('models/scaler.pkl')
    transform_info = joblib.load('models/transform_info.pkl')
    
    # 원본 데이터 로드 (구/업종 정보 포함)
    # 원본 데이터 로드 (구/업종 정보 포함)
    # 여러 가능한 파일명 시도
    data_files = [
        'data/processed_sales_data.csv',
        'data/processed_data.csv',
        'data/sales_data_processed.csv',
        'data/seoul_sales_data.csv'
    ]
    
    df_processed = None
    for data_file in data_files:
        try:
            df_processed = pd.read_csv(data_file)
            print(f"✅ 원본 데이터 로드: {data_file}")
            print(f"   - 컬럼: {', '.join(list(df_processed.columns)[:5])}...")
            break
        except:
            continue
    
    if df_processed is None:
        print("⚠️ 원본 데이터를 찾을 수 없습니다. Failure Case 분석 제한됨.")
        df_processed = pd.DataFrame()  # 빈 DataFrame
    
    print(f"✅ 데이터 로드 완료")
    print(f"   - Test 샘플 수: {len(X_test):,}개")
    print(f"   - 변환 방법: {transform_info['method']}")
    
except Exception as e:
    print(f"❌ 데이터 로드 실패: {e}")
    exit(1)

try:
    # 모델 로드 (여러 가능한 파일명 시도)
    from tensorflow import keras
    
    model_paths = [
        'models/best_model_sqrt.keras',
        'models/final_model_sqrt.keras',
        'models/lstm_model_sqrt.keras',
        'models/lstm_model.h5'
    ]
    
    model = None
    for model_path in model_paths:
        try:
            model = keras.models.load_model(model_path)
            print(f"✅ 모델 로드 완료: {model_path}")
            print(f"   - 파라미터 수: {model.count_params():,}개")
            break
        except:
            continue
    
    if model is None:
        raise FileNotFoundError("모델 파일을 찾을 수 없습니다!")
    
except Exception as e:
    print(f"❌ 모델 로드 실패: {e}")
    print(f"\n💡 사용 가능한 모델 파일:")
    import os
    if os.path.exists('models'):
        for f in os.listdir('models'):
            if f.endswith('.keras') or f.endswith('.h5'):
                print(f"   - models/{f}")
    exit(1)

# ============================================
# 2. 예측 및 역변환
# ============================================
print("\n🔮 2단계: 예측 수행")
print("-"*80)

# 예측
y_pred_train_scaled = model.predict(X_train, verbose=0).ravel()
y_pred_val_scaled = model.predict(X_val, verbose=0).ravel()
y_pred_test_scaled = model.predict(X_test, verbose=0).ravel()

# 역변환 함수
def inverse_transform(y_scaled):
    """스케일링 + 제곱근 변환 역변환"""
    # 1. StandardScaler 역변환
    y_sqrt = scaler.inverse_transform(y_scaled.reshape(-1, 1)).ravel()
    # 2. 제곱근 역변환
    y_original = y_sqrt ** 2
    return y_original

# 원본 스케일로 역변환
y_train_original = inverse_transform(y_train)
y_val_original = inverse_transform(y_val)
y_test_original = inverse_transform(y_test)

y_pred_train = inverse_transform(y_pred_train_scaled)
y_pred_val = inverse_transform(y_pred_val_scaled)
y_pred_test = inverse_transform(y_pred_test_scaled)

print(f"✅ 예측 완료 및 역변환 완료")

# ============================================
# 3. 성능 지표 계산
# ============================================
print("\n📊 3단계: 성능 지표 계산")
print("-"*80)

UNIT = 1e8  # 억 단위

def calculate_metrics(y_true, y_pred, dataset_name):
    """성능 지표 계산"""
    mae = mean_absolute_error(y_true, y_pred) / UNIT
    rmse = np.sqrt(mean_squared_error(y_true, y_pred)) / UNIT
    r2 = r2_score(y_true, y_pred)
    
    # MAPE (0으로 나누는 것 방지)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    
    # 중앙값 절대 오차
    median_ae = np.median(np.abs(y_true - y_pred)) / UNIT
    
    return {
        'dataset': dataset_name,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape,
        'median_ae': median_ae
    }

# 각 데이터셋별 성능
metrics_train = calculate_metrics(y_train_original, y_pred_train, 'Train')
metrics_val = calculate_metrics(y_val_original, y_pred_val, 'Validation')
metrics_test = calculate_metrics(y_test_original, y_pred_test, 'Test')

# 결과 출력
print("\n전체 성능:")
print("-"*80)
print(f"{'Dataset':<12} {'MAE':<12} {'RMSE':<12} {'R²':<10} {'MAPE':<10} {'Median AE':<12}")
print("-"*80)

for metrics in [metrics_train, metrics_val, metrics_test]:
    print(f"{metrics['dataset']:<12} "
          f"{metrics['mae']:>8.2f}억 "
          f"{metrics['rmse']:>8.2f}억 "
          f"{metrics['r2']:>8.4f} "
          f"{metrics['mape']:>7.2f}% "
          f"{metrics['median_ae']:>8.2f}억")

# Train/Val/Test 차이 분석
print(f"\n💡 과적합/과소적합 검증:")
print(f"   - Train MAE: {metrics_train['mae']:.2f}억")
print(f"   - Val MAE:   {metrics_val['mae']:.2f}억")
print(f"   - Test MAE:  {metrics_test['mae']:.2f}억")

gap = metrics_test['mae'] - metrics_train['mae']
if abs(gap) < 2:
    print(f"   ✅ 적절한 일반화 (차이: {gap:.2f}억)")
elif gap > 0:
    print(f"   ⚠️ 약간의 과적합 경향 (차이: {gap:.2f}억)")
else:
    print(f"   ⚠️ 과소적합 가능성 (차이: {gap:.2f}억)")

# ============================================
# 4. 구간별 성능 분석
# ============================================
print("\n📊 4단계: 구간별 성능 분석")
print("-"*80)

# 매출 구간 정의
def categorize_sales(y):
    """매출 구간 분류"""
    categories = []
    for val in y:
        if val < 100e8:
            categories.append('저매출(~100억)')
        elif val < 1000e8:
            categories.append('중매출(100~1000억)')
        else:
            categories.append('고매출(1000억~)')
    return np.array(categories)

# Test 데이터 구간 분류
test_categories = categorize_sales(y_test_original)

# 구간별 성능 계산
print("\nTest 데이터 구간별 성능:")
print("-"*80)
print(f"{'구간':<20} {'샘플 수':<10} {'MAE':<12} {'RMSE':<12} {'R²':<10} {'MAPE':<10}")
print("-"*80)

segment_results = []

for category in ['저매출(~100억)', '중매출(100~1000억)', '고매출(1000억~)']:
    mask = test_categories == category
    n_samples = mask.sum()
    
    if n_samples > 0:
        y_true_seg = y_test_original[mask]
        y_pred_seg = y_pred_test[mask]
        
        mae = mean_absolute_error(y_true_seg, y_pred_seg) / UNIT
        rmse = np.sqrt(mean_squared_error(y_true_seg, y_pred_seg)) / UNIT
        r2 = r2_score(y_true_seg, y_pred_seg)
        mape = np.mean(np.abs((y_true_seg - y_pred_seg) / (y_true_seg + 1e-10))) * 100
        
        print(f"{category:<20} {n_samples:<10} {mae:>8.2f}억 {rmse:>8.2f}억 {r2:>8.4f} {mape:>7.2f}%")
        
        segment_results.append({
            'segment': category,
            'n_samples': n_samples,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape
        })

# ============================================
# 5. Failure Case 분석
# ============================================
print("\n" + "="*80)
print("🔍 5단계: Failure Case 분석 (오차 큰 샘플 TOP 10)")
print("="*80)

# 절대 오차 계산
abs_errors = np.abs(y_test_original - y_pred_test)

# 상대 오차 계산 (MAPE)
relative_errors = np.abs((y_test_original - y_pred_test) / (y_test_original + 1e-10)) * 100

# TOP 10 Failure Cases (절대 오차 기준)
failure_indices = np.argsort(abs_errors)[-10:][::-1]

# Test 데이터의 원본 인덱스 복원
test_start_idx = len(X_train) + len(X_val)
original_indices = np.arange(test_start_idx, test_start_idx + len(X_test))

print("\nTOP 10 Failure Cases (절대 오차 기준):")
print("-"*100)
print(f"{'순위':<4} {'실제값':<12} {'예측값':<12} {'절대오차':<12} {'상대오차(%)':<12} {'구/업종':<30}")
print("-"*100)

failure_cases = []

for rank, idx in enumerate(failure_indices, 1):
    y_true = y_test_original[idx]
    y_pred = y_pred_test[idx]
    abs_err = abs_errors[idx]
    rel_err = relative_errors[idx]
    
    # 원본 데이터에서 구/업종 정보 찾기
    orig_idx = original_indices[idx]
    
    # 해당 인덱스의 구/업종 정보
    if orig_idx < len(df_processed):
        row = df_processed.iloc[orig_idx]
        
        # 컬럼명 확인 (여러 가능한 이름 시도)
        signgu_col = None
        industry_col = None
        
        # 구 이름 컬럼 찾기
        for col in ['SIGNGU_NM', 'signgu_nm', 'SIGNGU', 'signgu', '자치구', '구']:
            if col in df_processed.columns:
                signgu_col = col
                break
        
        # 업종 컬럼 찾기
        for col in ['SVC_INDUTY_NM', 'svc_induty_nm', 'INDUTY_NM', 'induty_nm', '업종', '서비스업종']:
            if col in df_processed.columns:
                industry_col = col
                break
        
        # 정보 조합
        if signgu_col and industry_col:
            location = f"{row[signgu_col]}/{row[industry_col]}"
        elif signgu_col:
            location = f"{row[signgu_col]}/업종정보없음"
        elif industry_col:
            location = f"구정보없음/{row[industry_col]}"
        else:
            location = "정보 없음"
    else:
        location = "정보 없음"
    
    print(f"{rank:<4} "
          f"{y_true/UNIT:>8.2f}억 "
          f"{y_pred/UNIT:>8.2f}억 "
          f"{abs_err/UNIT:>8.2f}억 "
          f"{rel_err:>10.2f}% "
          f"{location:<30}")
    
    failure_cases.append({
        'rank': rank,
        'actual': y_true / UNIT,
        'predicted': y_pred / UNIT,
        'abs_error': abs_err / UNIT,
        'rel_error': rel_err,
        'location': location,
        'category': test_categories[idx]
    })

# Failure Case 패턴 분석
print(f"\n💡 Failure Case 패턴 분석:")
print("-"*80)

df_failures = pd.DataFrame(failure_cases)

# 구간별 분포
print("\n구간별 Failure Case 분포:")
for category in df_failures['category'].unique():
    count = (df_failures['category'] == category).sum()
    print(f"   - {category}: {count}건")

# 평균 오차
print(f"\nFailure Cases 평균 오차:")
print(f"   - 평균 절대 오차: {df_failures['abs_error'].mean():.2f}억")
print(f"   - 평균 상대 오차: {df_failures['rel_error'].mean():.2f}%")

# 과대/과소 예측 분석
over_pred = (df_failures['predicted'] > df_failures['actual']).sum()
under_pred = (df_failures['predicted'] < df_failures['actual']).sum()

print(f"\n과대/과소 예측:")
print(f"   - 과대 예측: {over_pred}건 ({over_pred/10*100:.0f}%)")
print(f"   - 과소 예측: {under_pred}건 ({under_pred/10*100:.0f}%)")

# ============================================
# 6. 업종별 성능 분석 (상위 10개 업종)
# ============================================
print("\n" + "="*80)
print("📊 6단계: 업종별 성능 분석 (샘플 수 상위 10개)")
print("="*80)

# Test 데이터의 업종 정보 추출
test_industries = []

# 업종 컬럼명 찾기
industry_col = None
for col in ['SVC_INDUTY_NM', 'svc_induty_nm', 'INDUTY_NM', 'induty_nm', '업종', '서비스업종']:
    if col in df_processed.columns:
        industry_col = col
        break

for i in range(len(X_test)):
    orig_idx = test_start_idx + i
    if orig_idx < len(df_processed) and industry_col:
        test_industries.append(df_processed.iloc[orig_idx][industry_col])
    else:
        test_industries.append('기타')

test_industries = np.array(test_industries)

# 업종별 샘플 수 계산
industry_counts = pd.Series(test_industries).value_counts()
top_industries = industry_counts.head(10).index

print(f"\n상위 10개 업종별 성능:")
print("-"*100)
print(f"{'업종':<30} {'샘플':<8} {'MAE':<12} {'RMSE':<12} {'R²':<10} {'MAPE':<10}")
print("-"*100)

industry_results = []

for industry in top_industries:
    mask = test_industries == industry
    n_samples = mask.sum()
    
    if n_samples >= 5:  # 최소 5개 이상만 분석
        y_true_ind = y_test_original[mask]
        y_pred_ind = y_pred_test[mask]
        
        mae = mean_absolute_error(y_true_ind, y_pred_ind) / UNIT
        rmse = np.sqrt(mean_squared_error(y_true_ind, y_pred_ind)) / UNIT
        r2 = r2_score(y_true_ind, y_pred_ind) if n_samples > 1 else 0
        mape = np.mean(np.abs((y_true_ind - y_pred_ind) / (y_true_ind + 1e-10))) * 100
        
        print(f"{industry:<30} {n_samples:<8} {mae:>8.2f}억 {rmse:>8.2f}억 {r2:>8.4f} {mape:>7.2f}%")
        
        industry_results.append({
            'industry': industry,
            'n_samples': n_samples,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape
        })

# ============================================
# 7. 잔차 분석
# ============================================
print("\n" + "="*80)
print("📊 7단계: 잔차 분석")
print("="*80)

residuals = y_test_original - y_pred_test

print(f"\n잔차 통계:")
print(f"   - 평균: {np.mean(residuals) / UNIT:.2f}억")
print(f"   - 표준편차: {np.std(residuals) / UNIT:.2f}억")
print(f"   - 중앙값: {np.median(residuals) / UNIT:.2f}억")
print(f"   - 최소값: {np.min(residuals) / UNIT:.2f}억")
print(f"   - 최대값: {np.max(residuals) / UNIT:.2f}억")

# 정규성 검정 (Shapiro-Wilk)
from scipy import stats as scipy_stats
if len(residuals) < 5000:  # 샘플 수 제한
    statistic, p_value = scipy_stats.shapiro(residuals[:5000])
    print(f"\n정규성 검정 (Shapiro-Wilk):")
    print(f"   - Statistic: {statistic:.4f}")
    print(f"   - p-value: {p_value:.4f}")
    if p_value > 0.05:
        print(f"   → 잔차가 정규분포를 따름 (p > 0.05)")
    else:
        print(f"   → 잔차가 정규분포를 따르지 않음 (p ≤ 0.05)")

# ============================================
# 8. 시각화
# ============================================
print("\n📊 8단계: 시각화 생성")
print("-"*80)

os.makedirs('images', exist_ok=True)

# 8-1. 성능 비교 (Train/Val/Test)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# MAE 비교
ax = axes[0, 0]
datasets = ['Train', 'Validation', 'Test']
maes = [metrics_train['mae'], metrics_val['mae'], metrics_test['mae']]
colors = ['#3498db', '#2ecc71', '#e74c3c']
bars = ax.bar(datasets, maes, color=colors, edgecolor='black', linewidth=1.5)
ax.set_ylabel('MAE (억원)', fontsize=12, weight='bold')
ax.set_title('데이터셋별 MAE 비교', fontsize=14, weight='bold')
ax.grid(axis='y', alpha=0.3)

for i, (bar, mae) in enumerate(zip(bars, maes)):
    ax.text(bar.get_x() + bar.get_width()/2, mae, f'{mae:.2f}억', 
            ha='center', va='bottom', fontsize=11, weight='bold')

# 구간별 성능
ax = axes[0, 1]
df_segments = pd.DataFrame(segment_results)
x_pos = np.arange(len(df_segments))
bars = ax.barh(x_pos, df_segments['mae'], color='#3498db', edgecolor='black', linewidth=1.5)
ax.set_yticks(x_pos)
ax.set_yticklabels(df_segments['segment'])
ax.set_xlabel('MAE (억원)', fontsize=12, weight='bold')
ax.set_title('구간별 MAE', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

for i, (idx, row) in enumerate(df_segments.iterrows()):
    ax.text(row['mae'], i, f"  {row['mae']:.2f}억 (n={row['n_samples']})", 
            va='center', fontsize=10, weight='bold')

# 업종별 성능 (상위 5개)
ax = axes[1, 0]
if industry_results:
    df_industries = pd.DataFrame(industry_results).sort_values('mae').head(5)
    x_pos = np.arange(len(df_industries))
    bars = ax.barh(x_pos, df_industries['mae'], color='#2ecc71', edgecolor='black', linewidth=1.5)
    ax.set_yticks(x_pos)
    ax.set_yticklabels([ind[:20] + '...' if len(ind) > 20 else ind for ind in df_industries['industry']])
    ax.set_xlabel('MAE (억원)', fontsize=12, weight='bold')
    ax.set_title('업종별 MAE (상위 5개, 낮은 순)', fontsize=14, weight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    
    for i, (idx, row) in enumerate(df_industries.iterrows()):
        ax.text(row['mae'], i, f"  {row['mae']:.2f}억", 
                va='center', fontsize=10, weight='bold')

# MAPE 비교
ax = axes[1, 1]
mapes = [metrics_train['mape'], metrics_val['mape'], metrics_test['mape']]
bars = ax.bar(datasets, mapes, color=colors, edgecolor='black', linewidth=1.5)
ax.set_ylabel('MAPE (%)', fontsize=12, weight='bold')
ax.set_title('데이터셋별 MAPE 비교', fontsize=14, weight='bold')
ax.grid(axis='y', alpha=0.3)

for i, (bar, mape) in enumerate(zip(bars, mapes)):
    ax.text(bar.get_x() + bar.get_width()/2, mape, f'{mape:.2f}%', 
            ha='center', va='bottom', fontsize=11, weight='bold')

plt.tight_layout()
plt.savefig('images/11_performance_summary_sqrt.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 성능 요약 저장: images/11_performance_summary_sqrt.png")

# 8-2. 실제 vs 예측
fig = plt.figure(figsize=(18, 6))

# Scatter plot
ax1 = plt.subplot(131)
ax1.scatter(y_test_original/UNIT, y_pred_test/UNIT, alpha=0.5, s=30, c='#3498db', edgecolors='black', linewidth=0.5)
ax1.plot([0, y_test_original.max()/UNIT], [0, y_test_original.max()/UNIT], 
         'r--', linewidth=2, label='Perfect Prediction')
ax1.set_xlabel('실제 매출 (억원)', fontsize=12, weight='bold')
ax1.set_ylabel('예측 매출 (억원)', fontsize=12, weight='bold')
ax1.set_title(f'실제 vs 예측 (Test Set)\nMAE: {metrics_test["mae"]:.2f}억, R²: {metrics_test["r2"]:.4f}', 
              fontsize=14, weight='bold')
ax1.legend(fontsize=10)
ax1.grid(alpha=0.3)

# 오차 히스토그램
ax2 = plt.subplot(132)
errors_in_billion = residuals / UNIT
ax2.hist(errors_in_billion, bins=50, color='#e74c3c', alpha=0.7, edgecolor='black', linewidth=1)
ax2.axvline(0, color='black', linestyle='--', linewidth=2, label='Zero Error')
ax2.set_xlabel('예측 오차 (억원)', fontsize=12, weight='bold')
ax2.set_ylabel('빈도', fontsize=12, weight='bold')
ax2.set_title(f'예측 오차 분포\n평균: {np.mean(errors_in_billion):.2f}억, 표준편차: {np.std(errors_in_billion):.2f}억', 
              fontsize=14, weight='bold')
ax2.legend(fontsize=10)
ax2.grid(alpha=0.3)

# 잔차 vs 예측값
ax3 = plt.subplot(133)
ax3.scatter(y_pred_test/UNIT, residuals/UNIT, alpha=0.5, s=30, c='#2ecc71', edgecolors='black', linewidth=0.5)
ax3.axhline(0, color='black', linestyle='--', linewidth=2)
ax3.set_xlabel('예측값 (억원)', fontsize=12, weight='bold')
ax3.set_ylabel('잔차 (억원)', fontsize=12, weight='bold')
ax3.set_title('잔차 vs 예측값\n(이분산성 검사)', fontsize=14, weight='bold')
ax3.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/11_actual_vs_predicted_sqrt.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 실제 vs 예측 저장: images/11_actual_vs_predicted_sqrt.png")

# 8-3. Failure Cases
fig, axes = plt.subplots(2, 1, figsize=(16, 10))

# TOP 10
ax1 = axes[0]
x_labels = [f"#{i+1}\n{fc['location'][:15]}" for i, fc in enumerate(failure_cases)]
x_pos = np.arange(len(failure_cases))

width = 0.35
bars1 = ax1.bar(x_pos - width/2, [fc['actual'] for fc in failure_cases], 
                width, label='실제값', color='#3498db', edgecolor='black', linewidth=1.5)
bars2 = ax1.bar(x_pos + width/2, [fc['predicted'] for fc in failure_cases], 
                width, label='예측값', color='#e74c3c', edgecolor='black', linewidth=1.5)

ax1.set_xlabel('Failure Case', fontsize=12, weight='bold')
ax1.set_ylabel('매출 (억원)', fontsize=12, weight='bold')
ax1.set_title('TOP 10 Failure Cases: 실제 vs 예측', fontsize=14, weight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
ax1.legend(fontsize=11)
ax1.grid(axis='y', alpha=0.3)

# 오차 크기
ax2 = axes[1]
colors_fc = ['#e74c3c' if fc['rel_error'] > 50 else '#f39c12' if fc['rel_error'] > 20 else '#2ecc71' 
             for fc in failure_cases]
bars = ax2.bar(x_pos, [fc['abs_error'] for fc in failure_cases], 
               color=colors_fc, edgecolor='black', linewidth=1.5)
ax2.set_xlabel('Failure Case', fontsize=12, weight='bold')
ax2.set_ylabel('절대 오차 (억원)', fontsize=12, weight='bold')
ax2.set_title('TOP 10 Failure Cases: 오차 크기', fontsize=14, weight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
ax2.grid(axis='y', alpha=0.3)

for i, fc in enumerate(failure_cases):
    ax2.text(i, fc['abs_error'], f"{fc['abs_error']:.1f}억\n({fc['rel_error']:.0f}%)", 
             ha='center', va='bottom', fontsize=8, weight='bold')

plt.tight_layout()
plt.savefig('images/12_failure_cases_sqrt.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Failure Cases 저장: images/12_failure_cases_sqrt.png")

# 8-4. 잔차 분석
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# QQ Plot
ax1 = axes[0]
scipy_stats.probplot(residuals, dist="norm", plot=ax1)
ax1.set_title('Q-Q Plot (정규성 검정)', fontsize=14, weight='bold')
ax1.grid(alpha=0.3)

# 잔차 히스토그램
ax2 = axes[1]
n, bins, patches = ax2.hist(residuals/UNIT, bins=50, density=True, 
                             color='#3498db', alpha=0.7, edgecolor='black', linewidth=1)

mu = np.mean(residuals/UNIT)
sigma = np.std(residuals/UNIT)
x = np.linspace(residuals.min()/UNIT, residuals.max()/UNIT, 100)
ax2.plot(x, scipy_stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='정규분포')

ax2.axvline(0, color='black', linestyle='--', linewidth=2, label='Zero')
ax2.set_xlabel('잔차 (억원)', fontsize=12, weight='bold')
ax2.set_ylabel('밀도', fontsize=12, weight='bold')
ax2.set_title(f'잔차 분포\nμ={mu:.2f}억, σ={sigma:.2f}억', fontsize=14, weight='bold')
ax2.legend(fontsize=11)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/11_residual_analysis_sqrt.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 잔차 분석 저장: images/11_residual_analysis_sqrt.png")

# ============================================
# 9. 보고서 작성
# ============================================
print("\n📝 9단계: 평가 보고서 작성")
print("-"*80)

os.makedirs('report', exist_ok=True)

report = f"""
📊 모델 평가 최종 보고서
{'='*80}

1. 전체 성능
{'-'*80}

{'Dataset':<12} {'MAE':<12} {'RMSE':<12} {'R²':<10} {'MAPE':<10}
{'-'*80}
Train        {metrics_train['mae']:>8.2f}억 {metrics_train['rmse']:>8.2f}억 {metrics_train['r2']:>8.4f} {metrics_train['mape']:>7.2f}%
Validation   {metrics_val['mae']:>8.2f}억 {metrics_val['rmse']:>8.2f}억 {metrics_val['r2']:>8.4f} {metrics_val['mape']:>7.2f}%
Test         {metrics_test['mae']:>8.2f}억 {metrics_test['rmse']:>8.2f}억 {metrics_test['r2']:>8.4f} {metrics_test['mape']:>7.2f}%

💡 일반화 성능:
   - Train vs Test MAE 차이: {gap:.2f}억
   - {'✅ 적절한 일반화' if abs(gap) < 2 else '⚠️ 과적합 경향' if gap > 0 else '⚠️ 과소적합'}

2. 구간별 성능
{'-'*80}

"""

for result in segment_results:
    report += f"{result['segment']:<20} (n={result['n_samples']:<4}): MAE {result['mae']:>7.2f}억, R² {result['r2']:.4f}\n"

report += f"""

3. TOP 10 Failure Cases
{'-'*80}

순위  실제값      예측값      절대오차    상대오차(%)  구/업종
{'-'*80}
"""

for fc in failure_cases:
    report += f"{fc['rank']:<4} {fc['actual']:>8.2f}억 {fc['predicted']:>8.2f}억 "
    report += f"{fc['abs_error']:>8.2f}억 {fc['rel_error']:>10.2f}% {fc['location']:<30}\n"

report += f"""

💡 Failure Case 패턴:
   - 평균 절대 오차: {df_failures['abs_error'].mean():.2f}억
   - 평균 상대 오차: {df_failures['rel_error'].mean():.2f}%
   - 과대 예측: {over_pred}건
   - 과소 예측: {under_pred}건

{'='*80}
평가 완료: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}
"""

print(report)

with open('report/evaluation_report_sqrt.txt', 'w', encoding='utf-8') as f:
    f.write(report)

df_failures.to_csv('report/failure_cases_sqrt.csv', index=False, encoding='utf-8-sig')

print("\n✅ 보고서 저장 완료")
print("\n" + "="*80)
print("🎉 평가 완료!")
print("="*80)