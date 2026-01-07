import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 1. 데이터 로드
# ============================================
print("="*70)
print("📊 EDA - 탐색적 데이터 분석")
print("="*70)

df = pd.read_csv("data/raw_sales_data.csv")

print(f"\n1️⃣ 데이터 기본 정보")
print("-"*70)
print(f"전체 행 수: {len(df):,}")
print(f"컬럼 수: {len(df.columns)}")
print(f"분기 범위: {df['STDR_YYQU_CD'].min()} ~ {df['STDR_YYQU_CD'].max()}")
print(f"자치구 수: {df['SIGNGU_CD_NM'].nunique()}")
print(f"업종 수: {df['SVC_INDUTY_CD_NM'].nunique()}")

# ============================================
# 2. 결측치 확인
# ============================================
print(f"\n2️⃣ 결측치 현황")
print("-"*70)

missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    '결측치 개수': missing[missing > 0],
    '결측치 비율(%)': missing_pct[missing > 0]
}).sort_values('결측치 비율(%)', ascending=False)

if len(missing_df) > 0:
    print(missing_df)
else:
    print("✅ 결측치 없음!")

# ============================================
# 3. 매출 금액 기초 통계
# ============================================
print(f"\n3️⃣ 매출 금액 기초 통계")
print("-"*70)

# 숫자형 변환
df['THSMON_SELNG_AMT'] = pd.to_numeric(df['THSMON_SELNG_AMT'], errors='coerce')
df['THSMON_SELNG_CO'] = pd.to_numeric(df['THSMON_SELNG_CO'], errors='coerce')

UNIT = 1e8  # 억원

stats = df['THSMON_SELNG_AMT'].describe() / UNIT
print(f"평균: {stats['mean']:.2f} 억원")
print(f"중앙값: {stats['50%']:.2f} 억원")
print(f"최소값: {stats['min']:.2f} 억원")
print(f"최대값: {stats['max']:.2f} 억원")
print(f"표준편차: {stats['std']:.2f} 억원")

# ============================================
# 4. 자치구별 매출 분석
# ============================================
print(f"\n4️⃣ 자치구별 평균 매출 TOP 10")
print("-"*70)

signgu_sales = df.groupby('SIGNGU_CD_NM')['THSMON_SELNG_AMT'].mean().sort_values(ascending=False)
for i, (signgu, sales) in enumerate(signgu_sales.head(10).items(), 1):
    print(f"{i:2d}. {signgu:8s}: {sales/UNIT:>8.2f} 억원")

# ============================================
# 5. 업종별 매출 분석
# ============================================
print(f"\n5️⃣ 업종별 평균 매출 TOP 10")
print("-"*70)

induty_sales = df.groupby('SVC_INDUTY_CD_NM')['THSMON_SELNG_AMT'].mean().sort_values(ascending=False)
for i, (induty, sales) in enumerate(induty_sales.head(10).items(), 1):
    print(f"{i:2d}. {induty:15s}: {sales/UNIT:>8.2f} 억원")

# ============================================
# 6. 시각화
# ============================================
import os
os.makedirs("images", exist_ok=True)

# 6-1. 매출 분포
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 전체 분포
axes[0].hist(df['THSMON_SELNG_AMT'] / UNIT, bins=50, alpha=0.7, edgecolor='black')
axes[0].set_title('매출 금액 전체 분포', fontsize=14, weight='bold')
axes[0].set_xlabel('매출 금액 (억원)', fontsize=12)
axes[0].set_ylabel('빈도', fontsize=12)
axes[0].grid(alpha=0.3)

# 로그 스케일
log_data = np.log10(df['THSMON_SELNG_AMT'].replace(0, np.nan).dropna())
axes[1].hist(log_data, bins=50, alpha=0.7, edgecolor='black', color='coral')
axes[1].set_title('매출 금액 분포 (로그 스케일)', fontsize=14, weight='bold')
axes[1].set_xlabel('log10(매출 금액)', fontsize=12)
axes[1].set_ylabel('빈도', fontsize=12)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('images/01_sales_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 6-2. 자치구별 매출 비교
fig, ax = plt.subplots(figsize=(12, 6))

top10_signgu = signgu_sales.head(10)
ax.barh(range(len(top10_signgu)), top10_signgu.values / UNIT, color='steelblue')
ax.set_yticks(range(len(top10_signgu)))
ax.set_yticklabels(top10_signgu.index)
ax.set_xlabel('평균 매출 (억원)', fontsize=12)
ax.set_title('자치구별 평균 매출 TOP 10', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('images/02_signgu_sales.png', dpi=300, bbox_inches='tight')
plt.close()

# 6-3. 업종별 매출 비교
fig, ax = plt.subplots(figsize=(12, 6))

top10_induty = induty_sales.head(10)
ax.barh(range(len(top10_induty)), top10_induty.values / UNIT, color='coral')
ax.set_yticks(range(len(top10_induty)))
ax.set_yticklabels(top10_induty.index)
ax.set_xlabel('평균 매출 (억원)', fontsize=12)
ax.set_title('업종별 평균 매출 TOP 10', fontsize=14, weight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('images/03_industry_sales.png', dpi=300, bbox_inches='tight')
plt.close()

# 6-4. 시계열 트렌드 (전체 평균)
fig, ax = plt.subplots(figsize=(14, 6))

time_series = df.groupby('STDR_YYQU_CD')['THSMON_SELNG_AMT'].mean() / UNIT
ax.plot(time_series.index, time_series.values, marker='o', linewidth=2, markersize=8)
ax.set_title('시간에 따른 평균 매출 추이', fontsize=14, weight='bold')
ax.set_xlabel('분기', fontsize=12)
ax.set_ylabel('평균 매출 (억원)', fontsize=12)
ax.grid(alpha=0.3)

# X축 레이블 회전
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig('images/04_time_series.png', dpi=300, bbox_inches='tight')
plt.close()

# 6-5. 자치구별 시계열 (TOP 5)
fig, ax = plt.subplots(figsize=(14, 6))

top5_signgu = signgu_sales.head(5).index

for signgu in top5_signgu:
    signgu_ts = df[df['SIGNGU_CD_NM'] == signgu].groupby('STDR_YYQU_CD')['THSMON_SELNG_AMT'].mean() / UNIT
    ax.plot(signgu_ts.index, signgu_ts.values, marker='o', label=signgu, linewidth=2)

ax.set_title('자치구별 매출 추이 (TOP 5)', fontsize=14, weight='bold')
ax.set_xlabel('분기', fontsize=12)
ax.set_ylabel('평균 매출 (억원)', fontsize=12)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig('images/05_signgu_time_series.png', dpi=300, bbox_inches='tight')
plt.close()

# 6-6. 업종별 시계열 (TOP 5)
fig, ax = plt.subplots(figsize=(14, 6))

top5_induty = induty_sales.head(5).index

for induty in top5_induty:
    induty_ts = df[df['SVC_INDUTY_CD_NM'] == induty].groupby('STDR_YYQU_CD')['THSMON_SELNG_AMT'].mean() / UNIT
    ax.plot(induty_ts.index, induty_ts.values, marker='o', label=induty, linewidth=2)

ax.set_title('업종별 매출 추이 (TOP 5)', fontsize=14, weight='bold')
ax.set_xlabel('분기', fontsize=12)
ax.set_ylabel('평균 매출 (억원)', fontsize=12)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig('images/06_industry_time_series.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================
# 7. 이상치 확인
# ============================================
print(f"\n6️⃣ 이상치 분석 (IQR 기준)")
print("-"*70)

Q1 = df['THSMON_SELNG_AMT'].quantile(0.25)
Q3 = df['THSMON_SELNG_AMT'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df['THSMON_SELNG_AMT'] < lower) | (df['THSMON_SELNG_AMT'] > upper)]
outlier_pct = (len(outliers) / len(df)) * 100

print(f"이상치 개수: {len(outliers):,}개 ({outlier_pct:.2f}%)")
print(f"하한: {lower / UNIT:.2f} 억원")
print(f"상한: {upper / UNIT:.2f} 억원")

# 이상치 샘플
if len(outliers) > 0:
    print(f"\n이상치 샘플 (상위 5개):")
    outlier_sample = outliers.nlargest(5, 'THSMON_SELNG_AMT')[
        ['STDR_YYQU_CD', 'SIGNGU_CD_NM', 'SVC_INDUTY_CD_NM', 'THSMON_SELNG_AMT']
    ]
    for idx, row in outlier_sample.iterrows():
        print(f"   {row['STDR_YYQU_CD']} | {row['SIGNGU_CD_NM']:8s} | "
              f"{row['SVC_INDUTY_CD_NM']:15s} | {row['THSMON_SELNG_AMT']/UNIT:>8.2f}억원")

# ============================================
# 8. 자치구 × 업종 히트맵 (평균 매출)
# ============================================
print(f"\n7️⃣ 자치구 × 업종 매출 히트맵 생성 중...")

# 상위 10개 자치구 × 상위 10개 업종
top10_signgu_list = signgu_sales.head(10).index.tolist()
top10_induty_list = induty_sales.head(10).index.tolist()

heatmap_data = df[
    (df['SIGNGU_CD_NM'].isin(top10_signgu_list)) &
    (df['SVC_INDUTY_CD_NM'].isin(top10_induty_list))
].groupby(['SIGNGU_CD_NM', 'SVC_INDUTY_CD_NM'])['THSMON_SELNG_AMT'].mean().unstack(fill_value=0)

fig, ax = plt.subplots(figsize=(14, 10))
sns.heatmap(heatmap_data / UNIT, annot=True, fmt='.1f', cmap='YlOrRd', 
            cbar_kws={'label': '평균 매출 (억원)'}, ax=ax)
ax.set_title('자치구 × 업종 평균 매출 히트맵 (TOP 10)', fontsize=14, weight='bold', pad=20)
ax.set_xlabel('업종', fontsize=12)
ax.set_ylabel('자치구', fontsize=12)

plt.tight_layout()
plt.savefig('images/07_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ 히트맵 저장 완료")

# ============================================
# 9. 요약 통계
# ============================================
print(f"\n{'='*70}")
print("📈 EDA 요약")
print(f"{'='*70}")

summary = f"""
1. 데이터 규모
   - 총 데이터: {len(df):,}행
   - 분기 수: {df['STDR_YYQU_CD'].nunique()}개
   - 자치구 수: {df['SIGNGU_CD_NM'].nunique()}개
   - 업종 수: {df['SVC_INDUTY_CD_NM'].nunique()}개

2. 매출 통계
   - 평균: {df['THSMON_SELNG_AMT'].mean() / UNIT:.2f} 억원
   - 중앙값: {df['THSMON_SELNG_AMT'].median() / UNIT:.2f} 억원
   - 최대: {df['THSMON_SELNG_AMT'].max() / UNIT:.2f} 억원

3. 이상치
   - 이상치 비율: {outlier_pct:.2f}%
   
4. TOP 자치구
   - 1위: {signgu_sales.index[0]} ({signgu_sales.values[0] / UNIT:.2f}억원)
   - 2위: {signgu_sales.index[1]} ({signgu_sales.values[1] / UNIT:.2f}억원)
   - 3위: {signgu_sales.index[2]} ({signgu_sales.values[2] / UNIT:.2f}억원)

5. TOP 업종
   - 1위: {induty_sales.index[0]} ({induty_sales.values[0] / UNIT:.2f}억원)
   - 2위: {induty_sales.index[1]} ({induty_sales.values[1] / UNIT:.2f}억원)
   - 3위: {induty_sales.index[2]} ({induty_sales.values[2] / UNIT:.2f}억원)
"""

print(summary)

# 저장A
with open('report/eda_summary.txt', 'w', encoding='utf-8') as f:
    f.write(summary)

print(f"\n✅ EDA 완료!")
print(f"   - 이미지 저장: images/ 폴더 (7개)")
print(f"   - 요약 저장: report/eda_summary.txt")