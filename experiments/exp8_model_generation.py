import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

models = ['Random Forest', 'LSTM', 'GRU']
train_mae = [12.05, 14.24, 99.15]
test_mae = [51.27, 13.26, 15.83]
train_r2 = [0.9875, 0.9840, 0.3668]
test_r2 = [0.699, 0.985, 0.972]

# ========================================
# 1. Train vs Test MAE
# ========================================
ax = axes[0, 0]
x = np.arange(len(models))
width = 0.35

bars1 = ax.bar(x - width/2, train_mae, width, label='Train', 
               color='#3498db', alpha=0.8)
bars2 = ax.bar(x + width/2, test_mae, width, label='Test', 
               color='#e74c3c', alpha=0.8)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}',
                ha='center', va='bottom', fontsize=9)

ax.set_ylabel('MAE (억원)', fontweight='bold')
ax.set_title('MAE 비교: Train vs Test', fontweight='bold', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# ========================================
# 2. Train vs Test R²
# ========================================
ax = axes[0, 1]
bars1 = ax.bar(x - width/2, train_r2, width, label='Train', 
               color='#3498db', alpha=0.8)
bars2 = ax.bar(x + width/2, test_r2, width, label='Test', 
               color='#e74c3c', alpha=0.8)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)

ax.set_ylabel('R² (결정계수)', fontweight='bold')
ax.set_title('R² 비교: Train vs Test', fontweight='bold', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# ========================================
# 3. 과적합 정도 (MAE 기준)
# ========================================
ax = axes[1, 0]
overfit = [(t/tr - 1) * 100 for tr, t in zip(train_mae, test_mae)]
colors = ['#e74c3c' if o > 50 else '#2ecc71' if o < 0 else '#f39c12' 
          for o in overfit]

bars = ax.barh(models, overfit, color=colors, alpha=0.8)
for i, (bar, val) in enumerate(zip(bars, overfit)):
    ax.text(val + 20 if val > 0 else val - 20, i, f'{val:.1f}%', 
            va='center', ha='left' if val > 0 else 'right',
            fontsize=10, fontweight='bold')

ax.axvline(0, color='black', linestyle='--', linewidth=2)
ax.axvline(50, color='red', linestyle='--', linewidth=1, alpha=0.3)
ax.set_xlabel('Test MAE 변화율 (%)', fontweight='bold')
ax.set_title('과적합 정도 (MAE)', fontweight='bold', fontsize=12)
ax.grid(axis='x', alpha=0.3)

# ========================================
# 4. 종합 점수 (Radar Chart 스타일)
# ========================================
ax = axes[1, 1]
categories = ['Train\n성능', 'Test\n성능', '일반화\n능력', '실용성']
N = len(categories)

# Random Forest
rf_scores = [95, 20, 10, 30]  # 0-100 점수
# LSTM
lstm_scores = [90, 95, 95, 95]
# GRU
gru_scores = [10, 80, 50, 70]

x_pos = np.arange(N)
width = 0.25

ax.bar(x_pos - width, rf_scores, width, label='RF', 
       color='#e74c3c', alpha=0.7)
ax.bar(x_pos, lstm_scores, width, label='LSTM', 
       color='#2ecc71', alpha=0.7)
ax.bar(x_pos + width, gru_scores, width, label='GRU', 
       color='#f39c12', alpha=0.7)

ax.set_ylabel('점수', fontweight='bold')
ax.set_title('종합 평가 (100점 만점)', fontweight='bold', fontsize=12)
ax.set_xticks(x_pos)
ax.set_xticklabels(categories)
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 100)

plt.suptitle('모델 성능 종합 비교: Train vs Test', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('images\experiments\comprehensive_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
