import matplotlib.pyplot as plt
import numpy as np

# 과적합 정도 계산
models = ['Random Forest', 'LSTM', 'GRU']
train_mae = np.array([12.05, 14.24, 99.15])
test_mae = np.array([51.27, 13.26, 15.83])
overfit_ratio = (test_mae / train_mae - 1) * 100

# 그래프
fig, ax = plt.subplots(figsize=(10, 6))

colors = ['#e74c3c' if r > 50 else '#2ecc71' if r < 0 else '#f39c12' 
          for r in overfit_ratio]

bars = ax.barh(models, overfit_ratio, color=colors, alpha=0.8)

# 값 표시
for i, (bar, val) in enumerate(zip(bars, overfit_ratio)):
    ax.text(val + 10, i, f'{val:.1f}%', 
            va='center', fontsize=12, fontweight='bold')

# 기준선
ax.axvline(0, color='black', linestyle='--', linewidth=2, alpha=0.5)
ax.axvline(50, color='red', linestyle='--', linewidth=1.5, alpha=0.3)

# 영역 표시
ax.text(150, 2.3, '과적합 위험', fontsize=11, color='red', 
        bbox=dict(boxstyle='round', facecolor='#ffcccc', alpha=0.7))
ax.text(-20, 2.3, '우수', fontsize=11, color='green',
        bbox=dict(boxstyle='round', facecolor='#ccffcc', alpha=0.7))

ax.set_xlabel('Test MAE 증가율 (%)', fontsize=12, fontweight='bold')
ax.set_title('과적합 정도 비교 (Train → Test 성능 변화)', 
             fontsize=14, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('overfitting_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
