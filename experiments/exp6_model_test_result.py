import matplotlib.pyplot as plt
import numpy as np

# 데이터
models = ['Random Forest', 'LSTM', 'GRU']
train_mae = [12.05, 14.24, 99.15]
test_mae = [51.27, 13.26, 15.83]

# 그래프 생성
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(models))
width = 0.35

bars1 = ax.bar(x - width/2, train_mae, width, label='Train MAE', 
               color='#3498db', alpha=0.8)
bars2 = ax.bar(x + width/2, test_mae, width, label='Test MAE', 
               color='#e74c3c', alpha=0.8)

# 값 표시
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}억',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}억',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

# 과적합 표시 (화살표)
ax.annotate('', xy=(0+width/2, 51.27), xytext=(0-width/2, 12.05),
            arrowprops=dict(arrowstyle='<->', color='red', lw=2))
ax.text(0, 32, '4.3배 악화!\n(과적합)', ha='center', 
        fontsize=10, color='red', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

# 일반화 표시 (체크)
ax.text(1, 20, '✓ 일반화\n우수', ha='center',
        fontsize=10, color='green', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

ax.set_ylabel('MAE (억원)', fontsize=12, fontweight='bold')
ax.set_title('Train vs Test 성능 비교 - 과적합 검증', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('train_vs_test_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
