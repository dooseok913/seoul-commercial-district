# 🏢 서울시 자치구별 업종별 매출 예측 시스템

LSTM 기반 시계열 딥러닝을 활용한 분기별 매출 예측 모델

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

📺 **[프로젝트 소개 영상](https://youtu.be/oP-4bNPylck)** | 📊 **[발표 자료](https://docs.google.com/presentation/d/1o_pFksTYcDlNGGWdAM3ZqCrH8YXl4EoREyBPVOQag1k/edit?usp=sharing)**

---

## 🎯 프로젝트 개요

### 배경
COVID-19 이후 자영업 폐업이 급증하면서, 창업자와 정책 입안자를 위한 **데이터 기반 의사결정 도구**의 필요성이 대두되었습니다.

### 목표
서울시 25개 자치구, 60개 업종에 대한 **분기별 매출을 예측**하여:
- 🏪 창업자: 업종 및 지역 선택 지원
- 🏛️ 정책 입안자: 소상공인 지원 계획 수립

### 주요 성과
- ✅ **MAE 13.26억원** (Test 데이터)
- ✅ **R² 0.9851** (98.5% 설명력)
- ✅ **과적합 없음** (Train-Test 성능 일관)
- ✅ **25개 구 × 60개 업종** 예측 가능

---

## 📊 데이터

### 출처
- **서울 열린데이터 광장** - 자치구별 추정매출 데이터

### 규모
- **기간**: 2019 Q1 ~ 2025 Q3 (27개 분기)
- **지역**: 25개 자치구
- **업종**: 60개 업종
- **샘플 수**: 40,000+ 데이터 포인트

### 전처리
- ✂️ 결측치 제거
- 📉 Winsorization (극단값 처리)
- 🔄 제곱근 변환
- 📏 StandardScaler 정규화
- 🔢 시퀀스 생성 (Timestep=8)

---

## 🏗️ 모델 아키텍처

### LSTM 구조
```
Input (8 분기, 1 feature)
    ↓
LSTM(64 units, return_sequences=True)
    ↓
Dropout(0.2) + BatchNormalization
    ↓
LSTM(32 units, return_sequences=False)
    ↓
Dropout(0.2) + BatchNormalization
    ↓
Dense(1) → 매출 예측
```

### 하이퍼파라미터
- **Optimizer**: Adam (lr=0.001)
- **Units**: (64, 32)
- **Dropout**: 0.2
- **Batch Size**: 64
- **Activation**: tanh (LSTM), sigmoid (Gates)

### 과적합 방지 기법
1. **Dropout (0.2)** - 뉴런 무작위 제거
2. **BatchNormalization** - 입력 정규화
3. **EarlyStopping (patience=15)** - 조기 종료
4. **ReduceLROnPlateau (patience=7)** - 학습률 조정

---

## 📈 실험 결과

### 1. 옵티마이저 비교

| Optimizer | Val MAE | Epochs | 평가 |
|-----------|---------|--------|------|
| **Adam** ⭐ | 0.0817 | 66 | 최고 성능 + 안정 |
| RMSprop | 0.0828 | 64 | 2위 |
| SGD | 0.0900 | 54 | 불안정 |

**결론**: Adam 선택 (안정적 수렴 + 최저 오차)

---

### 2. 모델 비교 (Train vs Test)

#### Train 데이터
| 모델 | MAE | R² |
|------|-----|-----|
| Random Forest | 12.05억 ⭐ | 0.9875 |
| LSTM | 14.24억 | 0.9840 |
| GRU | 99.15억 | 0.3668 |

#### Test 데이터
| 모델 | MAE | R² | 과적합 |
|------|-----|-----|--------|
| **LSTM** ⭐ | **13.26억** | **0.9851** | ❌ |
| GRU | 15.83억 | 0.9720 | ❌ |
| Random Forest | 51.27억 | 0.6990 | ✅ 심각 |

**결론**: LSTM이 실전에서 압도적 (RF는 Train 암기, Test 실패)

---

### 3. 하이퍼파라미터 튜닝

**순차 튜닝 전략** (243 → 18가지 실험, 90% 시간 단축)

| 파라미터 | 최적값 | 이유 |
|---------|--------|------|
| Units | (32, 32) | 성능-복잡도 균형 |
| Dropout | 0.1 | 과적합 방지 |
| Batch Size | 64 | 안정성 |
| Learning Rate | 0.001 | 빠른 수렴 |

---

### 4. 구간별 성능

| 매출 구간 | 샘플 수 | MAE | MAPE | 특징 |
|-----------|---------|-----|------|------|
| 저매출 (~100억) | 4,246 (72%) | 4.61억 | 27.51% | 절대↓ 상대↑ |
| 중매출 (100~1000억) | 1,418 (24%) | 30.81억 | 10.76% | 균형 |
| 고매출 (1000억~) | 159 (3%) | 87.68억 | 6.22% | 절대↑ 상대↓ |

**해석**: 고매출 업종일수록 절대 오차는 크지만, 상대 오차는 작음 (자연스러운 현상)

---

## 🔬 분석 결과

### 잔차 분석
✅ **정규성 만족** (Q-Q Plot 대각선 분포)  
✅ **편향 없음** (평균 μ=0.02억)  
⚠️ **이분산성 관찰** (고매출 구간 변동 큼)

### Failure Case 분석
- **TOP 10 오차**: 336~560억원
- **주요 원인**: 급격한 변동(42%), 외부 충격(28%), 데이터 희소성(18%)

---

## 💻 설치 및 실행

### 1. 환경 설정
```bash
git clone https://github.com/dooseok913/seoul-commercial-district.git
cd seoul-commercial-district
pip install -r requirements.txt
```

### 2. 데이터 준비
```bash
# 서울 열린데이터 광장에서 데이터 다운로드
# data/ 폴더에 저장
```

### 3. 학습
```bash
python src/train.py --config configs/lstm_config.yaml
```

### 4. 평가
```bash
python src/evaluate.py --model results/models/best_model.h5
```

---

## 📁 주요 파일
```
├── src/
│   ├── train.py              학습 스크립트
│   ├── evaluate.py           평가 스크립트
│   ├── models.py             LSTM 모델 정의
│   └── preprocessing.py      데이터 전처리
│
├── experiments/
│   ├── exp2_optimizer_comparison.py
│   ├── exp3_hyperparameter_tuning.py
│   └── exp4_model_comparison.py
│
└── results/
    ├── figures/              실험 결과 그래프
    └── reports/              상세 보고서
```

---

## 📚 기술 스택

### 핵심 기술
- **Python 3.8+**
- **TensorFlow 2.x** / Keras
- **NumPy, Pandas**
- **Scikit-learn**
- **Matplotlib, Seaborn**

### 데이터 처리
- Time Series Windowing
- StandardScaler
- Train/Val/Test Split (시간순)

### 딥러닝
- LSTM (Long Short-Term Memory)
- Dropout, BatchNormalization
- Adam Optimizer
- EarlyStopping, ReduceLROnPlateau

---

## 🎓 핵심 개념

### 1. LSTM (Long Short-Term Memory)
```python
# 장기 의존성 학습
- Cell State: 정보 장기 보존
- 3 Gates: Input, Forget, Output
- 활성화 함수: tanh (값), sigmoid (Gate)
```

### 2. 순차 튜닝 (Sequential Tuning)
```
Units → Dropout → Batch Size → Learning Rate
(각 단계에서 최적값 선택 후 고정)
```

### 3. Train vs Test
```
Train: 과거 데이터 (학습용)
Test: 미래 데이터 (평가용)
→ Test 성능이 진짜 실력!
```

---

## 📊 결론 및 기대 효과

### 주요 성과
1. **높은 정확도**: MAE 13.26억 (R² 0.985)
2. **일반화 성공**: Train-Test 성능 일관
3. **실용성**: 25개 구 × 60개 업종 예측
4. **방법론 기여**: 순차 튜닝으로 90% 시간 단축

### 활용 방안
🏪 **창업자**: "강남 음식점 vs 서초 음식점" 의사결정  
🏛️ **정책 입안자**: 취약 업종 조기 발견 및 지원  
📊 **연구자**: 시계열 딥러닝 벤치마크

---

## ⚠️ 한계점 및 향후 연구

### 한계점
- 외부 변수 미반영 (환율, 금리, 날씨)
- 데이터 변환 탐색 부족 (Box-Cox 등)
- Timestep 최적화 실험 부족 (8 vs 12)

### 향후 계획
✨ **단기** (3개월): 외부 변수 추가, Failure Case 분석  
🎯 **중기** (6개월): Attention 메커니즘, Transformer 비교  
🔬 **장기** (1년): 실시간 예측 시스템, 전국 확대

---

## 👤 Author

**최두석 (Choi Dooseok)**

📧 Email: cds1745@naver.com  
🔗 GitHub: [@dooseok913](https://github.com/dooseok913)  
📺 YouTube: [프로젝트 소개 영상](https://youtu.be/oP-4bNPylck)  
🌐 Portfolio: [dooseok913.github.io](https://dooseok913.github.io)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **서울 열린데이터 광장** - 데이터 제공
- **TensorFlow/Keras** - 딥러닝 프레임워크
- **서울시** - 자영업자 지원 정책

---

## 📚 References

1. Hochreiter & Schmidhuber (1997). "Long Short-Term Memory"
2. Kingma & Ba (2014). "Adam: A Method for Stochastic Optimization"
3. 서울 열린데이터 광장 - 자치구별 추정매출 데이터

---

⭐ **Star this repo if you find it useful!**