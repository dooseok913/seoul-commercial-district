# 📈 Images Directory

실험 결과 및 분석 시각화를 저장합니다.

## 📁 구조
```
images/
├── 01_sales_distribution.png    # 매출 분포
├── 02_signgu_sales.png          # 자치구별 매출
├── 03_industry_sales.png        # 업종별 매출
├── ...
├── 10_learning_curve_sqrt.png   # 학습 곡선
├── 11_residual_analysis_sqrt.png # 잔차 분석
└── 12_failure_cases_sqrt.png    # Failure Cases
```

## 🔄 생성 순서

1. EDA 이미지 (01~07)
```bash
   python src/2_eda.py
```

2. 전처리 이미지 (08)
```bash
   python src/3_preprocessing.py
```

3. 학습/평가 이미지 (10~12)
```bash
   python src/4_modeling.py
   python src/5_evaluation.py
```