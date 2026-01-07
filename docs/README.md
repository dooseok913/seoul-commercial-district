
# 📚 Documentation

프로젝트 문서 및 발표 자료를 보관합니다.

## 📄 파일 목록

- **서울시_매출예측_딥러닝분석_v2.pdf**: 프로젝트 발표 자료
  - 프로젝트 개요
  - 데이터 분석
  - 모델 구조 및 성능
  - 실험 결과
```

---

## 🎯 **최종 폴더 구조**
```
seoul-commercial-district/
│
├── src/                                    💻 핵심 파이프라인
│   ├── 1_data_collection.py
│   ├── 2_eda.py
│   ├── 3_preprocessing.py
│   ├── 4_modeling.py
│   └── 5_evaluation.py
│
├── experiments/                            🔬 실험 (4개만)
│   ├── exp1_transformation_comparison.py   ✅
│   ├── exp2_optimizer_comparison.py        ✅
│   ├── exp3_hyperparameter_tuning.py       ✅
│   └── exp4_model_comparison.py            ✅
│
├── demo/
│   └── streamlit_app.py
│
├── docs/                                   📚 문서
│   ├── README.md                           ⭐ 추가
│   └── 서울시_매출예측_딥러닝분석_v2.pdf
│
├── data/                                   📊 데이터
│   └── README.md                           ⭐ 추가
│
├── models/                                 🤖 모델
│   └── README.md                           ⭐ 추가
│
├── images/                                 📈 이미지
│   └── README.md                           ⭐ 추가
│
├── report/                                 📝 보고서
│   └── README.md                           ⭐ 추가
│
├── README.md                               📖 메인
├── requirements.txt
├── .gitignore
└── LICENSE (선택)