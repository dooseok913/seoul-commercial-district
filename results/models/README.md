# 🤖 Models Directory

학습된 모델과 전처리 객체를 저장합니다.

## 📁 파일 목록
```
models/
├── final_model_sqrt.keras       # 최종 LSTM 모델 (제곱근 변환)
├── best_model_sqrt.keras        # 검증 성능 최고 모델 (학습 중 자동 저장)
├── scaler.pkl                   # StandardScaler 객체
└── transform_info.pkl           # 변환 방법 정보 (sqrt)
```

## 🔄 생성 방법
```bash
python src/4_modeling.py
```

## ⚠️ 주의사항

- `.keras` 파일은 약 500KB~2MB
- `.gitignore`에 포함되어 GitHub에 업로드 안 됨
- 모델 재학습 필요시 위 명령어 실행