# 📊 Data Directory

이 폴더는 프로젝트 실행 중 생성되는 데이터를 저장합니다.

## 📁 구조
```
data/
├── raw_sales_data.csv          # 1️⃣ 원본 데이터 (API로부터 수집)
├── processed_data.csv          # 3️⃣ 전처리된 데이터
│
├── X_train.npy                 # 학습 데이터 (입력)
├── X_val.npy                   # 검증 데이터 (입력)
├── X_test.npy                  # 테스트 데이터 (입력)
│
├── y_train.npy                 # 학습 데이터 (출력)
├── y_val.npy                   # 검증 데이터 (출력)
├── y_test.npy                  # 테스트 데이터 (출력)
│
├── group_train.npy             # 그룹 ID (Train)
├── group_val.npy               # 그룹 ID (Val)
└── group_test.npy              # 그룹 ID (Test)
```

## 🔄 생성 순서

1. **`raw_sales_data.csv`** 생성
```bash
   python src/1_data_collection.py
```

2. **`processed_data.csv` + `.npy` 파일들** 생성
```bash
   python src/3_preprocessing.py
```

## 📋 데이터 설명

### raw_sales_data.csv
- **출처**: 서울 열린데이터 광장 API
- **기간**: 2019 Q1 ~ 2025 Q3 (27개 분기)
- **범위**: 25개 자치구 × 60개 업종
- **크기**: 약 40,000행

### processed_data.csv
- **변환**: 제곱근 변환 적용 (`sqrt(매출)`)
- **스케일링**: StandardScaler
- **시퀀스 길이**: 8분기

## ⚠️ 주의사항

- 이 폴더의 파일들은 `.gitignore`에 포함되어 GitHub에 업로드되지 않습니다
- 데이터 재생성이 필요한 경우 위 명령어를 순서대로 실행하세요
- `raw_sales_data.csv`는 약 5MB이므로 로컬에만 보관합니다

## 🔗 관련 파일

- 데이터 수집: `src/1_data_collection.py`
- 전처리: `src/3_preprocessing.py`
- 스케일러: `models/scaler.pkl`
- 변환 정보: `models/transform_info.pkl`