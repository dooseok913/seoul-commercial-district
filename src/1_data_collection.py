import pandas as pd
import requests
import time
from datetime import datetime

# ============================================
# 서울시 자치구별 업종별 매출 데이터 수집
# ============================================

print("="*70)
print("📊 서울시 자치구별 업종별 매출 데이터 수집")
print("="*70)

# API 정보
KEY = "704d4a5453646f6f3737524c417374"
SERVICE = "VwsmSignguSelngW"  # 자치구별 추정매출

# 데이터 수집
all_rows = []
start = 1
step = 1000

print(f"\n시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("\n데이터 수집 중...")

while True:
    end = start + step - 1
    url = f"http://openapi.seoul.go.kr:8088/{KEY}/json/{SERVICE}/{start}/{end}/"
    
    try:
        res = requests.get(url, timeout=30)
        res.raise_for_status()
        data = res.json()
        
        # 에러 체크
        if "RESULT" in data:
            code = data["RESULT"].get("CODE", "")
            if code == "INFO-200":  # 데이터 없음
                print(f"\n✅ 데이터 수집 완료 (마지막: {start})")
                break
            elif code != "INFO-000":  # 정상이 아닌 경우
                print(f"\n❌ API 에러: {data['RESULT']}")
                break
        
        # 데이터 추출
        service_key = list(data.keys())[0]
        rows = data[service_key]["row"]
        
        if not rows:
            break
        
        all_rows.extend(rows)
        print(f"   ✅ {start:,} ~ {end:,} 수집 완료 (누적: {len(all_rows):,}행)")
        
        start += step
        time.sleep(0.2)  # API 부하 방지
        
    except Exception as e:
        print(f"\n❌ 에러 발생: {e}")
        break

# DataFrame 변환
df = pd.DataFrame(all_rows)

print(f"\n{'='*70}")
print("📋 수집 완료 요약")
print(f"{'='*70}")
print(f"총 데이터: {len(df):,}행")
print(f"컬럼 수: {len(df.columns)}")

if len(df) > 0:
    # 기본 정보
    print(f"\n분기 범위: {df['STDR_YYQU_CD'].min()} ~ {df['STDR_YYQU_CD'].max()}")
    print(f"자치구 수: {df['SIGNGU_CD_NM'].nunique()}")
    print(f"업종 수: {df['SVC_INDUTY_CD_NM'].nunique()}")
    
    # 샘플 데이터
    print(f"\n{'='*70}")
    print("📊 샘플 데이터 (처음 3행)")
    print(f"{'='*70}")
    sample_cols = ['STDR_YYQU_CD', 'SIGNGU_CD_NM', 'SVC_INDUTY_CD_NM', 'THSMON_SELNG_AMT']
    print(df[sample_cols].head(3).to_string(index=False))
    
    # 자치구별 데이터 건수
    print(f"\n{'='*70}")
    print("📍 자치구별 데이터 건수")
    print(f"{'='*70}")
    signgu_counts = df['SIGNGU_CD_NM'].value_counts().head(10)
    for signgu, count in signgu_counts.items():
        print(f"   {signgu}: {count:,}건")
    
    # 업종별 데이터 건수
    print(f"\n{'='*70}")
    print("🏪 주요 업종 TOP 10")
    print(f"{'='*70}")
    induty_counts = df['SVC_INDUTY_CD_NM'].value_counts().head(10)
    for induty, count in induty_counts.items():
        print(f"   {induty}: {count:,}건")
    
    # CSV 저장
    import os
    os.makedirs("data", exist_ok=True)
    
    df.to_csv("data/raw_sales_data.csv", index=False, encoding="utf-8-sig")
    
    print(f"\n{'='*70}")
    print("💾 저장 완료")
    print(f"{'='*70}")
    print(f"파일명: data/raw_sales_data.csv")
    print(f"크기: {len(df):,}행 × {len(df.columns)}컬럼")
    
    # 시계열 변화 확인 (샘플)
    print(f"\n{'='*70}")
    print("📈 시계열 변화 확인 (강남구 한식 예시)")
    print(f"{'='*70}")
    
    sample_data = df[
        (df['SIGNGU_CD_NM'] == '강남구') & 
        (df['SVC_INDUTY_CD_NM'] == '한식')
    ].sort_values('STDR_YYQU_CD')
    
    if len(sample_data) > 0:
        for idx, row in sample_data.head(10).iterrows():
            quarter = row['STDR_YYQU_CD']
            amount = float(row['THSMON_SELNG_AMT'])
            print(f"   분기: {quarter} | 매출: {amount:>15,.0f}원 = {amount/1e8:>8.2f}억원")
        
        # 변화율 확인
        unique_values = sample_data['THSMON_SELNG_AMT'].nunique()
        if unique_values > 1:
            print(f"\n   ✅ {unique_values}개의 서로 다른 값 → 시계열 변화 확인!")
        else:
            print(f"\n   ⚠️ 모든 값이 동일 → 시계열 변화 없음")
    else:
        print("   ⚠️ 샘플 데이터 없음")
    
    print(f"\n{'='*70}")
    print(f"✅ 데이터 수집 완료!")
    print(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")
    
else:
    print("\n❌ 데이터 수집 실패")