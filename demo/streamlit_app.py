"""
🚀 서울시 매출 예측 시스템 (제곱근 변환 버전)

변경사항:
- 역변환: y_pred ** 2
- transform_info.pkl 활용
- UI에 "제곱근 변환" 표시
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
import joblib
import os

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 페이지 설정
# ============================================
st.set_page_config(
    page_title="서울시 매출 예측 시스템",
    page_icon="💰",
    layout="wide"
)

st.title("💰 서울시 자치구×업종별 매출 예측 시스템")
st.markdown("**LSTM 기반 시계열 예측 (제곱근 변환)**")

# ============================================
# 모델 및 데이터 로드 (캐싱)
# ============================================
@st.cache_resource
def load_model():
    """모델 로드"""
    try:
        model = keras.models.load_model('did-dl2/models/final_model_sqrt.keras')
        return model
    except:
        st.error("❌ 모델 파일을 찾을 수 없습니다: models/final_model_sqrt.keras")
        return None

@st.cache_resource
def load_scaler_and_transform():
    """스케일러 및 변환 정보 로드"""
    try:
        scaler = joblib.load('did-dl2/models/scaler.pkl')
        transform_info = joblib.load('did-dl2/models/transform_info.pkl')
        return scaler, transform_info
    except:
        st.error("❌ 스케일러/변환 정보를 찾을 수 없습니다")
        return None, None

@st.cache_data
def load_processed_data():
    """처리된 데이터 로드"""
    try:
        df = pd.read_csv('did-dl2/data/processed_data.csv')
        return df
    except:
        st.error("❌ 데이터 파일을 찾을 수 없습니다: data/processed_data.csv")
        return None

# 로드
model = load_model()
scaler, transform_info = load_scaler_and_transform()
df = load_processed_data()

if model is None or scaler is None or df is None:
    st.stop()

# 변환 방법 표시
st.sidebar.success(f"✅ 모델 로드 완료")
st.sidebar.info(f"🔄 변환 방법: **{transform_info['method'].upper()}**")

# ============================================
# 사이드바: 입력
# ============================================
st.sidebar.header("📊 예측 설정")

# 자치구 선택
districts = sorted(df['SIGNGU_CD_NM'].unique())
selected_district = st.sidebar.selectbox("자치구 선택", districts)

# 업종 선택 (선택한 자치구에 있는 업종만)
available_industries = sorted(
    df[df['SIGNGU_CD_NM'] == selected_district]['SVC_INDUTY_CD_NM'].unique()
)
selected_industry = st.sidebar.selectbox("업종 선택", available_industries)

# 그룹 ID 생성
group_id = f"{selected_district}_{selected_industry}"

# 해당 그룹 데이터 필터링
group_data = df[df['GROUP_ID'] == group_id].sort_values('STDR_YYQU_CD')

if len(group_data) < 9:
    st.error(f"❌ 선택한 조합의 데이터가 부족합니다 (최소 9분기 필요, 현재 {len(group_data)}분기)")
    st.stop()

st.sidebar.success(f"✅ 데이터: {len(group_data)}분기")

# ============================================
# 메인: 예측
# ============================================
st.header("📈 매출 예측")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🔮 예측 실행")
    
    if st.button("예측 시작", type="primary"):
        # 최근 8분기 데이터 가져오기
        recent_8_quarters = group_data.tail(8)
        
        # 제곱근 변환된 값 사용 (컬럼명: THSMON_SELNG_AMT)
        X_input_sqrt = recent_8_quarters['THSMON_SELNG_AMT'].values
        
        # 스케일링
        X_input_scaled = scaler.transform(X_input_sqrt.reshape(-1, 1))
        
        # LSTM 입력 형태로 변환 (1, 8, 1)
        X_input = X_input_scaled.reshape(1, 8, 1)
        
        # 예측 (스케일링된 제곱근 값)
        y_pred_scaled = model.predict(X_input, verbose=0)[0][0]
        
        # 역변환 1단계: StandardScaler
        y_pred_sqrt = scaler.inverse_transform([[y_pred_scaled]])[0][0]
        
        # 역변환 2단계: 제곱근 ⭐
        y_pred_original = y_pred_sqrt ** 2
        
        # 실제 원본 매출 (비교용)
        actual_sales_original = recent_8_quarters['ORIGINAL_SALES'].values
        
        # 결과 표시
        st.success("✅ 예측 완료!")
        
        # 메트릭 표시
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            st.metric(
                "예측 매출",
                f"{y_pred_original / 1e8:.2f} 억원",
                delta=None
            )
        
        with col_b:
            last_actual = actual_sales_original[-1]
            change = ((y_pred_original - last_actual) / last_actual) * 100
            st.metric(
                "최근 분기 매출",
                f"{last_actual / 1e8:.2f} 억원",
                delta=f"{change:+.1f}%"
            )
        
        with col_c:
            avg_sales = actual_sales_original.mean()
            st.metric(
                "평균 매출 (8분기)",
                f"{avg_sales / 1e8:.2f} 억원",
                delta=None
            )
        
        # 차트: 과거 8분기 + 예측
        st.subheader("📊 시계열 추이")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # 과거 8분기
        quarters = recent_8_quarters['STDR_YYQU_CD'].values
        ax.plot(range(len(quarters)), actual_sales_original / 1e8,
                marker='o', linewidth=2, markersize=8, label='과거 매출')
        
        # 예측값
        ax.plot(len(quarters), y_pred_original / 1e8,
                marker='*', markersize=20, color='red', label='예측 매출')
        
        # 레이블
        ax.set_xlabel('분기', fontsize=12)
        ax.set_ylabel('매출 (억원)', fontsize=12)
        ax.set_title(f'{selected_district} - {selected_industry} 매출 예측',
                     fontsize=14, weight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        
        # X축 레이블
        x_labels = list(quarters) + ['예측']
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # 상세 정보
        with st.expander("🔍 상세 정보"):
            st.write("**입력 데이터 (최근 8분기):**")
            input_df = pd.DataFrame({
                '분기': quarters,
                '매출 (억원)': actual_sales_original / 1e8
            })
            st.dataframe(input_df, use_container_width=True)
            
            st.write("**변환 과정:**")
            st.code(f"""
1. 원본 매출 → 제곱근 변환: sqrt(매출)
2. StandardScaler 적용: (x - mean) / std
3. LSTM 예측: 스케일링된 제곱근 값
4. StandardScaler 역변환: x * std + mean
5. 제곱근 역변환: y_pred ** 2  ← 최종 매출
            """)

with col2:
    st.subheader("ℹ️ 정보")
    
    st.info(f"""
    **선택한 조합**
    - 자치구: {selected_district}
    - 업종: {selected_industry}
    - 데이터: {len(group_data)}분기
    
    **모델 정보**
    - 모델: LSTM
    - 변환: {transform_info['method'].upper()}
    - 입력: 과거 8분기
    - 출력: 다음 1분기
    """)
    
    st.warning("""
    **⚠️ 주의사항**
    - 예측은 참고용입니다
    - 외부 요인 미반영
    - 실제 의사결정 시 전문가 상담 필요
    """)

# ============================================
# 탭: 전체 데이터 탐색
# ============================================
st.header("📊 데이터 탐색")

tab1, tab2, tab3 = st.tabs(["자치구별 분석", "업종별 분석", "시계열 추이"])

with tab1:
    st.subheader("자치구별 평균 매출")
    
    # 자치구별 평균 매출
    district_avg = df.groupby('SIGNGU_CD_NM')['ORIGINAL_SALES'].mean().sort_values(ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(range(len(district_avg)), district_avg.values / 1e8, color='steelblue')
    ax.set_yticks(range(len(district_avg)))
    ax.set_yticklabels(district_avg.index)
    ax.set_xlabel('평균 매출 (억원)', fontsize=12)
    ax.set_title('자치구별 평균 매출 TOP 10', fontsize=14, weight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    st.subheader("업종별 평균 매출")
    
    # 업종별 평균 매출 (상위 20개)
    industry_avg = df.groupby('SVC_INDUTY_CD_NM')['ORIGINAL_SALES'].mean().sort_values(ascending=False).head(20)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(range(len(industry_avg)), industry_avg.values / 1e8, color='coral')
    ax.set_yticks(range(len(industry_avg)))
    ax.set_yticklabels(industry_avg.index)
    ax.set_xlabel('평균 매출 (억원)', fontsize=12)
    ax.set_title('업종별 평균 매출 TOP 20', fontsize=14, weight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)

with tab3:
    st.subheader("선택한 조합의 시계열 추이")
    
    if len(group_data) > 0:
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(group_data['STDR_YYQU_CD'], group_data['ORIGINAL_SALES'] / 1e8,
                marker='o', linewidth=2, markersize=8)
        ax.set_xlabel('분기', fontsize=12)
        ax.set_ylabel('매출 (억원)', fontsize=12)
        ax.set_title(f'{selected_district} - {selected_industry} 시계열 추이',
                     fontsize=14, weight='bold')
        ax.grid(alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # 통계 정보
        col_a, col_b, col_c, col_d = st.columns(4)
        
        sales_data = group_data['ORIGINAL_SALES'].values / 1e8
        
        with col_a:
            st.metric("최소 매출", f"{sales_data.min():.2f} 억원")
        with col_b:
            st.metric("최대 매출", f"{sales_data.max():.2f} 억원")
        with col_c:
            st.metric("평균 매출", f"{sales_data.mean():.2f} 억원")
        with col_d:
            st.metric("표준편차", f"{sales_data.std():.2f} 억원")

# ============================================
# 푸터
# ============================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🤖 LSTM 기반 서울시 매출 예측 시스템 (제곱근 변환)</p>
    <p>⚠️ 예측 결과는 참고용이며, 실제 의사결정 시 전문가와 상담하시기 바랍니다.</p>
</div>
""", unsafe_allow_html=True)