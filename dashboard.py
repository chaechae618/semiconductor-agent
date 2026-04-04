import urllib.request
import os

# 데이터 자동 다운로드
if not os.path.exists("data/secom.data"):
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data",
        "data/secom.data"
    )
    urllib.request.urlretrieve(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data",
        "data/secom_labels.data"
    )

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from skills.skill2_rag_search import search_similar_case, parse_paper_with_document_parse, extract_domain_knowledge
from skills.skill3_llm_analyze import analyze_with_llm

st.set_page_config(
    page_title="반도체 공정 이상 감지 Agent",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 반도체 공정 이상 감지 Agent")
st.markdown("**SECOM 실제 반도체 센서 데이터 기반 · Upstage Solar LLM 분석**")
st.divider()

@st.cache_data
def load_data():
    df = pd.read_csv("data/secom.data", sep=' ', header=None)
    labels = pd.read_csv("data/secom_labels.data", sep=' ', header=None)
    labels.columns = ["label", "timestamp"]
    df = df.fillna(df.mean())
    return df, labels

@st.cache_data
def run_anomaly_detection(contamination=0.05):
    df, labels = load_data()
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df)
    model = IsolationForest(contamination=contamination, random_state=42)
    preds = model.fit_predict(df_scaled)
    anomaly_indices = np.where(preds == -1)[0]
    return df, labels, anomaly_indices, preds

# 사이드바
st.sidebar.header("⚙️ 설정")
contamination = st.sidebar.slider(
    "이상 감지 민감도",
    min_value=0.01,
    max_value=0.15,
    value=0.05,
    step=0.01,
    help="값이 높을수록 더 많은 이상 감지"
)
run_llm = st.sidebar.checkbox("Solar LLM 분석 실행", value=False)
run_doc_parse = st.sidebar.checkbox("IEEE 논문 Document Parse", value=False)

df, labels, anomaly_indices, preds = run_anomaly_detection(contamination)

# 상단 지표
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("전체 샘플", f"{len(df):,}개")
with col2:
    st.metric("이상 감지", f"{len(anomaly_indices)}개", delta=f"{len(anomaly_indices)/len(df)*100:.1f}%")
with col3:
    fail_count = (labels["label"] == 1).sum()
    st.metric("실제 불량", f"{fail_count}개")
with col4:
    st.metric("센서 수", f"{df.shape[1]}개")

st.divider()

# 그래프 1: 이상 감지 분포
st.subheader("📊 이상 감지 분포")
col1, col2 = st.columns(2)

with col1:
    status = ["정상" if p == 1 else "이상" for p in preds]
    fig_pie = px.pie(
        names=status,
        color=status,
        color_discrete_map={"정상": "#2ecc71", "이상": "#e74c3c"},
        title="정상 vs 이상 비율"
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col2:
    scatter_df = pd.DataFrame({
        "샘플 인덱스": range(len(preds)),
        "상태": status,
        "센서1 평균": df.iloc[:, 0],
        "센서2 평균": df.iloc[:, 1],
    })
    fig_scatter = px.scatter(
        scatter_df,
        x="샘플 인덱스",
        y="센서1 평균",
        color="상태",
        color_discrete_map={"정상": "#2ecc71", "이상": "#e74c3c"},
        title="샘플별 이상 감지 현황",
        opacity=0.6
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# 그래프 2: 실제 수율 라벨 vs 이상 감지
st.subheader("📈 실제 불량 라벨 vs 이상 감지 비교")
compare_df = pd.DataFrame({
    "인덱스": range(len(preds)),
    "이상 감지": [1 if p == -1 else 0 for p in preds],
    "실제 불량": [1 if l == 1 else 0 for l in labels["label"]]
})
fig_compare = go.Figure()
fig_compare.add_trace(go.Scatter(
    x=compare_df["인덱스"],
    y=compare_df["실제 불량"],
    name="실제 불량",
    line=dict(color="#e74c3c", width=1),
    opacity=0.7
))
fig_compare.add_trace(go.Scatter(
    x=compare_df["인덱스"],
    y=compare_df["이상 감지"],
    name="이상 감지",
    line=dict(color="#3498db", width=1),
    opacity=0.7
))
fig_compare.update_layout(title="실제 불량 라벨 vs AI 이상 감지")
st.plotly_chart(fig_compare, use_container_width=True)

# Document Parse 섹션
st.divider()
st.subheader("📄 IEEE 논문 Document Parse")

if run_doc_parse:
    with st.spinner("Upstage Document Parse로 논문 파싱 중..."):
        paper_text = parse_paper_with_document_parse("data/paper1_anomaly.pdf")
        domain_knowledge = extract_domain_knowledge(paper_text)
    st.success(f"파싱 완료 - {len(paper_text)}자 추출")
    with st.expander("추출된 도메인 지식 보기"):
        st.text(domain_knowledge[:2000])
else:
    st.info("왼쪽 사이드바에서 'IEEE 논문 Document Parse' 체크하면 실행됩니다")
    domain_knowledge = ""

# LLM 분석 섹션
st.divider()
st.subheader("🤖 Upstage Solar LLM 분석")

if run_llm:
    with st.spinner("유사 케이스 검색 중..."):
        anomaly_description = f"다수 센서 이상 감지, 총 {len(anomaly_indices)}개 샘플"
        similar_case, _ = search_similar_case(anomaly_description, domain_knowledge)

    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**유사 케이스:** {similar_case['description']}")
    with col2:
        st.warning(f"**수율 변화:** {similar_case['yield_drop']}")

    with st.spinner("Solar LLM 분석 중..."):
        llm_result = analyze_with_llm(anomaly_indices, similar_case, domain_knowledge)

    st.success("분석 완료")
    st.markdown("### 분석 결과")
    st.markdown(llm_result)
else:
    st.info("왼쪽 사이드바에서 'Solar LLM 분석 실행' 체크하면 실행됩니다")