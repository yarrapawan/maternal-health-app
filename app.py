import streamlit as st

st.set_page_config(
    page_title="Women's Healthcare Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
body { background-color: #fff5f5; }
.main-title { font-size: 2.6rem; font-weight: 800; color: #c0392b; text-align: center; }
.sub-title  { font-size: 1.1rem; color: #7f8c8d; text-align: center; margin-bottom: 1.5rem; }
.card {
    background: #fff;
    border-left: 5px solid #e74c3c;
    padding: 1rem 1.4rem;
    border-radius: 10px;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
}
.stat-box {
    background: #fdecea;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🏥 Women\'s Healthcare Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Maternal Risk Monitoring System · 8,817 Patients · Real Dataset</div>', unsafe_allow_html=True)

# Dataset stats
col1, col2, col3, col4 = st.columns(4)
col1.markdown('<div class="stat-box"><h2>8,817</h2><p>Total Patients</p></div>', unsafe_allow_html=True)
col2.markdown('<div class="stat-box"><h2>683</h2><p>Data Columns</p></div>', unsafe_allow_html=True)
col3.markdown('<div class="stat-box"><h2>62.5%</h2><p>High Risk Cases</p></div>', unsafe_allow_html=True)
col4.markdown('<div class="stat-box"><h2>4</h2><p>Analysis Modules</p></div>', unsafe_allow_html=True)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    st.markdown('<div class="card"><h4>📋 Module 1 — Data Preparation</h4>Auto-loads your dataset, cleans missing values, parses blood pressure & hemoglobin, normalizes key features.</div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><h4>📊 Module 2 — Risk Pattern Analysis</h4>Age distribution, BP analysis, hemoglobin trends, correlation heatmap across clinical visits.</div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="card"><h4>🤖 Module 3 — Risk Classification</h4>Logistic Regression & K-Means Clustering on real patient features to classify high vs low risk.</div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><h4>🗺️ Module 4 — Risk Mapping</h4>Risk analysis by age group, pregnancy duration, hypertension, diabetes, HIV status and more.</div>', unsafe_allow_html=True)

st.markdown("---")
st.info("👈 Use the **sidebar** to navigate between modules. The dataset is pre-loaded — no upload needed!")
st.caption("Dataset: 8,817 maternal health records | Risk labels: High / Low | Source: Your uploaded CSV")