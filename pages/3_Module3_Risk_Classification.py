import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data_loader import load_data

st.set_page_config(page_title="Module 3 – Risk Classification", page_icon="🤖", layout="wide")
st.title("🤖 Module 3: Risk Classification Modeling")
st.markdown("**Techniques:** Logistic Regression, K-Means Clustering · **Outcome:** Early warning classification")
st.markdown("---")

with st.spinner("Loading dataset..."):
    df = load_data()

# Feature set built from real columns
FEATURE_OPTIONS = {
    "age": "Age",
    "height_cm": "Height (cm)",
    "weight_kg": "Weight (kg)",
    "duration_of_pregnancy_weeks_": "Pregnancy Duration (weeks)",
    "systolic_bp_v1": "Systolic BP (visit 1)",
    "diastolic_bp_v1": "Diastolic BP (visit 1)",
    "hemoglobin_check_result_v1": "Hemoglobin (visit 1)",
    "pulse_rate_v1": "Pulse Rate (visit 1)",
    "no_pregnancy": "Number of Pregnancies",
    "hypertension_bin": "Hypertension (0/1)",
    "diabetes_mellitus_bin": "Diabetes (0/1)",
    "hiv_bin": "HIV (0/1)",
}

available_features = [k for k in FEATURE_OPTIONS if k in df.columns]

tab1, tab2 = st.tabs(["📌 Logistic Regression", "🔵 K-Means Clustering"])

# ── LOGISTIC REGRESSION ────────────────────────────────────────────────────────
with tab1:
    st.subheader("📌 Logistic Regression – High vs Low Risk Classification")

    selected = st.multiselect(
        "Select features for the model:",
        options=available_features,
        default=available_features[:6],
        format_func=lambda x: FEATURE_OPTIONS[x]
    )

    test_size = st.slider("Test set size:", 0.1, 0.4, 0.2, 0.05)

    if st.button("🚀 Train Logistic Regression Model") and selected:
        model_df = df[selected + ["risk_binary"]].dropna()

        X = model_df[selected]
        y = model_df["risk_binary"]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=y
        )

        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  f"{acc*100:.2f}%")
        c2.metric("AUC Score", f"{auc:.4f}")
        c3.metric("Train Size", f"{len(X_train):,}")
        c4.metric("Test Size",  f"{len(X_test):,}")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
                        xticklabels=["Low Risk","High Risk"],
                        yticklabels=["Low Risk","High Risk"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            st.pyplot(fig)

        with col2:
            st.markdown("#### ROC Curve")
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            ax2.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"AUC = {auc:.3f}")
            ax2.plot([0,1],[0,1], "k--", linewidth=1)
            ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
            ax2.set_title("ROC Curve"); ax2.legend()
            st.pyplot(fig2)

        with col3:
            st.markdown("#### Feature Importance")
            coef_df = pd.DataFrame({
                "Feature": [FEATURE_OPTIONS[f] for f in selected],
                "Coefficient": model.coef_[0]
            }).sort_values("Coefficient")
            fig3, ax3 = plt.subplots(figsize=(5, 4))
            colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in coef_df["Coefficient"]]
            ax3.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors)
            ax3.axvline(0, color="black", linewidth=0.8)
            ax3.set_title("Coefficients (+ = High Risk)")
            plt.tight_layout()
            st.pyplot(fig3)

        st.markdown("#### Classification Report")
        report = classification_report(y_test, y_pred,
                                        target_names=["Low Risk","High Risk"],
                                        output_dict=True)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

# ── K-MEANS CLUSTERING ─────────────────────────────────────────────────────────
with tab2:
    st.subheader("🔵 K-Means Clustering – Patient Risk Groups")

    col1, col2 = st.columns(2)
    with col1:
        cluster_feats = st.multiselect(
            "Select features for clustering:",
            options=available_features,
            default=["systolic_bp_v1","hemoglobin_check_result_v1","age"],
            format_func=lambda x: FEATURE_OPTIONS[x]
        )
    with col2:
        n_clusters = st.slider("Number of clusters:", 2, 6, 3)

    if st.button("🚀 Run Clustering") and len(cluster_feats) >= 2:
        cl_df = df[cluster_feats + ["Risk"]].dropna()

        scaler2 = StandardScaler()
        X_cl = scaler2.fit_transform(cl_df[cluster_feats])

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cl_df = cl_df.copy()
        cl_df["Cluster"] = kmeans.fit_predict(X_cl)
        cl_df["ClusterLabel"] = cl_df["Cluster"].apply(lambda x: f"Group {x+1}")

        st.success(f"✅ Patients grouped into {n_clusters} clusters!")

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Cluster Size & Risk Distribution")
            cluster_risk = cl_df.groupby(["ClusterLabel","Risk"]).size().unstack(fill_value=0)
            fig, ax = plt.subplots(figsize=(7, 4))
            cluster_risk.plot(kind="bar", ax=ax,
                              color=["#2ecc71","#e74c3c"], edgecolor="white")
            ax.set_title("Risk Distribution per Cluster")
            ax.set_xlabel("Cluster"); ax.tick_params(axis="x", rotation=0)
            ax.legend(title="Risk")
            st.pyplot(fig)

        with col_b:
            st.markdown("#### Cluster Mean Feature Values")
            summary = cl_df.groupby("ClusterLabel")[cluster_feats].mean().round(2)
            summary.columns = [FEATURE_OPTIONS[c] for c in summary.columns]
            st.dataframe(summary, use_container_width=True)

        st.markdown("#### Scatter Plot (first two features)")
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        palette = ["#e74c3c","#e67e22","#f1c40f","#2ecc71","#3498db","#9b59b6"]
        for i in range(n_clusters):
            mask = cl_df["Cluster"] == i
            ax2.scatter(cl_df.loc[mask, cluster_feats[0]],
                        cl_df.loc[mask, cluster_feats[1]],
                        alpha=0.4, color=palette[i], label=f"Group {i+1}", s=15)
        ax2.set_xlabel(FEATURE_OPTIONS[cluster_feats[0]])
        ax2.set_ylabel(FEATURE_OPTIONS[cluster_feats[1]])
        ax2.set_title("Patient Risk Clusters")
        ax2.legend()
        st.pyplot(fig2)