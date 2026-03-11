import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data_loader import load_data

st.set_page_config(page_title="Module 2 – Risk Pattern Analysis", page_icon="📊", layout="wide")
st.title("📊 Module 2: Pregnancy Risk Pattern Analysis")
st.markdown("**Techniques:** Statistical analysis, distribution plots · **Parameters:** Blood Pressure, Hemoglobin, Age")
st.markdown("---")

with st.spinner("Loading dataset..."):
    df = load_data()

COLORS = {"high": "#e74c3c", "low": "#2ecc71"}

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "👤 Age & Pregnancy", "🩺 Blood Pressure", "🔬 Hemoglobin",
    "📈 Distributions", "🔗 Correlation"
])

# ── Tab 1: Age & Pregnancy ─────────────────────────────────────────────────────
with tab1:
    st.subheader("Age Distribution by Risk")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    for risk_val, color in COLORS.items():
        subset = df[df["Risk"] == risk_val]["age"].dropna()
        axes[0].hist(subset, bins=20, alpha=0.6, color=color, label=risk_val.capitalize())
    axes[0].set_title("Age Distribution by Risk Level")
    axes[0].set_xlabel("Age (years)")
    axes[0].legend()

    # Age groups
    df["age_group"] = pd.cut(df["age"], bins=[10,18,25,30,35,45,60],
                              labels=["<18","18-25","25-30","30-35","35-45","45+"])
    age_risk = df.groupby(["age_group","Risk"]).size().unstack(fill_value=0)
    age_risk.plot(kind="bar", ax=axes[1], color=["#2ecc71","#e74c3c"], edgecolor="white")
    axes[1].set_title("Risk Count by Age Group")
    axes[1].set_xlabel("Age Group")
    axes[1].tick_params(axis='x', rotation=30)
    axes[1].legend(title="Risk")
    plt.tight_layout()
    st.pyplot(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Pregnancy Duration vs Risk")
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        for risk_val, color in COLORS.items():
            sub = df[df["Risk"] == risk_val]["duration_of_pregnancy_weeks_"].dropna()
            ax2.hist(sub, bins=20, alpha=0.6, color=color, label=risk_val.capitalize())
        ax2.set_xlabel("Pregnancy Duration (weeks)")
        ax2.set_title("Pregnancy Duration by Risk")
        ax2.legend()
        st.pyplot(fig2)

    with col2:
        st.subheader("Statistical Summary")
        summary = df.groupby("Risk")[["age","duration_of_pregnancy_weeks_","height_cm","weight_kg"]].agg(["mean","median","std"]).round(2)
        st.dataframe(summary, use_container_width=True)

# ── Tab 2: Blood Pressure ──────────────────────────────────────────────────────
with tab2:
    st.subheader("Blood Pressure Analysis")
    bp_df = df[["systolic_bp_v1","diastolic_bp_v1","Risk"]].dropna()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        bp_df.boxplot(column="systolic_bp_v1", by="Risk", ax=ax,
                      boxprops=dict(color="#e74c3c"),
                      medianprops=dict(color="#c0392b", linewidth=2))
        ax.set_title("Systolic BP by Risk")
        ax.set_xlabel("Risk Level")
        ax.set_ylabel("Systolic BP (mmHg)")
        plt.suptitle("")
        st.pyplot(fig)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        ax2.scatter(bp_df[bp_df["Risk"]=="low"]["systolic_bp_v1"],
                    bp_df[bp_df["Risk"]=="low"]["diastolic_bp_v1"],
                    alpha=0.3, color="#2ecc71", label="Low Risk", s=10)
        ax2.scatter(bp_df[bp_df["Risk"]=="high"]["systolic_bp_v1"],
                    bp_df[bp_df["Risk"]=="high"]["diastolic_bp_v1"],
                    alpha=0.3, color="#e74c3c", label="High Risk", s=10)
        ax2.axvline(140, color="black", linestyle="--", linewidth=1, label="Threshold 140")
        ax2.set_xlabel("Systolic BP")
        ax2.set_ylabel("Diastolic BP")
        ax2.set_title("Systolic vs Diastolic BP")
        ax2.legend(markerscale=3)
        st.pyplot(fig2)

    high_bp_count = (bp_df["systolic_bp_v1"] > 140).sum()
    pct = round(high_bp_count / len(bp_df) * 100, 1)
    c1, c2, c3 = st.columns(3)
    c1.metric("Patients with BP > 140", f"{high_bp_count:,}", f"{pct}% of dataset")
    c2.metric("Mean Systolic BP (High Risk)", f"{bp_df[bp_df['Risk']=='high']['systolic_bp_v1'].mean():.1f} mmHg")
    c3.metric("Mean Systolic BP (Low Risk)",  f"{bp_df[bp_df['Risk']=='low']['systolic_bp_v1'].mean():.1f} mmHg")

# ── Tab 3: Hemoglobin ──────────────────────────────────────────────────────────
with tab3:
    st.subheader("Hemoglobin Level Analysis")
    hb_df = df[["hemoglobin_check_result_v1","Risk"]].dropna()
    hb_df = hb_df[hb_df["hemoglobin_check_result_v1"] < 20]  # remove outliers

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        for risk_val, color in COLORS.items():
            sub = hb_df[hb_df["Risk"] == risk_val]["hemoglobin_check_result_v1"]
            sns.kdeplot(sub, ax=ax, color=color, label=risk_val.capitalize(), fill=True, alpha=0.3)
        ax.axvline(11, color="black", linestyle="--", linewidth=1.2, label="Anaemia Threshold (11)")
        ax.set_xlabel("Hemoglobin (g/dL)")
        ax.set_title("Hemoglobin Distribution by Risk")
        ax.legend()
        st.pyplot(fig)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        hb_df.boxplot(column="hemoglobin_check_result_v1", by="Risk", ax=ax2,
                      boxprops=dict(color="#c0392b"),
                      medianprops=dict(color="#e74c3c", linewidth=2))
        ax2.set_title("Hemoglobin Box Plot by Risk")
        ax2.set_xlabel("Risk Level")
        ax2.set_ylabel("Hemoglobin (g/dL)")
        plt.suptitle("")
        st.pyplot(fig2)

    low_hb = (hb_df["hemoglobin_check_result_v1"] < 11).sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Anaemic Patients (Hb < 11)", f"{low_hb:,}", f"{round(low_hb/len(hb_df)*100,1)}%")
    c2.metric("Mean Hb – High Risk", f"{hb_df[hb_df['Risk']=='high']['hemoglobin_check_result_v1'].mean():.2f} g/dL")
    c3.metric("Mean Hb – Low Risk",  f"{hb_df[hb_df['Risk']=='low']['hemoglobin_check_result_v1'].mean():.2f} g/dL")

# ── Tab 4: Custom Distribution ─────────────────────────────────────────────────
with tab4:
    st.subheader("Custom Distribution Explorer")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    useful = ["age","height_cm","weight_kg","duration_of_pregnancy_weeks_",
              "systolic_bp_v1","diastolic_bp_v1","hemoglobin_check_result_v1",
              "pulse_rate_v1","weight_kg_v1","no_pregnancy"]
    available = [c for c in useful if c in df.columns]
    col1, col2 = st.columns(2)
    with col1:
        sel_col = st.selectbox("Select column:", available)
    with col2:
        plot_type = st.selectbox("Plot type:", ["Histogram (by Risk)", "Box Plot", "Violin Plot"])

    plot_df = df[[sel_col, "Risk"]].dropna()
    plot_df = plot_df[pd.to_numeric(plot_df[sel_col], errors="coerce").notna()]
    plot_df[sel_col] = pd.to_numeric(plot_df[sel_col])

    fig, ax = plt.subplots(figsize=(9, 4))
    if plot_type == "Histogram (by Risk)":
        for risk_val, color in COLORS.items():
            ax.hist(plot_df[plot_df["Risk"]==risk_val][sel_col], bins=25,
                    alpha=0.6, color=color, label=risk_val.capitalize())
        ax.legend()
    elif plot_type == "Box Plot":
        plot_df.boxplot(column=sel_col, by="Risk", ax=ax)
        plt.suptitle("")
    elif plot_type == "Violin Plot":
        sns.violinplot(data=plot_df, x="Risk", y=sel_col, ax=ax,
                       palette={"high":"#e74c3c","low":"#2ecc71"})
    ax.set_title(f"{sel_col} — {plot_type}")
    st.pyplot(fig)

# ── Tab 5: Correlation ─────────────────────────────────────────────────────────
with tab5:
    st.subheader("Correlation Heatmap – Key Clinical Features")
    corr_cols = ["age","height_cm","weight_kg","duration_of_pregnancy_weeks_",
                 "systolic_bp_v1","diastolic_bp_v1","hemoglobin_check_result_v1",
                 "pulse_rate_v1","risk_binary"]
    corr_df = df[corr_cols].dropna()
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="RdYlGn",
                ax=ax, linewidths=0.5, square=True)
    ax.set_title("Correlation Matrix (clinical features + risk_binary)", fontsize=13)
    plt.tight_layout()
    st.pyplot(fig)