import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data_loader import load_data

st.set_page_config(page_title="Module 1 – Data Preparation", page_icon="📋", layout="wide")
st.title("📋 Module 1: Maternal Health Data Preparation")
st.markdown("**Techniques:** Data cleaning, normalization · **Tool:** pandas · **Dataset:** 8,817 patients, 683 columns")
st.markdown("---")

with st.spinner("Loading dataset..."):
    df = load_data()

# ── Overview ──────────────────────────────────────────────────────────────────
st.subheader("🔍 Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Patients", f"{df.shape[0]:,}")
c2.metric("Total Columns", df.shape[1])
c3.metric("High Risk", f"{(df['Risk']=='high').sum():,}")
c4.metric("Low Risk",  f"{(df['Risk']=='low').sum():,}")

st.dataframe(df[["SN","age","height_cm","weight_kg","duration_of_pregnancy_weeks_",
                  "hypertension","diabetes_mellitus","hiv","Risk"]].head(20),
             use_container_width=True)

st.markdown("---")

# ── Missing Values ─────────────────────────────────────────────────────────────
st.subheader("🧹 Missing Value Report (Key Clinical Columns)")
key_cols = ["age","height_cm","weight_kg","duration_of_pregnancy_weeks_",
            "systolic_bp_v1","diastolic_bp_v1","hemoglobin_check_result_v1",
            "pulse_rate_v1","body_temperature_v1","weight_kg_v1","Risk"]

miss = df[key_cols].isnull().sum().reset_index()
miss.columns = ["Column", "Missing Count"]
miss["Missing %"] = (miss["Missing Count"] / len(df) * 100).round(2)
miss["Status"] = miss["Missing %"].apply(lambda x: "✅ OK" if x == 0 else ("⚠️ Minor" if x < 20 else "🔴 High"))
st.dataframe(miss, use_container_width=True)

st.markdown("---")

# ── Cleaning ──────────────────────────────────────────────────────────────────
st.subheader("⚙️ Data Cleaning & Normalization")

col1, col2 = st.columns(2)
with col1:
    fill_method = st.selectbox("Fill missing numeric values with:", ["Median (recommended)", "Mean", "Zero"])
with col2:
    drop_dupes = st.checkbox("Remove duplicate rows", value=True)

if st.button("🚀 Clean & Normalize Data"):
    cleaned = df.copy()

    if drop_dupes:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        st.info(f"Removed {before - len(cleaned)} duplicate rows.")

    num_cols = cleaned.select_dtypes(include=[np.number]).columns
    method = fill_method.split()[0].lower()
    if method == "median":
        cleaned[num_cols] = cleaned[num_cols].fillna(cleaned[num_cols].median())
    elif method == "mean":
        cleaned[num_cols] = cleaned[num_cols].fillna(cleaned[num_cols].mean())
    else:
        cleaned[num_cols] = cleaned[num_cols].fillna(0)

    # Min-Max normalize key numeric features
    normalize_cols = ["age","height_cm","weight_kg","systolic_bp_v1",
                      "diastolic_bp_v1","hemoglobin_check_result_v1","pulse_rate_v1"]
    for col in normalize_cols:
        if col in cleaned.columns:
            mn, mx = cleaned[col].min(), cleaned[col].max()
            if mx != mn:
                cleaned[col + "_norm"] = ((cleaned[col] - mn) / (mx - mn)).round(4)

    st.session_state["cleaned_df"] = cleaned
    st.success("✅ Data cleaned and normalized successfully!")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows After Cleaning", f"{cleaned.shape[0]:,}")
    c2.metric("Columns After Cleaning", cleaned.shape[1])
    c3.metric("Missing Values Remaining", int(cleaned[key_cols].isnull().sum().sum()))

    st.subheader("📊 Normalized Feature Preview")
    norm_preview_cols = [c for c in cleaned.columns if c.endswith("_norm")]
    st.dataframe(cleaned[norm_preview_cols].head(10).round(4), use_container_width=True)

    csv = cleaned[key_cols + norm_preview_cols].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Cleaned Data", csv, "cleaned_maternal_data.csv", "text/csv")

st.markdown("---")
st.subheader("📌 Parsed Blood Pressure Values (Sample)")
st.dataframe(df[["blood_pressure_v1","systolic_bp_v1","diastolic_bp_v1","Risk"]].dropna().head(15),
             use_container_width=True)