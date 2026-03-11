import pandas as pd
import numpy as np
import streamlit as st

@st.cache_data
def load_data():
    df = pd.read_csv("maternal_dataset_csv.csv", low_memory=False)

    # Parse systolic BP from "120/80" format
    def parse_systolic(bp):
        try:
            return float(str(bp).split("/")[0])
        except:
            return np.nan

    def parse_diastolic(bp):
        try:
            return float(str(bp).split("/")[1])
        except:
            return np.nan

    df["systolic_bp_v1"]  = df["blood_pressure_v1"].apply(parse_systolic)
    df["diastolic_bp_v1"] = df["blood_pressure_v1"].apply(parse_diastolic)

    # Clean numeric columns
    for col in ["weight_kg", "pulse_rate_v1", "body_temperature_v1", "respiratory_rate_v1"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Binary risk
    df["risk_binary"] = (df["Risk"].str.lower() == "high").astype(int)

    # Binary disease flags
    for col in ["hypertension", "diabetes_mellitus", "hiv", "smoking", "use_of_alcohol"]:
        if col in df.columns:
            df[col + "_bin"] = (df[col].str.lower() == "yes").astype(int)

    return df