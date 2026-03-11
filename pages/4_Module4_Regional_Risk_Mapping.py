import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data_loader import load_data

st.set_page_config(page_title="Module 4 – Risk Mapping", page_icon="🗺️", layout="wide")
st.title("🗺️ Module 4: Regional Health Risk Mapping")
st.markdown("**Techniques:** Geospatial / categorical risk analysis · **Outcome:** Risk zone maps by patient groups")
st.markdown("---")

with st.spinner("Loading dataset..."):
    df = load_data()

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Age Group Risk Zones",
    "🩺 Condition Risk Map",
    "🤰 Pregnancy Stage Risk",
    "📋 Full Risk Report"
])

# ── Tab 1: Age Group Risk Zones ────────────────────────────────────────────────
with tab1:
    st.subheader("Risk Zones by Age Group")

    df["age_group"] = pd.cut(df["age"],
                              bins=[10,18,25,30,35,45,70],
                              labels=["Under 18","18–25","25–30","30–35","35–45","Over 45"])
    age_risk = df.groupby("age_group")["risk_binary"].agg(
        Total="count", HighRisk="sum"
    ).reset_index()
    age_risk["LowRisk"]     = age_risk["Total"] - age_risk["HighRisk"]
    age_risk["HighRisk%"]   = (age_risk["HighRisk"] / age_risk["Total"] * 100).round(1)
    age_risk["RiskCategory"] = age_risk["HighRisk%"].apply(
        lambda x: "🔴 High Risk Zone" if x >= 65 else ("🟠 Medium Risk Zone" if x >= 45 else "🟢 Low Risk Zone")
    )

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["#e74c3c" if r >= 65 else "#e67e22" if r >= 45 else "#2ecc71"
                  for r in age_risk["HighRisk%"]]
        bars = ax.bar(age_risk["age_group"].astype(str), age_risk["HighRisk%"], color=colors, edgecolor="white")
        ax.axhline(65, color="#c0392b", linestyle="--", linewidth=1, label="High Risk Threshold (65%)")
        ax.axhline(45, color="#e67e22", linestyle="--", linewidth=1, label="Medium Threshold (45%)")
        ax.set_ylabel("High Risk %")
        ax.set_title("High Risk % by Age Group")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8)
        plt.xticks(rotation=30, ha="right")
        for bar, val in zip(bars, age_risk["HighRisk%"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{val}%", ha="center", fontsize=9)
        st.pyplot(fig)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        x = np.arange(len(age_risk))
        ax2.bar(x - 0.2, age_risk["HighRisk"],  width=0.4, color="#e74c3c", label="High Risk")
        ax2.bar(x + 0.2, age_risk["LowRisk"],   width=0.4, color="#2ecc71", label="Low Risk")
        ax2.set_xticks(x); ax2.set_xticklabels(age_risk["age_group"].astype(str), rotation=30, ha="right")
        ax2.set_title("High vs Low Risk Count by Age Group")
        ax2.legend()
        st.pyplot(fig2)

    st.dataframe(age_risk.rename(columns={"age_group":"Age Group"}), use_container_width=True)

# ── Tab 2: Condition Risk Map ──────────────────────────────────────────────────
with tab2:
    st.subheader("Risk Rate by Medical Condition")

    conditions = {
        "hypertension":      "Hypertension",
        "diabetes_mellitus": "Diabetes",
        "hiv":               "HIV",
        "smoking":           "Smoking",
        "use_of_alcohol":    "Alcohol Use",
        "vaginal_bleeding":  "Vaginal Bleeding",
        "twin_pregnancy":    "Twin Pregnancy",
    }
    available_conditions = {k: v for k, v in conditions.items() if k in df.columns}

    rows = []
    for col, label in available_conditions.items():
        sub = df[[col, "risk_binary"]].dropna()
        sub[col] = sub[col].astype(str).str.lower()
        yes_grp = sub[sub[col] == "yes"]
        no_grp  = sub[sub[col] == "no"]
        rows.append({
            "Condition": label,
            "With Condition (High Risk %)": round(yes_grp["risk_binary"].mean() * 100, 1) if len(yes_grp) else 0,
            "Without Condition (High Risk %)": round(no_grp["risk_binary"].mean() * 100, 1) if len(no_grp) else 0,
            "Patients With": len(yes_grp),
        })
    cond_df = pd.DataFrame(rows).sort_values("With Condition (High Risk %)", ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 5))
        x = np.arange(len(cond_df))
        ax.barh(cond_df["Condition"], cond_df["With Condition (High Risk %)"],
                color="#e74c3c", label="With Condition")
        ax.barh(cond_df["Condition"], cond_df["Without Condition (High Risk %)"],
                color="#bdc3c7", alpha=0.6, label="Without Condition")
        ax.set_xlabel("High Risk %")
        ax.set_title("High Risk Rate: With vs Without Condition")
        ax.legend()
        st.pyplot(fig)

    with col2:
        st.dataframe(cond_df, use_container_width=True)

    # Risk flags
    st.markdown("#### ⚠️ High Risk Condition Alerts")
    for _, row in cond_df.iterrows():
        diff = row["With Condition (High Risk %)"] - row["Without Condition (High Risk %)"]
        if diff > 5:
            st.error(f"**{row['Condition']}** → {row['With Condition (High Risk %)']}% high-risk rate when present (+{diff:.1f}% vs without)")

# ── Tab 3: Pregnancy Stage Risk ────────────────────────────────────────────────
with tab3:
    st.subheader("Risk Distribution by Pregnancy Stage")

    df["preg_stage"] = pd.cut(df["duration_of_pregnancy_weeks_"],
                               bins=[0, 12, 27, 42, 100],
                               labels=["1st Trimester\n(≤12w)", "2nd Trimester\n(13-27w)",
                                       "3rd Trimester\n(28-42w)", "Post-term\n(>42w)"])

    stage_risk = df.groupby("preg_stage")["risk_binary"].agg(
        Total="count", HighRisk="sum"
    ).reset_index()
    stage_risk["HighRisk%"] = (stage_risk["HighRisk"] / stage_risk["Total"] * 100).round(1)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["#3498db","#2ecc71","#e67e22","#e74c3c"]
        bars = ax.bar(stage_risk["preg_stage"].astype(str), stage_risk["HighRisk%"],
                      color=colors[:len(stage_risk)], edgecolor="white")
        for bar, val in zip(bars, stage_risk["HighRisk%"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{val}%", ha="center", fontsize=11, fontweight="bold")
        ax.set_ylabel("High Risk %")
        ax.set_title("High Risk % by Pregnancy Stage")
        ax.set_ylim(0, 100)
        st.pyplot(fig)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sizes  = stage_risk["Total"]
        labels = [f"{s}\n({t} patients)" for s, t in
                  zip(stage_risk["preg_stage"].astype(str), stage_risk["Total"])]
        ax2.pie(sizes, labels=labels, autopct="%1.1f%%",
                colors=colors[:len(stage_risk)], startangle=90)
        ax2.set_title("Patient Count by Pregnancy Stage")
        st.pyplot(fig2)

    # BP trend across visits
    st.subheader("📈 Blood Pressure Trend Across Visits")
    bp_visits = {}
    for v in range(1, 9):
        col_name = f"blood_pressure_v{v}"
        if col_name in df.columns:
            sys_col = f"systolic_bp_v{v}" if f"systolic_bp_v{v}" in df.columns else None
            if sys_col:
                bp_visits[f"Visit {v}"] = df[sys_col].mean()
            else:
                def parse_sys(x):
                    try: return float(str(x).split("/")[0])
                    except: return np.nan
                bp_visits[f"Visit {v}"] = df[col_name].apply(parse_sys).mean()

    if bp_visits:
        fig3, ax3 = plt.subplots(figsize=(9, 4))
        visits = list(bp_visits.keys())
        values = list(bp_visits.values())
        ax3.plot(visits, values, marker="o", color="#e74c3c", linewidth=2, markersize=8)
        ax3.fill_between(visits, values, alpha=0.15, color="#e74c3c")
        ax3.axhline(140, color="black", linestyle="--", linewidth=1, label="Hypertension threshold")
        ax3.set_ylabel("Mean Systolic BP (mmHg)")
        ax3.set_title("Mean Systolic Blood Pressure Across Antenatal Visits")
        ax3.legend()
        st.pyplot(fig3)

# ── Tab 4: Full Risk Report ────────────────────────────────────────────────────
with tab4:
    st.subheader("📋 Complete Risk Summary Report")

    total   = len(df)
    high    = (df["risk_binary"] == 1).sum()
    low     = (df["risk_binary"] == 0).sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Patients", f"{total:,}")
    c2.metric("High Risk",  f"{high:,}", f"{round(high/total*100,1)}%")
    c3.metric("Low Risk",   f"{low:,}",  f"{round(low/total*100,1)}%")

    st.markdown("#### Key Statistics by Risk Group")
    summary_cols = ["age","height_cm","weight_kg","duration_of_pregnancy_weeks_",
                    "systolic_bp_v1","diastolic_bp_v1","hemoglobin_check_result_v1"]
    summary_cols = [c for c in summary_cols if c in df.columns]
    summary = df.groupby("Risk")[summary_cols].mean().round(2).T
    summary.index = ["Age","Height (cm)","Weight (kg)","Pregnancy Weeks",
                     "Systolic BP","Diastolic BP","Hemoglobin"][:len(summary)]
    st.dataframe(summary, use_container_width=True)

    csv = df[["SN","age","Risk","systolic_bp_v1","hemoglobin_check_result_v1",
              "duration_of_pregnancy_weeks_","hypertension","diabetes_mellitus"]].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Risk Summary CSV", csv, "risk_summary_report.csv", "text/csv")