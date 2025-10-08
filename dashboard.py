import streamlit as st
import pandas as pd
import plotly.express as px
import json
import os
from streamlit_autorefresh import st_autorefresh

st.set_page_config(layout="wide", page_title="SwarmShield SIEM")

st_autorefresh(interval=5000, limit=None, key="dashboard_refresh")

# Header with company branding
col_logo, col_title = st.columns([1, 4])

with col_logo:
    st.markdown("""
        <div style='padding: 10px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    border-radius: 10px; text-align: center; margin-top: 10px;'>
            <h2 style='color: white; margin: 0; font-family: "Helvetica Neue", sans-serif; 
                       font-weight: 700; letter-spacing: 1px;'>SternLuck</h2>
        </div>
    """, unsafe_allow_html=True)

with col_title:
    st.markdown("""
        <div style='margin-top: 15px;'>
            <h1 style='margin: 0; color: #1f2937; font-family: "Helvetica Neue", sans-serif;'>
                AI Powered SIEM Dashboard
            </h1>
            <h2 style='margin: 5px 0 0 0; color: #667eea; font-family: "Helvetica Neue", sans-serif; 
                       font-weight: 600; font-size: 1.8rem;'>
                SwarmShield
            </h2>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<hr style='margin: 20px 0; border: none; border-top: 2px solid #e5e7eb;'>", unsafe_allow_html=True)

ALERTS_FILE = "output/alerts.json"

@st.cache_data(ttl=5)
def load_data():
    """Loads processed logs and generated alerts, handling potential errors."""
    try:
        df = pd.read_csv("data/processed_all.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        st.warning("Log data file ('data/processed_all.csv') not found or is empty. Please run the main pipeline.")
        df = pd.DataFrame(columns=["action", "stage"])

    alerts = []
    if os.path.exists(ALERTS_FILE):
        try:
            with open(ALERTS_FILE, "r") as f:
                alerts = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            alerts = []
    return df, alerts

df, alerts = load_data()

st.sidebar.header("Filters")

if alerts:
    priority_options = ["All"] + sorted(list(set([alert["priority"] for alert in alerts])))
    selected_priority = st.sidebar.selectbox("Filter by Priority", priority_options)

    if selected_priority != "All":
        alerts = [alert for alert in alerts if alert["priority"] == selected_priority]
else:
    st.sidebar.info("No alerts to filter.")


col1, col2, col3 = st.columns(3)
col1.metric("Total Logs", f"{len(df):,}")

anomalies_count = 0
if "stage" in df.columns:
    anomalies_count = len(df[df["stage"] == 1])
col2.metric("Anomalies Detected", f"{anomalies_count:,}")

if alerts:
    highest_priority = max(alerts, key=lambda x: ({"High": 3, "Medium": 2, "Low": 1}).get(x.get("priority", "Low"), 0))
    col3.metric("Highest Alert Priority", highest_priority.get("priority", "N/A").upper())
else:
    col3.metric("Alerts Generated", 0)

st.markdown("--- ")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Top 5 Actions in Logs")
    if not df.empty and "action" in df.columns:
        threat_counts = df["action"].value_counts().head(5)
        st.bar_chart(threat_counts, use_container_width=True)
    else:
        st.info("No log actions to display.")

with col2:
    st.subheader("Alerts by Priority")
    if alerts:
        priority_counts = pd.Series([alert["priority"] for alert in alerts]).value_counts()
        fig = px.pie(
            priority_counts,
            values=priority_counts.values,
            names=priority_counts.index,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No alerts to display.")

st.markdown("--- ")

st.subheader("Generated Threat Alerts")

if alerts:
    for alert in alerts:
        with st.expander(f"{alert['priority']}: {alert['title']}"):
            st.write(f"**Description:** {alert['description']}")
            st.write(f"**Timestamp:** {alert['timestamp']}")
            st.write("**Details:**")
            st.json(alert["details"])
else:
    st.info("No alerts generated yet. Run the main pipeline to generate alerts.")
