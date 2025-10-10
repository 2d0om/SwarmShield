import streamlit as st
import pandas as pd
import plotly.express as px
import json
import os
from streamlit_autorefresh import st_autorefresh

# --- Page Configuration ---
st.set_page_config(
    layout="wide",
    page_title="SwarmShield SIEM",
    page_icon="ðŸ›¡ï¸️"
)

# --- Custom CSS for Dark Theme and Styling ---
st.markdown("""
    <style>
        /* Core dark theme */
        .stApp {
            background-color: #1a1f2e;
            color: #e0e0e0;
        }
        
        /* Sidebar styling */
        .st-emotion-cache-16txtl3 {
            background-color: #131720;
            border-right: 1px solid #3a4eff;
        }

        /* Metric cards */
        .metric-card {
            background-color: #252c40;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 4px 12px 0 rgba(0, 0, 0, 0.1);
            border: 1px solid #3a4eff;
            transition: transform 0.2s;
        }
        .metric-card:hover {
            transform: translateY(-5px);
        }
        .metric-label {
            font-size: 1rem;
            color: #a0a0a0;
            font-weight: 500;
        }
        .metric-value {
            font-size: 2.5rem;
            font-weight: 700;
            color: #ffffff;
        }

        /* Headers and titles */
        h1, h2, h3, h4, h5, h6 {
            color: #ffffff;
            font-family: 'Helvetica Neue', sans-serif;
        }
        
        /* Expander styling for alerts */
        .st-emotion-cache-p5msec {
            border: 1px solid #3a4eff;
            border-radius: 8px;
            background-color: #252c40;
        }
        .st-emotion-cache-p5msec p {
            font-size: 1rem;
        }

    </style>
""", unsafe_allow_html=True)


# --- Auto-refresh ---
st_autorefresh(interval=5000, limit=None, key="dashboard_refresh")

# --- Header ---
col_logo, col_title = st.columns([1, 4])
with col_logo:
    st.markdown("""
        <div style='padding: 10px; background: linear-gradient(135deg, #3a4eff 0%, #6366f1 100%); 
                    border-radius: 10px; text-align: center; margin-top: 10px;'>
            <h2 style='color: white; margin: 0; font-family: "Helvetica Neue", sans-serif; 
                       font-weight: 700; letter-spacing: 1px;'>SternLuck</h2>
        </div>
    """, unsafe_allow_html=True)

with col_title:
    st.markdown("""
        <div style='margin-top: 15px;'>
            <h1 style='margin: 0; color: #ffffff; font-family: "Helvetica Neue", sans-serif;'>
                AI Powered SIEM Dashboard
            </h1>
            <h2 style='margin: 5px 0 0 0; color: #6366f1; font-family: "Helvetica Neue", sans-serif; 
                       font-weight: 600; font-size: 1.8rem;'>
                SwarmShield
            </h2>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<hr style='margin: 20px 0; border: none; border-top: 1px solid #3a4eff;'>", unsafe_allow_html=True)


# --- Data Loading ---
ALERTS_FILE = "output/alerts.json"

@st.cache_data(ttl=5)
def load_data():
    """Loads processed logs and generated alerts."""
    try:
        df = pd.read_csv("data/processed_all.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        st.warning("Log data file ('data/processed_all.csv') not found or is empty.")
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

# --- Sidebar Filters ---
with st.sidebar:
    st.header("Filters")
    if alerts:
        priority_options = ["All"] + sorted(list(set([alert["priority"] for alert in alerts])))
        selected_priority = st.selectbox("Filter by Priority", priority_options)

        if selected_priority != "All":
            alerts = [alert for alert in alerts if alert["priority"] == selected_priority]
    else:
        st.info("No alerts to filter.")

# --- KPI Metrics ---
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Logs</div>
            <div class="metric-value">{len(df):,}</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    anomalies_count = len(df[df["stage"] == 1]) if "stage" in df.columns else 0
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Anomalies Detected</div>
            <div class="metric-value">{anomalies_count:,}</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    if alerts:
        highest_priority = max(alerts, key=lambda x: ({"High": 3, "Medium": 2, "Low": 1}).get(x.get("priority", "Low"), 0))
        priority_val = highest_priority.get("priority", "N/A").upper()
    else:
        priority_val = "N/A"
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Highest Alert Priority</div>
            <div class="metric-value">{priority_val}</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- Charts ---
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
            color_discrete_map={"High": "#ff4d4d", "Medium": "#ffc107", "Low": "#28a745"}
        )
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            legend_font_color="#ffffff"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No alerts to display.")

st.markdown("<hr style='margin: 20px 0; border: none; border-top: 1px solid #3a4eff;'>", unsafe_allow_html=True)

# --- Generated Threat Alerts ---
st.subheader("Generated Threat Alerts")

def get_priority_indicator(priority):
    if priority == "High":
        return "ðŸ”´"
    elif priority == "Medium":
        return "ðŸŸ¡"
    elif priority == "Low":
        return "ðŸŸ¢"
    return ""

if alerts:
    for alert in sorted(alerts, key=lambda x: ({"High": 3, "Medium": 2, "Low": 1}).get(x.get("priority", "Low"), 0), reverse=True):
        indicator = get_priority_indicator(alert['priority'])
        with st.expander(f"{indicator} **{alert['priority']}**: {alert['title']}"):
            st.write(f"**Description:** {alert['description']}")
            st.write(f"**Timestamp:** {alert['timestamp']}")
            st.write("**Details:**")
            st.json(alert["details"])
else:
    st.info("No alerts generated yet.")