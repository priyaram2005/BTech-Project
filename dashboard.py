import streamlit as st
import pandas as pd
import plotly.express as px
import base64
from streamlit_autorefresh import st_autorefresh

# =========================
# AUTO REFRESH (every 5 sec)
# =========================
st_autorefresh(interval=5000, key="refresh")

st.set_page_config(layout="wide")

# =========================
# LOAD VIDEO AS BASE64
# =========================
video_path = r"C:\Users\Priya\Desktop\SpaceDebris\background.mp4"

with open(video_path, "rb") as f:
    video_bytes = f.read()
video_base64 = base64.b64encode(video_bytes).decode()

# =========================
# GLOBAL STYLING + VIDEO BG
# =========================
st.markdown(
    f"""
    <style>

    /* Remove white backgrounds */
    .stApp {{
        background: transparent !important;
    }}

    div[data-testid="stVerticalBlock"] {{
        background: transparent !important;
    }}

    /* Make ALL TEXT WHITE by default */
    html, body, [class*="css"] {{
        color: white !important;
    }}

    /* Background video */
    #bg-video {{
        position: fixed;
        top: 0;
        left: 0;
        min-width: 100%;
        min-height: 100%;
        z-index: -2;
        object-fit: cover;
        filter: brightness(0.55) contrast(1.15);
    }}

    /* Dark overlay */
    .video-overlay {{
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.45);
        z-index: -1;
    }}

    /* MAIN TITLE */
    .dashboard-title {{
        text-align: center;
        font-size: 50px;
        font-weight: 800;
        color: #e7c909;
        margin-top: -20px;
        margin-bottom: 30px;
    }}

    #analytics{{
        color: white;
    }}

    .st-emotion-cache-1q82h82{{
        color: #e7c909;
        margin-left: 150px;
    }}

    .st-emotion-cache-1q82h82 p{{
        color: white;
        font-size: 20px;
    }}

    /* Keep dataframe readable */
    div[data-testid="stDataFrame"] {{
        background: white !important;
        border-radius: 10px;
        padding: 10px;
    }}

    div[data-testid="stDataFrame"] th,
    div[data-testid="stDataFrame"] td {{
        text-align: center !important;
        color: black !important;
    }}

    </style>

    <video id="bg-video" autoplay loop muted playsinline>
        <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
    </video>

    <div class="video-overlay"></div>
    """,
    unsafe_allow_html=True
)

# =========================
# TITLE
# =========================
st.markdown(
    "<div class='dashboard-title'>🚀 Space Debris Collision Monitoring Dashboard</div>",
    unsafe_allow_html=True
)

# =========================
# LOAD CSV
# =========================
CSV_PATH = r"C:\Users\Priya\Desktop\SpaceDebris\collision_warnings.csv"

try:
    df = pd.read_csv(CSV_PATH)
    st.dataframe(df.tail(20), use_container_width=True)
except Exception:
    st.error("CSV not found or still updating...")
    st.stop()

# =========================
# CLEANING
# =========================
df["time_to_collision"] = pd.to_numeric(df["time_to_collision"], errors="coerce")

# =========================
# METRICS
# =========================
col1, col2, col3 = st.columns(3)

col1.metric("Total Alerts", len(df))
col2.metric("Unique Objects", df["track_id"].nunique())

if "HIGH" in df["risk_level"].values:
    highest_risk = "HIGH"
elif "MEDIUM" in df["risk_level"].values:
    highest_risk = "MEDIUM"
else:
    highest_risk = "LOW"

col3.metric("Risk of Collision", highest_risk)

# =========================
# ANALYTICS
# =========================
st.markdown("## 📊 Analytics")

colA, colB = st.columns(2)

with colA:
    risk_fig = px.histogram(
        df,
        x="risk_level",
        color="risk_level",
        title="Risk Distribution",
        height=300,
        color_discrete_map={
            "LOW": "#22c55e",
            "MEDIUM": "#facc15",
            "HIGH": "#ef4444"
        }
    )
    st.plotly_chart(risk_fig, use_container_width=True)

with colB:
    min_ttc_df = df.groupby("timestamp")["time_to_collision"].min().reset_index()

    ttc_fig = px.line(
        min_ttc_df,
        x="timestamp",
        y="time_to_collision",
        title="Minimum Time-to-Collision",
        markers=True,
        height=300
    )

    ttc_fig.update_traces(
        line=dict(color="#a855f7", width=3),
        marker=dict(size=6)
    )

    st.plotly_chart(ttc_fig, use_container_width=True)

# =========================
# FINAL ALERT BAR
# =========================
if highest_risk == "HIGH":
    final_message = (
        "🚨 HIGH collision risk detected. "
        "Minimum TTC indicates imminent threat. Immediate action required."
    )
    bar_color = "#ef4444"

elif highest_risk == "MEDIUM":
    final_message = (
        "⚠️ MEDIUM collision risk detected. "
        "Prepare avoidance maneuvers."
    )
    bar_color = "#facc15"

else:
    final_message = (
        "✅ All detected debris are low-risk. Safe orbital conditions."
    )
    bar_color = "#22c55e"

st.markdown("---")
st.markdown(
    f"""
    <div style="
        background-color: {bar_color};
        padding: 18px;
        border-radius: 8px;
        text-align: center;
        font-size: 22px;
        color: black;
        font-weight: 600;
    ">
        {final_message}
    </div>
    """,
    unsafe_allow_html=True
)
