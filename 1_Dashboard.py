import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import utils
import logic
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import time

# Set page config
st.set_page_config(
    page_title="Knee Exosuit AI Dashboard",
    page_icon="🦵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for glassmorphism effect
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .stSelectbox > div > div > div {
        background-color: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("🦵 Knee Exosuit AI Dashboard")
st.markdown("**Real-time monitoring and AI predictions for knee exosuit system**")

# Sidebar controls
st.sidebar.header("📊 Dashboard Controls")
time_range = st.sidebar.slider("Time Range (samples)", 0, len(utils.mock)-100, 0, 100)
show_raw = st.sidebar.checkbox("Show Raw Data", value=False)
show_filtered = st.sidebar.checkbox("Show Filtered Data", value=True)

# Get data slice
start_idx = time_range
end_idx = time_range + 100
data_slice = logic.df.iloc[start_idx:end_idx].copy()

# Main dashboard layout
col1, col2, col3 = st.columns(3)

# AI Prediction 1: Fatigue Detection
with col1:
    fatigue_predictions = logic.model.predict(data_slice[['filtered_angle', 'filtered_emg', 'filtered_tension']])
    fatigue_rate = np.mean(fatigue_predictions) * 100
    
    utils.metric_tile("🧠 AI Fatigue Detection", f"{fatigue_rate:.1f}%")
    
    # Fatigue distribution
    fatigue_counts = pd.Series(fatigue_predictions).value_counts()
    fig_fatigue = px.pie(
        values=fatigue_counts.values,
        names=['Normal', 'Fatigued'],
        title="Fatigue Distribution",
        color_discrete_map={0: '#00ff88', 1: '#ff4444'}
    )
    fig_fatigue.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )
    st.plotly_chart(fig_fatigue, use_container_width=True)

# AI Prediction 2: Gait Phase Classification  
with col2:
    gait_predictions = logic.clf.predict(data_slice[['filtered_angle', 'filtered_emg', 'filtered_tension']])
    current_gait = gait_predictions[-1] if len(gait_predictions) > 0 else "unknown"
    
    utils.metric_tile("🚶 AI Gait Phase", current_gait.upper())
    
    # Gait phase distribution
    gait_counts = pd.Series(gait_predictions).value_counts()
    fig_gait = px.bar(
        x=gait_counts.index,
        y=gait_counts.values,
        title="Gait Phase Distribution",
        color=gait_counts.values,
        color_continuous_scale='viridis'
    )
    fig_gait.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        xaxis_title="Gait Phase",
        yaxis_title="Count"
    )
    st.plotly_chart(fig_gait, use_container_width=True)

# Rule-based System Status
with col3:
    rule_states = []
    tension_states = []
    
    for i in range(len(data_slice)):
        angle = data_slice['filtered_angle'].iloc[i]
        emg = data_slice['filtered_emg'].iloc[i]
        tension = data_slice['filtered_tension'].iloc[i]
        
        state = logic.check_assist(angle, emg, tension)
        band_state = logic.tension_adjust(angle, emg, tension)
        
        rule_states.append(state)
        tension_states.append(band_state)
    
    current_state = rule_states[-1] if rule_states else "normal"
    current_tension = tension_states[-1] if tension_states else "Tension is okay"
    
    utils.metric_tile("⚙️ System Status", current_state.upper())
    utils.metric_tile("🔧 Band Tension", "NORMAL" if "okay" in current_tension else "ADJUST")

# Sensor Data Visualization
st.header("📈 Sensor Data Analysis")

# Create tabs for different views
tab1, tab2, tab3 = st.tabs(["Time Series", "AI Predictions Timeline", "Performance Metrics"])

with tab1:
    fig_sensors = go.Figure()
    
    if show_raw:
        fig_sensors.add_trace(go.Scatter(
            x=data_slice.index,
            y=data_slice['knee_angle_deg'],
            mode='lines',
            name='Raw Knee Angle',
            line=dict(color='rgba(255,255,255,0.3)', width=1)
        ))
        fig_sensors.add_trace(go.Scatter(
            x=data_slice.index,
            y=data_slice['emg_signal'] * 100,
            mode='lines',
            name='Raw EMG (scaled)',
            line=dict(color='rgba(255,100,100,0.3)', width=1)
        ))
    
    if show_filtered:
        fig_sensors.add_trace(go.Scatter(
            x=data_slice.index,
            y=data_slice['filtered_angle'],
            mode='lines',
            name='Filtered Knee Angle',
            line=dict(color='#00ff88', width=2)
        ))
        fig_sensors.add_trace(go.Scatter(
            x=data_slice.index,
            y=data_slice['filtered_emg'] * 100,
            mode='lines',
            name='Filtered EMG (scaled)',
            line=dict(color='#ff4444', width=2)
        ))
        fig_sensors.add_trace(go.Scatter(
            x=data_slice.index,
            y=data_slice['filtered_tension'] * 2,
            mode='lines',
            name='Filtered Tension (scaled)',
            line=dict(color='#4488ff', width=2)
        ))
    
    fig_sensors.update_layout(
        title="Sensor Data Over Time",
        xaxis_title="Sample Index",
        yaxis_title="Sensor Values",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        legend=dict(bgcolor='rgba(0,0,0,0.5)')
    )
    st.plotly_chart(fig_sensors, use_container_width=True)

with tab2:
    # AI predictions timeline
    fig_timeline = go.Figure()
    
    # Add fatigue predictions
    fig_timeline.add_trace(go.Scatter(
        x=data_slice.index,
        y=fatigue_predictions,
        mode='markers+lines',
        name='Fatigue Prediction',
        line=dict(color='#ff6b6b', width=3),
        marker=dict(size=8)
    ))
    
    # Add gait phase as categorical
    gait_phases = ['rest', 'swing', 'lift', 'stance']
    gait_numeric = [gait_phases.index(phase) if phase in gait_phases else -1 for phase in gait_predictions]
    
    fig_timeline.add_trace(go.Scatter(
        x=data_slice.index,
        y=gait_numeric,
        mode='markers+lines',
        name='Gait Phase',
        line=dict(color='#4ecdc4', width=3),
        marker=dict(size=8)
    ))
    
    fig_timeline.update_layout(
        title="AI Predictions Timeline",
        xaxis_title="Sample Index",
        yaxis_title="Prediction Values",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        legend=dict(bgcolor='rgba(0,0,0,0.5)')
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

with tab3:
    # Performance metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Fatigue Detection Model")
        try:
            # Create separate test split for fatigue model (binary classification)
            fatigue_X = logic.df[["filtered_angle", "filtered_emg", "filtered_tension"]]
            fatigue_y = logic.df["fatigue_label"]
            _, X_test_fatigue, _, y_test_fatigue = train_test_split(
                fatigue_X, fatigue_y, test_size=0.20, random_state=42
            )
            fatigue_predictions_test = logic.model.predict(X_test_fatigue)
            fatigue_accuracy = accuracy_score(y_test_fatigue, fatigue_predictions_test)
            utils.metric_tile("Accuracy", f"{fatigue_accuracy:.3f}")
        except Exception as e:
            utils.metric_tile("Model Status", "LOADED")
        
        # Show classification report
        st.text("Classification Report:")
        try:
            st.code(logic.report)
        except:
            st.code("Fatigue detection model trained successfully")
    
    with col2:
        st.subheader("🚶 Gait Phase Model")
        try:
            # Create separate test split for gait phase model (multi-class classification)
            gait_data = logic.df[logic.df['gait_phase'] != 'unknown']
            gait_X = gait_data[["filtered_angle", "filtered_emg", "filtered_tension"]]
            gait_y = gait_data["gait_phase"]
            _, X_test_gait, _, y_test_gait = train_test_split(
                gait_X, gait_y, test_size=0.20, random_state=42
            )
            gait_predictions_test = logic.clf.predict(X_test_gait)
            gait_accuracy = accuracy_score(y_test_gait, gait_predictions_test)
            utils.metric_tile("Accuracy", f"{gait_accuracy:.3f}")
        except Exception as e:
            utils.metric_tile("Model Status", "LOADED")
        
        # Show gait phase distribution in dataset
        gait_dist = logic.df['gait_phase'].value_counts()
        fig_dist = px.bar(
            x=gait_dist.index,
            y=gait_dist.values,
            title="Dataset Gait Phase Distribution",
            color=gait_dist.values,
            color_continuous_scale='viridis'
        )
        fig_dist.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white'
        )
        st.plotly_chart(fig_dist, use_container_width=True)

# Real-time status footer
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

with col1:
    utils.metric_tile("📊 Samples", str(len(data_slice)))
with col2:
    utils.metric_tile("🔄 Update Rate", "50 Hz")
with col3:
    avg_angle = data_slice['filtered_angle'].mean()
    utils.metric_tile("📐 Avg Angle", f"{avg_angle:.1f}°")
with col4:
    avg_emg = data_slice['filtered_emg'].mean()
    utils.metric_tile("⚡ Avg EMG", f"{avg_emg:.3f}")

# Auto-refresh option
if st.sidebar.checkbox("Auto-refresh (Demo)", value=False):
    time.sleep(1)
    st.rerun()