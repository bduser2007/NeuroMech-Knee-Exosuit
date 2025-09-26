import pandas as pd
from scipy.signal import butter, filtfilt
import streamlit as st 

mock = pd.read_csv("/Users/sourodipbiswas/Desktop/Neuromech_Knee_Exosuit_/mock_sensor_data.csv")

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs  # Nyquist frequency (half sampling rate)
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y

filtered_angle = butter_lowpass_filter(mock['knee_angle_deg'], cutoff=5, fs=50)
filtered_emg = butter_lowpass_filter(mock["emg_signal"], cutoff=20, fs=50)
filtered_tension = butter_lowpass_filter(mock["band_tension_N"], cutoff=5, fs=50)


def metric_tile(title, value, blur=10, opacity=0.15):
    st.markdown(f"""
        <div style="
            background: rgba(255, 255, 255, {opacity});
            backdrop-filter: blur({blur}px);
            -webkit-backdrop-filter: blur({blur}px);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            padding: 20px 30px;
            margin-bottom: 16px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.25);
            text-align: center;
        ">
            <h5 style="color: #ffffff; margin-bottom: 8px; font-size: 18px; font-weight: 600;">
                {title}
            </h5>
            <h2 style="color: #ffffff; margin-top: 0px; font-size: 32px; font-weight: bold;">
                {value}
            </h2>
        </div>
    """, unsafe_allow_html=True)


