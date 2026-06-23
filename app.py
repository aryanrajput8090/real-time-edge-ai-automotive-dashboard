import streamlit as st
import pandas as pd
import numpy as np
import time
from sklearn.ensemble import IsolationForest

# Page configuration for Automotive UI Look
st.set_page_config(page_title="AegisDrive - Edge Dashboard", layout="wide")

st.title("🚗 AegisDrive: Edge-Optimized Automotive Diagnostics")
st.subheader("Track 3.2.1.3: Vehicle Health & Predictive Maintenance (Local Edge AI)")

# Sidebar for controls
st.sidebar.header("🔧 Edge Simulation Controls")
start_stream = st.sidebar.button("▶️ Start Telematics Stream")
inject_fault = st.sidebar.checkbox("🚨 Inject Engine Alternator Fault")

# Train a quick baseline Anomaly Detection Model (Isolation Forest)
@st.cache_resource
def train_edge_model():
    normal_temp = np.random.uniform(80, 95, 200)
    normal_vib = np.random.uniform(2, 5, 200)
    X_train = np.column_stack((normal_temp, normal_vib))
    
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X_train)
    return model

clf = train_edge_model()

# Placeholder for real-time dashboard layout
col1, col2 = st.columns(2)
with col1:
    st.markdown("### 📊 Real-Time CAN-Bus Sensor Stream")
    chart_placeholder = st.empty()
with col2:
    st.markdown("### ⚡ Edge AI Critical Alert Logs")
    alert_placeholder = st.empty()

# Safe Ingestion Execution
if not start_stream:
    chart_placeholder.info("💡 Safe Initialization Complete. Click 'Start Telematics Stream' in the sidebar to begin local data injection.")
    alert_placeholder.success("🟢 Edge Node Standby. Microcontroller ready, lag: 0.0ms")
else:
    data_history = []
    alert_logs = []

    # Simulation Loop executes ONLY after UI handshake is successful
    for i in range(1, 61): 
        current_temp = np.random.uniform(85, 93)
        current_vib = np.random.uniform(2.5, 4.5)
        
        # Trigger Anomaly if user checks the box
        if inject_fault:
            current_temp = np.random.uniform(112, 118) # Severe Overheating
            current_vib = np.random.uniform(11, 14)    # Severe Structural Vibration
            
        current_reading = np.array([[current_temp, current_vib]])
        prediction = clf.predict(current_reading)[0]
        
        data_history.append({"Timestamp": i, "Engine Temp (°C)": current_temp, "Vibration (Hz)": current_vib})
        df_chart = pd.DataFrame(data_history).set_index("Timestamp")
        chart_placeholder.line_chart(df_chart)
        
        if prediction == -1:
            alert_msg = f"⚠️ [CRITICAL] Anomaly on ECU Node 1: Unstable Vibrations ({current_vib:.2f}Hz) & Temp ({current_temp:.2f}°C). Alternator Failure Predicted in 48 Hours!"
            if alert_msg not in alert_logs:
                alert_logs.insert(0, alert_msg)
                
        with alert_placeholder.container():
            if len(alert_logs) == 0:
                st.success("🟢 All Subsystems Nominal. Local Inference Lag: <0.42ms")
            else:
                for log in alert_logs[:5]: 
                    st.error(log)
                    
        time.sleep(0.3) # Fast feedback loop