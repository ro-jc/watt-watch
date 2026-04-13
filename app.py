import streamlit as st
import sqlite3
import pandas as pd

# Page config
st.set_page_config(page_title="Meter Dashboard", layout="wide")
st.title("⚡ Electricity Consumption Patterns")

@st.cache_data
def load_data():
    conn = sqlite3.connect("meter_data.db")
    df = pd.read_sql_query("SELECT * FROM readings ORDER BY timestamp ASC", conn)
    conn.close()
    
    if df.empty:
        return df

    # Convert timestamp string to datetime objects
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Calculate energy consumed since the LAST reading
    df['units_consumed'] = df['reading'].diff()
    
    # Calculate time elapsed since LAST reading (in hours)
    df['hours_elapsed'] = df['timestamp'].diff().dt.total_seconds() / 3600
    
    # Calculate consumption rate (kWh per hour)
    df['kwh_per_hour'] = df['units_consumed'] / df['hours_elapsed']
    
    # The consumption logged on an "Enter" row represents the "Away/Phantom" load 
    # (because it tracked the time between Leave and Enter).
    # The consumption logged on a "Leave" row represents the "Home/Active" load.
    df['load_type'] = df['state'].apply(lambda x: "Phantom (Away)" if x == "Enter" else "Active (Home)")
    
    return df.dropna()

df = load_data()

if df.empty:
    st.warning("No data found. Run process_meters.py first!")
else:
    # Top level metrics
    col1, col2 = st.columns(2)
    with col1:
        avg_active = df[df['load_type'] == 'Active (Home)']['kwh_per_hour'].mean()
        st.metric("Avg Active Burn Rate", f"{avg_active:.3f} kWh/h")
    with col2:
        avg_phantom = df[df['load_type'] == 'Phantom (Away)']['kwh_per_hour'].mean()
        st.metric("Avg Phantom Burn Rate", f"{avg_phantom:.3f} kWh/h")

    st.divider()

    # Visualizations
    st.subheader("Burn Rate Over Time")
    # Streamlit scatter chart to visualize the clusters of active vs phantom usage
    st.scatter_chart(
        df,
        x='timestamp',
        y='kwh_per_hour',
        color='load_type'
    )

    st.subheader("Raw Data Feed")
    st.dataframe(df[['timestamp', 'state', 'reading', 'units_consumed', 'kwh_per_hour', 'load_type']])
