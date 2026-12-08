import streamlit as st
import pandas as pd
import sqlite3
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

import os
from pathlib import Path

DB_PATH = os.getenv("DB_PATH", "meter_data.db")
CROPS_DIR = Path(os.getenv("CROPS_DIR", "./meter_crops"))

st.set_page_config(page_title="Meter AI", layout="wide", initial_sidebar_state="expanded")

# --- Custom CSS (Cleaned up for Dark Mode compatibility) ---
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    h1 { font-weight: 300; margin-bottom: 2rem; }
    </style>
""", unsafe_allow_html=True)

st.title("⚡ Electricity Consumption Analytics")

# --- Load and Clean Data ---
@st.cache_data(ttl=15)
def load_data():
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    try:
        df = pd.read_sql_query("SELECT * FROM readings ORDER BY timestamp ASC", conn)
    except sqlite3.OperationalError:
        df = pd.DataFrame()

    conn.close()
    
    if df.empty:
        return df

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Calculate intervals and consumption
    df['kwh_diff'] = df['reading'].diff()
    df['hours_diff'] = df['timestamp'].diff().dt.total_seconds() / 3600

    # Shift the state down by 1 so the interval matches the preceding timeframe
    df['interval_state'] = df['state'].shift(1)
    
    # KEEP all data (including negative AI hallucinations) to expose them for auditing.
    # We only filter out 0-hour diffs to prevent divide-by-zero math errors.
    df = df[df['hours_diff'] > 0].copy()
    
    df['burn_rate'] = df['kwh_diff'] / df['hours_diff'] 
    
    return df

def update_reading_in_db(row_id, new_value):
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    cursor = conn.cursor()
    
    # Explicitly cast to Python float and int so SQLite matches the row correctly
    cursor.execute("UPDATE readings SET reading = ? WHERE id = ?", (float(new_value), int(row_id)))
    
    conn.commit()
    conn.close()

    st.cache_data.clear()

df = load_data()

if df.empty or len(df) < 2:
    st.warning("Not enough clean data found in the database. Run the AI pipeline on more photos!")
    st.stop()

# --- TOP ROW: Key Metrics ---
col1, col2, col3, col4 = st.columns(4)

total_consumed = df['reading'].iloc[-1] - df['reading'].iloc[0]
days_tracked = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 86400
days_tracked = max(days_tracked, 1) # Prevent divide by zero

# Calculate active vs passive burn rates using Weighted Averages (Total kWh / Total Hours)
phantom_df = df[df['interval_state'] == 'Leave']
active_df = df[df['interval_state'] == 'Enter']

if not phantom_df.empty and phantom_df['hours_diff'].sum() > 0:
    avg_phantom_rate = phantom_df['kwh_diff'].sum() / phantom_df['hours_diff'].sum()
else:
    avg_phantom_rate = 0

if not active_df.empty and active_df['hours_diff'].sum() > 0:
    avg_active_rate = active_df['kwh_diff'].sum() / active_df['hours_diff'].sum()
else:
    avg_active_rate = 0

col1.metric("Total Tracked", f"{total_consumed:.1f} kWh")
col2.metric("Daily Average", f"{(total_consumed / days_tracked):.1f} kWh/day")
col3.metric("Phantom Rate (Away)", f"{avg_phantom_rate:.3f} kW/h", delta="Idle", delta_color="off")
col4.metric("Active Rate (Home)", f"{avg_active_rate:.3f} kW/h", delta="Spike", delta_color="inverse")

st.markdown("---")

# --- MIDDLE ROW: Interactive Cumulative Area Chart ---
st.subheader("📈 Cumulative Consumption Curve")
st.markdown("Isolate a timeframe to see how your consumption accelerates.")

min_date = df['timestamp'].min().to_pydatetime()
max_date = df['timestamp'].max().to_pydatetime()

col_slider, col_stats = st.columns([3, 1])

with col_slider:
    selected_range = st.slider(
        "Select Timeframe",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        format="MMM DD, h:mm a",
        label_visibility="collapsed"
    )

# --- BOUNDARY INTERPOLATION LOGIC ---
# 1. Strip timezones from the Streamlit slider to ensure it matches the database
start_dt = pd.to_datetime(selected_range[0]).tz_localize(None)
end_dt = pd.to_datetime(selected_range[1]).tz_localize(None)

# 2. Create blank rows for the exact slider boundaries
boundaries = pd.DataFrame({
    'timestamp': [start_dt, end_dt],
    'reading': [np.nan, np.nan],
    'state': ['Boundary', 'Boundary'],
    'interval_state': ['Boundary', 'Boundary']
})

# 3. Combine with the FULL database so Pandas has the outer anchor points
math_df = pd.concat([df, boundaries]).sort_values('timestamp').drop_duplicates(subset=['timestamp'], keep='first')

# THE FIX: Temporarily set the timestamp as the true index so Pandas can do the time-math
math_df = math_df.set_index('timestamp')

# 4. Let Pandas natively interpolate the missing boundary readings 
math_df['reading'] = math_df['reading'].interpolate(method='time')

# Demote the index back to a standard column for the rest of our filters
math_df = math_df.reset_index()

# 5. Now chop off everything outside the slider
mask = (math_df['timestamp'] >= start_dt) & (math_df['timestamp'] <= end_dt)
filtered_df = math_df.loc[mask].copy().reset_index(drop=True)

# 6. Safely calculate the localized differences
filtered_df['kwh_diff'] = filtered_df['reading'].diff().fillna(0)
filtered_df['hours_diff'] = filtered_df['timestamp'].diff().dt.total_seconds() / 3600
filtered_df['burn_rate'] = filtered_df['kwh_diff'] / filtered_df['hours_diff']

with col_stats:
    if len(filtered_df) > 1:
        diff = filtered_df['kwh_diff'].sum()
        time_elapsed = filtered_df['hours_diff'].sum()

        filt_phantom = filtered_df[filtered_df['interval_state'] == 'Leave']
        filt_active = filtered_df[filtered_df['interval_state'] == 'Enter']

        dyn_phantom_rate = (filt_phantom['kwh_diff'].sum() / filt_phantom['hours_diff'].sum()) if filt_phantom['hours_diff'].sum() > 0 else 0
        dyn_active_rate = (filt_active['kwh_diff'].sum() / filt_active['hours_diff'].sum()) if filt_active['hours_diff'].sum() > 0 else 0

        st.info("**Range Analytics**")
        st.markdown(f"<h2 style='color:#1f77b4; margin-top:0;'>+ {diff:.1f} kWh</h2>", unsafe_allow_html=True)
        
        if time_elapsed > 0:
            st.write(f"**Duration:** {time_elapsed:.1f} hours")
            st.write(f"**Overall Rate:** {(diff/time_elapsed):.3f} kW/h")
            
            st.divider()
            
            st.write(f"**Active (Home):** {dyn_active_rate:.3f} kW/h")
            st.write(f"**Phantom (Away):** {dyn_phantom_rate:.3f} kW/h")
    else:
        st.write("Select a wider range.")

if len(filtered_df) > 1:
    # Calculate cumulative sum starting from 0 for the selected timeframe
    filtered_df['session_cumsum'] = filtered_df['kwh_diff'].cumsum()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=filtered_df['timestamp'], y=filtered_df['session_cumsum'],
        mode='lines+markers', fill='tozeroy',
        line=dict(color='#1f77b4', width=3, shape='linear'), # Forces straight lines, fixing the false dips
        marker=dict(size=6, color='#1f77b4'),
        fillcolor='rgba(31, 119, 180, 0.1)',
        name='Cumulative Burn',
        hovertemplate='<b>%{x|%b %d, %I:%M %p}</b><br>Total Burned: %{y:.1f} kWh<br>State: %{customdata}<extra></extra>',
        customdata=filtered_df['interval_state']
    ))

    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="", yaxis_title="Accumulated kWh",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified"
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128, 128, 128, 0.2)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128, 128, 128, 0.2)')

    col_slider.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# --- BOTTOM ROW: Daily Breakdown with Interpolation ---
st.subheader("📊 True Daily Burn")
st.markdown("Missing days are mathematically interpolated to prevent artificial spikes.")

# 1. Set timestamp as index and resample to daily frequency
temp_df = df.drop_duplicates(subset=['timestamp']).set_index('timestamp')

# 2. Take the mean reading of each day, then interpolate the empty days
daily_readings = temp_df['reading'].resample('D').mean().interpolate(method='time')

# 3. Calculate the difference between consecutive days
daily_consumption = daily_readings.diff().fillna(0).reset_index()
daily_consumption.columns = ['date', 'kwh_consumed']

# Remove the first row if it's 0.0 (due to diffing the first value)
if daily_consumption['kwh_consumed'].iloc[0] == 0:
    daily_consumption = daily_consumption.iloc[1:]

fig_bar = px.bar(
    daily_consumption, x='date', y='kwh_consumed',
    labels={'date': '', 'kwh_consumed': 'kWh Consumed'},
    text_auto='.1f',
    color_discrete_sequence=['#ff7f0e']
)
fig_bar.update_layout(
    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=0, r=0, t=10, b=0)
)
fig_bar.update_xaxes(showgrid=False)
fig_bar.update_yaxes(showgrid=True, gridcolor='rgba(128, 128, 128, 0.2)')

st.plotly_chart(fig_bar, use_container_width=True)

# --- BOTTOM ROW: The Investigator (Audit Trail) ---
st.markdown("---")
st.subheader("🕵️ Data Audit & Verification")
st.markdown("Did the AI hallucinate a massive spike? Check the raw YOLO crops to verify the actual meter.")

# Create an expander so it doesn't clutter the main dashboard unless you need it
with st.expander("Open Data Investigator"):

    # 1. Grab all impossible negative readings 
    negative_anomalies = df[df['kwh_diff'] < 0].sort_values(by='kwh_diff', ascending=True)

    # 2. Grab the highest positive spikes
    positive_spikes = df[df['kwh_diff'] >= 0].sort_values(by='burn_rate', ascending=False)

    # 3. Stack them together
    audit_df = pd.concat([negative_anomalies, positive_spikes])
    top_anomalies = audit_df.head(10)

    if 'image_file' not in top_anomalies.columns:
        st.warning("Image auditing requires the updated database schema. Please re-run process_meters.py.")
    else:
        for index, row in top_anomalies.iterrows():
            pos_idx = np.where(df['id'] == row['id'])[0][0]
            has_prev = pos_idx > 0
            prev_row = df.iloc[pos_idx - 1] if has_prev else None

            st.markdown(f"#### Incident Date: {row['timestamp'].strftime('%b %d, %Y - %I:%M %p')}")

            if row['kwh_diff'] < 0:
                st.error(f"🚨 **IMPOSSIBLE DROP:** {row['kwh_diff']:.1f} kWh")
            elif row['burn_rate'] > 0:
                st.warning(f"**High Burn Rate:** {row['burn_rate']:.2f} kW/h")
            else:
                st.success(f"**Normal Burn Rate:** {row['burn_rate']:.2f} kW/h")

            # True side-by-side layout
            col_prev, col_curr = st.columns(2)

            with col_prev:
                if has_prev:
                    st.markdown(f"**Suspect #1: The Reading Before** ({prev_row['timestamp'].strftime('%I:%M %p')})")
                    img_name = prev_row.get("image_file")
                    if pd.notna(img_name) and str(img_name).strip():
                        crop_path = CROPS_DIR / str(img_name)
                        if crop_path.exists():
                            st.image(str(crop_path), use_container_width=True)
                        else:
                            st.caption("Crop not found.")
                    else:
                        st.caption("Logged via API (no image crop).")

                    new_prev = st.number_input(
                        "Correct Suspect #1:", 
                        value=float(prev_row['reading']), 
                        format="%.1f", 
                        key=f"fix_prev_{int(prev_row['id'])}"
                    )
                    if st.button("💾 Save Suspect #1", key=f"btn_prev_{int(prev_row['id'])}"):
                        update_reading_in_db(prev_row['id'], new_prev)
                        st.rerun()
                else:
                    st.markdown("**Suspect #1:** No previous reading available.")

            with col_curr:
                st.markdown(f"**Suspect #2: The Drop** ({row['timestamp'].strftime('%I:%M %p')})")
                img_name = row.get("image_file")
                if pd.notna(img_name) and str(img_name).strip():
                    crop_path = CROPS_DIR / str(img_name)
                    if crop_path.exists():
                        st.image(str(crop_path), use_container_width=True)
                    else:
                        st.caption("Crop not found.")
                else:
                    st.caption("Logged via API (no image crop).")

                new_curr = st.number_input(
                    "Correct Suspect #2:", 
                    value=float(row['reading']), 
                    format="%.1f", 
                    key=f"input_{int(row['id'])}"
                )
                if st.button("💾 Save Suspect #2", key=f"btn_{int(row['id'])}"):
                    update_reading_in_db(row['id'], new_curr)
                    st.rerun()

            st.divider()
