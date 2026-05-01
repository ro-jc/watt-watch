import streamlit as st
import pandas as pd
import sqlite3
import plotly.graph_objects as go
import plotly.express as px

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
@st.cache_data
def load_data():
    conn = sqlite3.connect("meter_data.db")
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
    
    # Filter out any impossible negative jumps (CNN hallucinations) or 0-hour diffs
    df = df[(df['kwh_diff'] >= 0) & (df['hours_diff'] > 0)].copy()
    
    df['burn_rate'] = df['kwh_diff'] / df['hours_diff'] 
    
    return df

def update_reading_in_db(row_id, new_value):
    conn = sqlite3.connect("meter_data.db")
    cursor = conn.cursor()
    cursor.execute("UPDATE readings SET reading = ? WHERE id = ?", (new_value, row_id))
    conn.commit()
    conn.close()
    
    # This forces Streamlit to forget the old data and pull the fresh database
    st.cache_data.clear()

df = load_data()

if df.empty or len(df) < 2:
    st.warning("Not enough clean data found in the database. Run the AI pipeline on more photos!")
    st.stop()

# --- TOP ROW: Key Metrics ---
col1, col2, col3, col4 = st.columns(4)

total_consumed = df['kwh_diff'].sum()
days_tracked = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 86400
days_tracked = max(days_tracked, 1) # Prevent divide by zero

# Calculate active vs passive burn rates
phantom_df = df[df['state'] == 'Leave'] 
active_df = df[df['state'] == 'Enter']  

avg_phantom_rate = phantom_df['burn_rate'].mean() if not phantom_df.empty else 0
avg_active_rate = active_df['burn_rate'].mean() if not active_df.empty else 0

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

# Filter data based on slider
mask = (df['timestamp'] >= selected_range[0]) & (df['timestamp'] <= selected_range[1])
filtered_df = df.loc[mask].copy()

with col_stats:
    if len(filtered_df) > 1:
        start_val = filtered_df['reading'].iloc[0]
        end_val = filtered_df['reading'].iloc[-1]
        diff = end_val - start_val
        time_elapsed = (filtered_df['timestamp'].iloc[-1] - filtered_df['timestamp'].iloc[0]).total_seconds() / 3600
        
        st.info("**Range Analytics**")
        st.markdown(f"<h2 style='color:#1f77b4; margin-top:0;'>+ {diff:.1f} kWh</h2>", unsafe_allow_html=True)
        if time_elapsed > 0:
            st.write(f"**Duration:** {time_elapsed:.1f} hours")
            st.write(f"**Avg Rate:** {(diff/time_elapsed):.3f} kW/h")
    else:
        st.write("Select a wider range.")

if len(filtered_df) > 1:
    # Calculate cumulative sum starting from 0 for the selected timeframe
    filtered_df['session_cumsum'] = filtered_df['kwh_diff'].cumsum()
    # Force the first point to be 0 for a clean chart origin
    filtered_df.iloc[0, filtered_df.columns.get_loc('session_cumsum')] = 0

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=filtered_df['timestamp'], y=filtered_df['session_cumsum'],
        mode='lines+markers', fill='tozeroy', 
        line=dict(color='#1f77b4', width=3, shape='spline'), # Spline makes it smooth
        marker=dict(size=6, color='#1f77b4'),
        fillcolor='rgba(31, 119, 180, 0.1)',
        name='Cumulative Burn',
        hovertemplate='<b>%{x|%b %d, %I:%M %p}</b><br>Total Burned: %{y:.1f} kWh<br>State: %{customdata}<extra></extra>',
        customdata=filtered_df['state']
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
    
    # Sort by highest burn rate to float the most suspicious anomalies to the top
    audit_df = df.sort_values(by='burn_rate', ascending=False).copy()
    
    # We don't want to load thousands of images at once, so we paginate or limit
    top_anomalies = audit_df.head(10)
    
    if 'image_file' not in top_anomalies.columns:
        st.warning("Image auditing requires the updated database schema. Please re-run process_meters.py.")
    else:
        for index, row in top_anomalies.iterrows():
            col_data, col_img = st.columns([1, 2])

            with col_data:
                st.markdown(f"**Date:** {row['timestamp'].strftime('%b %d, %Y - %I:%M %p')}")
                st.markdown(f"**State:** {row['state']}")
                
                if row['burn_rate'] > 0:
                    st.error(f"**Burn Rate:** {row['burn_rate']:.2f} kW/h")
                else:
                    st.success(f"**Burn Rate:** {row['burn_rate']:.2f} kW/h")

                st.markdown("---")
                # The Manual Override Form
                new_reading = st.number_input(
                    "Correct this reading:", 
                    value=float(row['reading']), 
                    format="%.1f",
                    key=f"input_{row['id']}" # Unique key required for Streamlit loops
                )
                
                if st.button("💾 Save Correction", key=f"btn_{row['id']}"):
                    update_reading_in_db(row['id'], new_reading)
                    st.rerun() # Instantly refreshes the whole page to redraw the charts
            
            with col_img:
                try:
                    # Construct the path to the crop folder
                    img_path = f"./meter_crops/{row['image_file']}"
                    st.image(img_path, width=400)
                except Exception as e:
                    st.caption("Crop image not found on disk.")
            
            st.divider()
