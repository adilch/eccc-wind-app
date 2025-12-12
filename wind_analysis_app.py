import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import gumbel_r, genextreme, weibull_min, norm
import plotly.graph_objects as go
import plotly.express as px

# --- Helper Functions ---

def classify_direction(tens_deg):
    """Classifies 10s of degrees into 8 cardinal directions."""
    if pd.isna(tens_deg):
        return None
    deg = tens_deg * 10
    deg = deg % 360
    if (deg >= 337.5) or (deg < 22.5):
        return 'N'
    elif 22.5 <= deg < 67.5:
        return 'NE'
    elif 67.5 <= deg < 112.5:
        return 'E'
    elif 112.5 <= deg < 157.5:
        return 'SE'
    elif 157.5 <= deg < 202.5:
        return 'S'
    elif 202.5 <= deg < 247.5:
        return 'SW'
    elif 247.5 <= deg < 292.5:
        return 'W'
    elif 292.5 <= deg < 337.5:
        return 'NW'
    return None

def get_distribution_func(dist_name):
    """Maps name to scipy.stats function."""
    if dist_name == "Gumbel": return gumbel_r
    elif dist_name == "GEV": return genextreme
    elif dist_name == "Weibull": return weibull_min
    elif dist_name == "Normal": return norm
    return gumbel_r

@st.cache_data
def load_data_raw(file):
    """Loads the raw CSV data without dropping rows, for quality analysis."""
    try:
        df = pd.read_csv(file)
        
        # Standardize Date Column
        if 'Date/Time (LST)' not in df.columns:
             cols = [c for c in df.columns if 'Date' in c]
             if cols:
                 df.rename(columns={cols[0]: 'Date/Time (LST)'}, inplace=True)
        
        # Parse Dates
        if 'Date/Time (LST)' in df.columns:
            df['Date/Time (LST)'] = pd.to_datetime(df['Date/Time (LST)'], errors='coerce')

        # Classify Directions (keep NaNs as None)
        if 'Wind Dir (10s deg)' in df.columns:
            df['Direction'] = df['Wind Dir (10s deg)'].apply(classify_direction)
            
        return df
    except Exception as e:
        return None

def calculate_return_levels(data, periods, dist_name="Gumbel"):
    """
    Fits a SINGLE distribution and returns calculated levels, max values, and params.
    """
    # Group by year and find max
    annual_max = data.groupby('Year')['Wind Spd (km/h)'].max()
    
    if len(annual_max) < 2:
        return None, None, None
    
    dist_func = get_distribution_func(dist_name)
    try:
        # Fit the distribution
        params = dist_func.fit(annual_max)
    except:
        return None, annual_max, None
    
    results = {}
    for T in periods:
        p = 1 - (1.0 / T)
        ws = dist_func.ppf(p, *params)
        results[T] = ws
        
    return results, annual_max, params

# --- Main App ---

st.set_page_config(page_title="Wind Data Analyzer", layout="wide")

st.title("🌬️ Wind Data Analysis App")

# --- FORMAT GUIDE BANNER ---
st.info("ℹ️ **Input File Requirement:** Please upload the **Raw CSV** file directly downloaded from the Environment and Climate Change Canada (ECCC) website.")

with st.expander("👀 View Expected Data Format (Sample Header)"):
    st.write("Your CSV file must contain at least the following columns:")
    
    # Create sample dataframe for display
    sample_df = pd.DataFrame({
        'Date/Time (LST)': ['2023-01-01 00:00', '2023-01-01 01:00'],
        'Year': [2023, 2023],
        'Month': [1, 1],
        'Day': [1, 1],
        'Time (LST)': ['00:00', '01:00'],
        'Wind Dir (10s deg)': [27.0, 29.0],
        'Wind Spd (km/h)': [15.0, 20.0]
    })
    
    st.dataframe(sample_df, hide_index=True)
    st.caption("Critical Columns: **'Wind Dir (10s deg)'**, **'Wind Spd (km/h)'**, **'Year'**")


# --- Sidebar Controls ---
st.sidebar.title("Settings")
uploaded_file = st.sidebar.file_uploader("Upload ECCC CSV", type=["csv"])

# Global Settings
st.sidebar.subheader("Analysis Parameters")
selected_dists = st.sidebar.multiselect(
    "Select Distributions", 
    ["Gumbel", "GEV", "Weibull", "Normal"], 
    default=["Gumbel"]
)

return_periods = [2, 10, 25, 50, 100, 200, 500, 1000]


if uploaded_file is not None:
    # 1. Load Raw Data
    df_raw = load_data_raw(uploaded_file)
    
    if df_raw is None:
        st.error("Invalid CSV format. Please ensure your file matches the ECCC format shown above.")
    else:
        # 2. Create Clean Data for Analysis (Drop missing speeds)
        df_clean = df_raw.dropna(subset=['Wind Spd (km/h)']).copy()

        # --- Tabs ---
        tab1, tab2, tab3 = st.tabs(["1. Data Overview & Quality", "2. Frequency Analysis (Compare)", "3. Directional Analysis"])
        
        # --- TAB 1: OVERVIEW & QUALITY ---
        with tab1:
            st.subheader("Dataset Statistics")
            
            # --- Top Metrics ---
            if 'Date/Time (LST)' in df_clean.columns:
                start_str = df_clean['Date/Time (LST)'].min().strftime('%Y-%m-%d')
                end_str = df_clean['Date/Time (LST)'].max().strftime('%Y-%m-%d')
            else:
                start_str, end_str = "N/A", "N/A"
            
            # Calculate duration in years
            num_years = df_clean['Year'].nunique()

            col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
            col_m1.metric("Start Date", start_str)
            col_m2.metric("End Date", end_str)
            col_m3.metric("Data Duration", f"{num_years} Years")
            col_m4.metric("Avg Wind Speed", f"{df_clean['Wind Spd (km/h)'].mean():.1f} km/h")
            col_m5.metric("Total Valid Hours", f"{len(df_clean):,}")

            st.divider()

            # --- Charts Section ---
            col1, col2 = st.columns(2)
            
            # 1. Direction Frequency
            dir_counts = df_clean['Direction'].value_counts()
            all_dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
            dir_counts = dir_counts.reindex(all_dirs, fill_value=0)
            
            with col1:
                st.subheader("Direction Frequency")
                fig_bar = px.bar(dir_counts, x=dir_counts.index, y=dir_counts.values, 
                                 labels={'x': 'Direction', 'y': 'Count'},
                                 color=dir_counts.values, color_continuous_scale="Viridis")
                st.plotly_chart(fig_bar, use_container_width=True)
                
                # --- DOMINANT DIRECTION BANNER ---
                dominant_dir = dir_counts.idxmax()
                dominant_count = dir_counts.max()
                st.info(f"🚩 **Dominant Wind Direction:** {dominant_dir} (Occurred {dominant_count:,} times)")
                
            with col2:
                st.subheader("Wind Speed Histogram")
                fig_hist = px.histogram(df_clean, x="Wind Spd (km/h)", nbins=30, title="Wind Speed Distribution")
                st.plotly_chart(fig_hist, use_container_width=True)

            # --- Data Quality Section ---
            st.divider()
            st.subheader("Data Quality & Reliability Check")
            
            col_q1, col_q2 = st.columns([1, 2])
            
            with col_q1:
                # 1. Duration Check
                st.markdown("#### 1. Duration Analysis")
                if num_years < 10:
                    st.error(f"❌ **Duration: {num_years} Years (Too Short)**")
                    st.caption("Standard practice recommends at least 10-20 years of data for frequency analysis. Extrapolating to 50 or 100-year return periods from this dataset will have very high uncertainty.")
                elif num_years < 20:
                    st.warning(f"⚠️ **Duration: {num_years} Years (Marginal)**")
                    st.caption("Data length is between 10-20 years. While acceptable for rough estimates, extreme return periods (50yr, 100yr) may be less reliable due to decadal climate variability.")
                else:
                    st.success(f"✅ **Duration: {num_years} Years (Good)**")
                    st.caption("Dataset length is sufficient for reliable frequency analysis.")

                st.markdown("---")

                # 2. Completeness Check
                st.markdown("#### 2. Completeness Analysis")
                total_rows = len(df_raw)
                missing_speed = df_raw['Wind Spd (km/h)'].isna().sum()
                completeness = ((total_rows - missing_speed) / total_rows) * 100
                
                st.write(f"**Missing Speed Data:** {missing_speed:,} rows")
                
                if completeness >= 90:
                    st.success(f"✅ **Completeness: {completeness:.1f}%**")
                elif completeness >= 75:
                    st.warning(f"⚠️ **Completeness: {completeness:.1f}%** (Some gaps)")
                else:
                    st.error(f"❌ **Completeness: {completeness:.1f}%** (Significant gaps)")

            with col_q2:
                # Visualizing Missing Data
                missing_dir = df_raw['Wind Dir (10s deg)'].isna().sum()
                missing_data = pd.DataFrame({
                    'Column': ['Wind Speed', 'Wind Direction'],
                    'Missing Count': [missing_speed, missing_dir],
                    'Valid Count': [total_rows - missing_speed, total_rows - missing_dir]
                })
                
                fig_qual = go.Figure(data=[
                    go.Bar(name='Valid', x=missing_data['Column'], y=missing_data['Valid Count'], marker_color='green'),
                    go.Bar(name='Missing', x=missing_data['Column'], y=missing_data['Missing Count'], marker_color='red')
                ])
                fig_qual.update_layout(barmode='stack', title="Data Completeness Visualization", height=300)
                st.plotly_chart(fig_qual, use_container_width=True)

        # --- TAB 2: FREQUENCY ANALYSIS ---
        with tab2:
            st.subheader("Comparative Return Period Analysis")
            
            # Filters
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                scope = st.radio("Scope:", ["All Directions", "Specific Direction"], horizontal=True)
            with col_f2:
                if scope == "Specific Direction":
                    sel_dir = st.selectbox("Select Direction", all_dirs)
                    df_analysis = df_clean[df_clean['Direction'] == sel_dir]
                    scope_label = f"Direction: {sel_dir}"
                else:
                    df_analysis = df_clean
                    scope_label = "All Directions"
            
            if not selected_dists:
                st.warning("Please select at least one distribution from the Sidebar.")
            else:
                # Prepare Plot
                fig = go.Figure()
                
                annual_max_data = df_analysis.groupby('Year')['Wind Spd (km/h)'].max()
                
                if len(annual_max_data) >= 2:
                    # Plot Raw Data (Observed) - Once
                    if st.checkbox("Show Observed Annual Maxima", value=True):
                        sorted_max = np.sort(annual_max_data.values)
                        n = len(sorted_max)
                        rank = np.arange(1, n + 1)
                        t_empirical = (n + 1) / (n + 1 - rank)
                        
                        fig.add_trace(go.Scatter(
                            x=t_empirical, y=sorted_max, 
                            mode='markers', name='Observed Max',
                            marker=dict(color='black', opacity=0.5, size=8)
                        ))

                    # Iterate through Selected Distributions
                    combined_results = {}
                    
                    for dist_name in selected_dists:
                        results, _, params = calculate_return_levels(df_analysis, return_periods, dist_name)
                        
                        if results and params:
                            combined_results[dist_name] = results
                            
                            t_smooth = np.logspace(0.1, 3.1, 100) 
                            dist_func = get_distribution_func(dist_name)
                            ws_smooth = [dist_func.ppf(1 - 1/t, *params) for t in t_smooth]
                            
                            fig.add_trace(go.Scatter(
                                x=t_smooth, y=ws_smooth, 
                                mode='lines', name=f'{dist_name} Fit'
                            ))

                    fig.update_layout(
                        xaxis_type="log", 
                        xaxis_title="Return Period (Years)", 
                        yaxis_title="Wind Speed (km/h)",
                        title=f"Return Level Comparison ({scope_label})",
                        hovermode="x unified",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    if combined_results:
                        st.subheader("Calculated Return Levels (km/h)")
                        comp_df = pd.DataFrame(combined_results)
                        comp_df.index.name = "Return Period (Years)"
                        st.dataframe(comp_df.style.format("{:.2f}"), use_container_width=True)
                        
                        csv = comp_df.to_csv().encode('utf-8')
                        st.download_button("Download Results CSV", data=csv, file_name="return_levels_comparison.csv", mime="text/csv")
                else:
                    st.warning("Insufficient data (need at least 2 years).")

        # --- TAB 3: DIRECTIONAL ANALYSIS ---
        with tab3:
            st.subheader("Directional Return Periods (Wind Rose)")
            
            col_rose1, col_rose2 = st.columns([1, 2])
            
            with col_rose1:
                default_dist = selected_dists[0] if selected_dists else "Gumbel"
                rose_dist = st.selectbox("Select Distribution for Wind Rose:", 
                                         ["Gumbel", "GEV", "Weibull", "Normal"], 
                                         index=["Gumbel", "GEV", "Weibull", "Normal"].index(default_dist))
                
                selected_rps = st.multiselect("Select Return Periods:", return_periods, default=[10, 50, 100])

            with col_rose2:
                # Mapping directions to standard angles for Plotly
                dir_angles = {
                    'N': 0, 'NE': 45, 'E': 90, 'SE': 135, 
                    'S': 180, 'SW': 225, 'W': 270, 'NW': 315
                }
                ordered_dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
                
                # Calculate for all directions
                dir_results = {}
                for d in ordered_dirs:
                    sub = df_clean[df_clean['Direction'] == d]
                    res, _, _ = calculate_return_levels(sub, return_periods, rose_dist)
                    if res:
                        dir_results[d] = res
                
                if dir_results and selected_rps:
                    fig_rose = go.Figure()
                    
                    for rp in selected_rps:
                        r_values = []
                        theta_values = []
                        
                        for d in ordered_dirs:
                            val = dir_results.get(d, {}).get(rp, 0) # Default to 0
                            angle = dir_angles[d]
                            
                            r_values.append(val)
                            theta_values.append(angle)
                        
                        # Close the loop
                        r_values.append(r_values[0])
                        theta_values.append(theta_values[0])
                        
                        fig_rose.add_trace(go.Scatterpolar(
                            r=r_values, 
                            theta=theta_values, 
                            fill='toself', 
                            name=f'{rp}-Year',
                            hovertemplate='Direction: %{text}<br>Speed: %{r:.1f} km/h',
                            text=[f"{d} ({dir_angles[d]}°)" for d in ordered_dirs] + [f"{ordered_dirs[0]} ({dir_angles[ordered_dirs[0]]}°)"]
                        ))
                    
                    # Update Layout for Compass Style
                    fig_rose.update_layout(
                        polar=dict(
                            radialaxis=dict(visible=True, range=[0, max([max(v.values()) for v in dir_results.values() if v]) * 1.1]),
                            angularaxis=dict(
                                tickmode="array",
                                tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                                ticktext=["N (0°)", "NE (45°)", "E (90°)", "SE (135°)", "S (180°)", "SW (225°)", "W (270°)", "NW (315°)"],
                                direction="clockwise",
                                rotation=90  # 0 is at Top
                            )
                        ),
                        showlegend=True,
                        title=f"Directional Return Period ({rose_dist})",
                        height=600
                    )
                    st.plotly_chart(fig_rose, use_container_width=True)
                else:
                    st.info("Select return periods to visualize.")

else:
    st.info("Please upload a CSV file in the sidebar to begin.")