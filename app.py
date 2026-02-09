import streamlit as st
import pandas as pd
import tempfile
import os
import time
from Master_agent import run_pipeline

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AutoEDA Pro | AI-Powered Data Analysis",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# SIMPLE STYLING
# -----------------------------
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0 2rem 0;
    }
    .section-title {
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #f0f0f0;
    }
    .metric-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem 0;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
    }
    .stButton > button {
        width: 100%;
    }
    .chart-container {
        margin-bottom: 1.5rem;
    }
    .chart-caption {
        font-size: 0.85rem;
        color: #666;
        text-align: center;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# SESSION STATE INIT
# -----------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "file_path" not in st.session_state:
    st.session_state.file_path = None

# -----------------------------
# CHART CAPTION HELPER
# -----------------------------
def get_chart_caption(file_name):
    name = file_name.lower()
    if "heatmap" in name:
        return "Correlation Heatmap"
    elif "histogram" in name or "distribution" in name:
        return "Distribution Plot"
    elif "boxplot" in name or "box" in name:
        return "Box Plot"
    elif "scatter" in name:
        return "Scatter Plot"
    elif "missing" in name:
        return "Missing Values"
    elif "bar" in name:
        return "Bar Chart"
    else:
        return "Data Visualization"

# -----------------------------
# HEADER
# -----------------------------
st.markdown('<div class="main-header">', unsafe_allow_html=True)
st.title("🤖 AutoEDA Pro")
st.markdown("AI-Powered Data Analysis")
st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# FILE UPLOAD SECTION
# -----------------------------
st.markdown("### 📁 Upload Your Data")
uploaded_file = st.file_uploader(
    "Upload file",
    type=["csv", "xlsx" , "parquet" , "orc"],
    help="Upload your dataset for automated analysis"
)

if uploaded_file:
    with st.spinner("Uploading file..."):
        temp_dir = tempfile.mkdtemp()
        file_path = os.path.join(temp_dir, uploaded_file.name)
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.session_state.file_path = file_path
    
    # Show file info
    try:
        df = pd.read_csv(file_path) if uploaded_file.name.endswith('.csv') else pd.read_excel(file_path)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"**File:** `{uploaded_file.name}`")
        with col2:
            st.markdown(f"**Rows:** `{len(df):,}`")
        with col3:
            st.markdown(f"**Columns:** `{len(df.columns):,}`")
        
        st.success("File uploaded successfully!")
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")

# -----------------------------
# ANALYSIS BUTTON
# -----------------------------
if st.session_state.file_path and not st.session_state.result:
    st.markdown("---")
    if st.button("🚀 Start Analysis", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Simulate progress
            steps = ["Loading data", "Analyzing data", "Generating visualizations", "Creating report", "Cleaning data"]
            for i, step in enumerate(steps):
                progress = int((i / len(steps)) * 100)
                progress_bar.progress(progress)
                status_text.text(f"Step {i+1}/{len(steps)}: {step}")
                time.sleep(0.3)
            
            # Run actual pipeline
            result = run_pipeline(st.session_state.file_path)
            st.session_state.result = result
            
            progress_bar.progress(100)
            status_text.text("✅ Analysis complete!")
            
        except Exception as e:
            st.error(f"Error during analysis: {str(e)}")
            progress_bar.empty()
            status_text.empty()

# -----------------------------
# DISPLAY RESULTS IN SINGLE COLUMN
# -----------------------------
if st.session_state.result:
    result = st.session_state.result
    
    # Separator
    st.markdown("---")
    
    # 1. RAW DATA SECTION
    st.markdown("### 📄 Original Data")
    raw_df = result.get("raw_df", pd.DataFrame())
    if not raw_df.empty:
        st.dataframe(raw_df.head(100), use_container_width=True)
        with st.expander("View Data Statistics"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Data Types:**")
                st.write(raw_df.dtypes.value_counts())
            with col2:
                st.write("**Missing Values:**")
                missing = raw_df.isnull().sum()
                missing = missing[missing > 0]
                if len(missing) > 0:
                    st.write(missing)
                else:
                    st.write("No missing values")
    else:
        st.info("No raw data available")
    
    # 2. VISUALIZATIONS SECTION - 3 COLUMNS GRID
    st.markdown("---")
    st.markdown("### 📊 Visualizations")
    plot_paths = result.get("plot_paths", [])
    if plot_paths:
        # Display in 3-column grid
        cols_per_row = 3
        rows_needed = (len(plot_paths) + cols_per_row - 1) // cols_per_row
        
        for row in range(rows_needed):
            cols = st.columns(cols_per_row)
            for col_idx in range(cols_per_row):
                plot_idx = row * cols_per_row + col_idx
                if plot_idx < len(plot_paths):
                    with cols[col_idx]:
                        st.image(plot_paths[plot_idx], use_container_width=True)
                        caption = get_chart_caption(plot_paths[plot_idx])
                        st.markdown(f'<div class="chart-caption">{caption}</div>', unsafe_allow_html=True)
    else:
        st.info("No visualizations generated")
    
    # 3. AI REPORT SECTION
    st.markdown("---")
    st.markdown("### 🤖 AI Analysis Report")
    eda_summary = result.get("eda_summary", "No report generated")
    st.markdown(eda_summary)
    
    # 4. CLEANED DATA SECTION
    st.markdown("---")
    st.markdown("### ✅ Cleaned Data")
    clean_df = result.get("clean_df", pd.DataFrame())
    if not clean_df.empty:
        st.dataframe(clean_df.head(100), use_container_width=True)
        
        # Show cleaning stats
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{len(clean_df):,}</div>', unsafe_allow_html=True)
            st.markdown('<div class="metric-label">Total Rows</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{len(clean_df.columns)}</div>', unsafe_allow_html=True)
            st.markdown('<div class="metric-label">Columns</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            original_rows = len(raw_df) if not raw_df.empty else 0
            cleaned_rows = len(clean_df)
            if original_rows > 0:
                diff = original_rows - cleaned_rows
                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-value">{diff:,}</div>', unsafe_allow_html=True)
                st.markdown('<div class="metric-label">Rows Removed</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-value">-</div>', unsafe_allow_html=True)
                st.markdown('<div class="metric-label">Rows Removed</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
    
    # 5. DOWNLOAD & RESET SECTION
    st.markdown("---")
    st.markdown("### 💾 Export & Reset")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if not clean_df.empty:
            csv_clean = clean_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Cleaned Data",
                data=csv_clean,
                file_name="cleaned_data.csv",
                mime="text/csv"
            )
        else:
            st.button("📥 Download Cleaned Data", disabled=True)
    
    with col2:
        if eda_summary:
            st.download_button(
                label="📄 Download Report",
                data=eda_summary,
                file_name="analysis_report.txt",
                mime="text/plain"
            )
        else:
            st.button("📄 Download Report", disabled=True)
    
    with col3:
        if st.button("🔄 New Analysis"):
            st.session_state.result = None
            st.session_state.file_path = None
            st.rerun()

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
