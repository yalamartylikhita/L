"""
Demand & Forecasting in Supply Chain Management using LLM
Streamlit Dashboard - Main Application
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import timedelta

from utils import (load_data, get_aggregate_sales, generate_forecast,
                   get_holiday_stats, get_correlation_data, prepare_llm_context)
from charts import (sales_trend_chart, store_comparison_chart, forecast_chart,
                     holiday_impact_chart, correlation_scatter, monthly_heatmap,
                     yearly_comparison)

# ─── Page Config ───
st.set_page_config(
    page_title="Demand Forecasting | Supply Chain Management",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Global */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0F0F1A 0%, #1A1A2E 50%, #16213E 100%); }

/* Header */
.hero-title {
    font-size: 2.8rem; font-weight: 800; text-align: center;
    background: linear-gradient(135deg, #7C3AED, #06B6D4, #F59E0B);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem; letter-spacing: -0.02em;
}
.hero-sub {
    text-align: center; color: #94A3B8; font-size: 1.1rem;
    margin-bottom: 2rem; font-weight: 300;
}

/* Metric Cards */
.metric-card {
    background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(6,182,212,0.1));
    border: 1px solid rgba(124,58,237,0.3); border-radius: 16px;
    padding: 1.5rem; text-align: center;
    backdrop-filter: blur(10px); transition: transform 0.3s, box-shadow 0.3s;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 30px rgba(124,58,237,0.3);
}
.metric-value {
    font-size: 1.8rem; font-weight: 700;
    background: linear-gradient(135deg, #7C3AED, #06B6D4);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.metric-label { color: #94A3B8; font-size: 0.85rem; margin-top: 0.3rem; }
.metric-icon { font-size: 2rem; margin-bottom: 0.5rem; }

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px; background: rgba(26,26,46,0.5);
    border-radius: 12px; padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px; color: #94A3B8; font-weight: 500;
    padding: 10px 20px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7C3AED, #6366F1) !important;
    color: white !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1A1A2E, #16213E) !important;
    border-right: 1px solid rgba(124,58,237,0.2);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 { color: #E2E8F0; }

/* Chat messages */
.llm-msg {
    background: rgba(124,58,237,0.1); border: 1px solid rgba(124,58,237,0.2);
    border-radius: 12px; padding: 1rem; margin: 0.5rem 0;
    color: #E2E8F0; line-height: 1.6;
}
.user-msg {
    background: rgba(6,182,212,0.1); border: 1px solid rgba(6,182,212,0.2);
    border-radius: 12px; padding: 1rem; margin: 0.5rem 0;
    color: #E2E8F0; text-align: right;
}

/* Section headers */
.section-header {
    font-size: 1.3rem; font-weight: 600; color: #E2E8F0;
    border-bottom: 2px solid rgba(124,58,237,0.3);
    padding-bottom: 0.5rem; margin: 1.5rem 0 1rem 0;
}

/* Plotly chart containers */
[data-testid="stPlotlyChart"] {
    background: rgba(26,26,46,0.3); border-radius: 12px;
    border: 1px solid rgba(124,58,237,0.15); padding: 0.5rem;
}

/* Divider */
hr { border-color: rgba(124,58,237,0.2) !important; }
</style>
""", unsafe_allow_html=True)


# ─── Load Data ───
@st.cache_data
def cached_load():
    return load_data("Walmart.csv")

df = cached_load()

# ─── Hero Header ───
st.markdown('<h1 class="hero-title">📦 Demand & Forecasting Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">Supply Chain Management powered by AI & Machine Learning — Walmart Dataset Analysis</p>', unsafe_allow_html=True)

# ─── KPI Metrics ───
total_sales = df['Weekly_Sales'].sum()
avg_sales = df['Weekly_Sales'].mean()
num_stores = df['Store'].nunique()
date_range = f"{df['Date'].min().strftime('%b %Y')} — {df['Date'].max().strftime('%b %Y')}"
holiday_stats = get_holiday_stats(df)

cols = st.columns(5)
metrics = [
    ("💰", f"${total_sales / 1e9:.2f}B", "Total Sales"),
    ("📊", f"${avg_sales:,.0f}", "Avg Weekly Sales"),
    ("🏪", f"{num_stores}", "Stores Analyzed"),
    ("📅", date_range, "Date Range"),
    ("🎄", f"+{holiday_stats['pct_increase']:.1f}%", "Holiday Premium"),
]
for col, (icon, value, label) in zip(cols, metrics):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Sidebar Filters ───
with st.sidebar:
    st.markdown("## 🎛️ Controls")
    st.markdown("---")
    
    # Store filter
    store_options = ['All Stores'] + [f'Store {i}' for i in sorted(df['Store'].unique())]
    selected_store = st.selectbox("🏪 Select Store", store_options)
    
    if selected_store != 'All Stores':
        store_num = int(selected_store.split(' ')[1])
        filtered_df = df[df['Store'] == store_num]
    else:
        filtered_df = df.copy()
    
    st.markdown("---")
    st.markdown("### 📈 Forecast Settings")
    
    forecast_method = st.selectbox("Method", ['Moving Average', 'Exponential Smoothing', 'Linear Regression'])
    n_future = st.slider("Forecast Weeks", 4, 24, 12)
    
    if forecast_method == 'Moving Average':
        window = st.slider("Window Size", 2, 16, 4)
        alpha = 0.3
    elif forecast_method == 'Exponential Smoothing':
        alpha = st.slider("Smoothing Factor (α)", 0.05, 0.95, 0.3, 0.05)
        window = 4
    else:
        window = 4
        alpha = 0.3
    
    st.markdown("---")
    st.markdown("### 🤖 LLM Settings")
    gemini_key = st.text_input("Gemini API Key", type="password",
                                help="Get free key at aistudio.google.com/apikey")
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; color:#64748B; font-size:0.75rem; padding:1rem 0;">
        Built with Streamlit & Plotly<br>
        Demand Forecasting • SCM • LLM
    </div>
    """, unsafe_allow_html=True)


# ─── Main Tabs ───
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Sales Overview", "🏪 Store Analysis", "🔮 Forecasting",
    "🎄 Holiday Impact", "🔗 Correlations", "🤖 LLM Insights"
])

# ═══════════════════════════════════════════
# TAB 1: SALES OVERVIEW
# ═══════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Sales Trend Analysis</div>', unsafe_allow_html=True)
    
    agg = get_aggregate_sales(filtered_df)
    st.plotly_chart(sales_trend_chart(agg), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(yearly_comparison(filtered_df), use_container_width=True)
    with col2:
        # Monthly average bar chart
        monthly = filtered_df.groupby('Month_Name')['Weekly_Sales'].mean().reindex(
            ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        )
        import plotly.graph_objects as go
        fig_m = go.Figure(go.Bar(
            x=monthly.index, y=monthly.values,
            marker=dict(color=monthly.values,
                        colorscale=[[0, '#7C3AED'], [0.5, '#06B6D4'], [1, '#F59E0B']]),
            hovertemplate='%{x}<br>Avg: $%{y:,.0f}<extra></extra>'
        ))
        fig_m.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Inter, sans-serif', color='#E2E8F0'),
            title='📊 Average Sales by Month', height=400,
            margin=dict(l=40, r=40, t=50, b=40),
            xaxis=dict(gridcolor='rgba(148,163,184,0.1)'),
            yaxis=dict(gridcolor='rgba(148,163,184,0.1)'),
        )
        st.plotly_chart(fig_m, use_container_width=True)


# ═══════════════════════════════════════════
# TAB 2: STORE ANALYSIS
# ═══════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Store Performance Comparison</div>', unsafe_allow_html=True)
    
    metric_choice = st.radio("Metric", ['Average Sales', 'Total Sales', 'Sales Variability'],
                              horizontal=True)
    metric_map = {'Average Sales': 'mean', 'Total Sales': 'sum', 'Sales Variability': 'std'}
    st.plotly_chart(store_comparison_chart(df, metric_map[metric_choice]), use_container_width=True)
    
    st.markdown('<div class="section-header">Monthly Heatmap</div>', unsafe_allow_html=True)
    st.plotly_chart(monthly_heatmap(df), use_container_width=True)


# ═══════════════════════════════════════════
# TAB 3: FORECASTING
# ═══════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Demand Forecasting Engine</div>', unsafe_allow_html=True)
    
    # Prepare time series
    if selected_store == 'All Stores':
        ts_data = get_aggregate_sales(df)
        series = ts_data['Total_Sales']
        dates = ts_data['Date']
    else:
        ts_data = filtered_df.sort_values('Date')
        series = ts_data['Weekly_Sales'].reset_index(drop=True)
        dates = ts_data['Date'].reset_index(drop=True)
    
    method_map = {'Moving Average': 'ma', 'Exponential Smoothing': 'es', 'Linear Regression': 'lr'}
    method_key = method_map[forecast_method]
    
    smoothed, future_vals = generate_forecast(series, dates, method_key, window, alpha, n_future)
    
    # Generate future dates
    last_date = dates.iloc[-1]
    future_dates = pd.date_range(start=last_date + timedelta(weeks=1), periods=n_future, freq='W')
    
    st.plotly_chart(
        forecast_chart(dates, series, smoothed, future_dates, future_vals, forecast_method),
        use_container_width=True
    )
    
    # Forecast summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📈 Last Actual", f"${series.iloc[-1]:,.0f}")
    with col2:
        st.metric("🔮 Next Week Forecast", f"${future_vals[0]:,.0f}",
                   delta=f"{((future_vals[0] - series.iloc[-1]) / series.iloc[-1] * 100):.1f}%")
    with col3:
        st.metric("📊 Avg Forecast", f"${np.mean(future_vals):,.0f}")
    with col4:
        if method_key == 'lr':
            from utils import linear_regression_forecast
            _, _, r2, slope, _ = linear_regression_forecast(series, n_future)
            st.metric("📐 R² Score", f"{r2:.4f}")
        else:
            st.metric("📅 Forecast Horizon", f"{n_future} weeks")
    
    # Forecast table
    with st.expander("📋 View Forecast Table"):
        forecast_df = pd.DataFrame({
            'Date': future_dates,
            'Forecasted Sales': [f"${v:,.0f}" for v in future_vals],
            'Lower Bound (90%)': [f"${v * 0.9:,.0f}" for v in future_vals],
            'Upper Bound (90%)': [f"${v * 1.1:,.0f}" for v in future_vals],
        })
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════
# TAB 4: HOLIDAY IMPACT
# ═══════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Holiday vs Non-Holiday Analysis</div>', unsafe_allow_html=True)
    
    st.plotly_chart(holiday_impact_chart(filtered_df), use_container_width=True)
    
    hs = get_holiday_stats(filtered_df)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🎄</div>
            <div class="metric-value">${hs['holiday_mean']:,.0f}</div>
            <div class="metric-label">Holiday Avg Sales ({hs['holiday_count']} weeks)</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">📅</div>
            <div class="metric-value">${hs['non_holiday_mean']:,.0f}</div>
            <div class="metric-label">Non-Holiday Avg Sales ({hs['non_holiday_count']} weeks)</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">📈</div>
            <div class="metric-value">+{hs['pct_increase']:.1f}%</div>
            <div class="metric-label">Holiday Sales Premium</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Holiday weeks detail
    with st.expander("📋 Holiday Weeks Detail"):
        holiday_weeks = filtered_df[filtered_df['Holiday_Flag'] == 1][['Store', 'Date', 'Weekly_Sales']].copy()
        holiday_weeks['Date'] = holiday_weeks['Date'].dt.strftime('%b %d, %Y')
        holiday_weeks['Weekly_Sales'] = holiday_weeks['Weekly_Sales'].apply(lambda x: f"${x:,.0f}")
        st.dataframe(holiday_weeks, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════
# TAB 5: CORRELATIONS
# ═══════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Factor Correlation Analysis</div>', unsafe_allow_html=True)
    
    # Correlation heatmap
    corr = get_correlation_data(filtered_df)
    import plotly.figure_factory as ff
    
    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale=[[0, '#EF4444'], [0.5, '#1A1A2E'], [1, '#06B6D4']],
        text=np.round(corr.values, 3), texttemplate='%{text}',
        textfont=dict(size=12, color='white'),
        hovertemplate='%{x} × %{y}<br>r = %{z:.3f}<extra></extra>'
    ))
    fig_corr.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, sans-serif', color='#E2E8F0'),
        title='🔗 Correlation Matrix', height=450,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Scatter plots
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(correlation_scatter(filtered_df, 'Temperature'), use_container_width=True)
        st.plotly_chart(correlation_scatter(filtered_df, 'CPI'), use_container_width=True)
    with col2:
        st.plotly_chart(correlation_scatter(filtered_df, 'Fuel_Price'), use_container_width=True)
        st.plotly_chart(correlation_scatter(filtered_df, 'Unemployment'), use_container_width=True)


# ═══════════════════════════════════════════
# TAB 6: LLM INSIGHTS
# ═══════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-header">🤖 AI-Powered Supply Chain Insights</div>', unsafe_allow_html=True)
    
    # API Key input directly in the tab
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(124,58,237,0.2), rgba(6,182,212,0.15));
         border: 1px solid rgba(124,58,237,0.4); border-radius: 12px; padding: 1.2rem; margin-bottom: 1rem;">
        <p style="color:#E2E8F0; margin:0 0 0.5rem 0; font-weight:600;">🔑 Enter your Gemini API Key below</p>
        <p style="color:#94A3B8; margin:0; font-size:0.85rem;">
            Get a free key → <a href="https://aistudio.google.com/apikey" target="_blank" 
            style="color:#06B6D4;">aistudio.google.com/apikey</a>
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    gemini_key_tab = st.text_input("Gemini API Key", type="password", key="gemini_key_tab",
                                    placeholder="Paste your Gemini API key here...",
                                    label_visibility="collapsed")
    
    # Use whichever key is provided (tab or sidebar)
    active_key = gemini_key_tab or gemini_key
    
    if active_key and st.button("🔌 Test Connection", key="test_key"):
        try:
            import google.generativeai as genai
            genai.configure(api_key=active_key)
            
            # Diagnostic check
            with st.spinner("Diagnosing connection..."):
                try:
                    models = list(genai.list_models())
                    model_names = [m.name for m in models]
                    st.write("🔍 Found models:", model_names)
                    model_to_use = model_names[0] if model_names else 'gemini-1.5-flash'
                    model = genai.GenerativeModel(model_to_use)
                except Exception as list_err:
                    st.warning(f"⚠️ Could not list models: {str(list_err)}")
                    # Try a blind guess with the most common name
                    model = genai.GenerativeModel('gemini-1.5-flash')
                
                model.generate_content("hi")
            st.success("✅ Connection Successful!")
        except Exception as e:
            st.error(f"❌ Connection Failed: {str(e)}")
            st.markdown("""
            **Common Fixes:**
            1. Ensure **Generative Language API** is enabled in your Google Cloud Project.
            2. Double check you are copying the key from **Google AI Studio** (aistudio.google.com).
            3. Some regions may have different model names.
            """)

    st.markdown("<br>", unsafe_allow_html=True)
    
    if not active_key:
        st.markdown("""
        <div class="metric-card" style="text-align:left; margin-top:0.5rem;">
            <h4 style="color:#E2E8F0;">💡 What you can ask:</h4>
            <ul style="color:#94A3B8; line-height:2;">
                <li>Analyze demand patterns and seasonal trends</li>
                <li>Which stores need inventory optimization?</li>
                <li>Predict holiday season impact on supply chain</li>
                <li>Recommend supply chain strategies based on sales data</li>
                <li>What factors most affect sales performance?</li>
                <li>Compare store performance and suggest improvements</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        try:
            import google.generativeai as genai
            genai.configure(api_key=active_key)
            
            # Diagnostic: Try to list models to see what's available
            available_models = [m.name.replace('models/', '') for m in genai.list_models() 
                               if 'generateContent' in m.supported_generation_methods]
            
            # Model selection with dynamic list
            default_model = "gemini-1.5-flash" if "gemini-1.5-flash" in available_models else "gemini-pro"
            if not available_models:
                available_models = ["gemini-pro", "gemini-1.5-flash", "gemini-1.5-pro"]
            
            model_choice = st.selectbox("🤖 Select Model", 
                                       available_models,
                                       index=available_models.index(default_model) if default_model in available_models else 0,
                                       help="Available models for your API key.")
            
            model = genai.GenerativeModel(model_choice)
            st.success(f"✅ API Key connected! Using {model_choice}")
            
            # Add a button to force refresh the list
            if st.button("🔄 Refresh Model List"):
                st.rerun()
            
            # Initialize chat history
            if 'chat_history' not in st.session_state:
                st.session_state.chat_history = []
            
            data_context = prepare_llm_context(filtered_df)
            
            # Quick prompt buttons
            st.markdown("**⚡ Quick Prompts:**")
            qcols = st.columns(3)
            quick_prompts = [
                "Analyze seasonal demand patterns and their impact on supply chain",
                "Which stores need inventory optimization and why?",
                "Recommend supply chain strategies to reduce costs",
            ]
            for i, qcol in enumerate(qcols):
                if qcol.button(quick_prompts[i][:40] + "...", key=f"qp_{i}"):
                    st.session_state.pending_prompt = quick_prompts[i]
            
            st.markdown("---")
            
            # Display chat history
            for msg in st.session_state.chat_history:
                if msg['role'] == 'user':
                    st.markdown(f'<div class="user-msg">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="llm-msg">🤖 {msg["content"]}</div>', unsafe_allow_html=True)
            
            # Chat input
            user_input = st.chat_input("Ask about demand patterns, forecasting, supply chain...")
            
            # Check for pending prompt from quick buttons
            if hasattr(st.session_state, 'pending_prompt') and st.session_state.pending_prompt:
                user_input = st.session_state.pending_prompt
                st.session_state.pending_prompt = None
            
            if user_input:
                st.session_state.chat_history.append({'role': 'user', 'content': user_input})
                st.markdown(f'<div class="user-msg">🧑 {user_input}</div>', unsafe_allow_html=True)
                
                system_prompt = f"""You are an expert Supply Chain Management analyst specializing in demand forecasting and inventory optimization. 
You are analyzing Walmart store sales data. Use the following data summary to provide actionable, data-driven insights.

{data_context}

{'Store filter active: ' + selected_store if selected_store != 'All Stores' else 'Analyzing all stores.'}

Guidelines:
- Provide specific numbers and percentages from the data
- Give actionable supply chain recommendations
- Use professional SCM terminology
- Structure your response with clear sections
- Be concise but comprehensive
"""
                
                with st.spinner("🤖 Analyzing data with AI..."):
                    response = model.generate_content(system_prompt + "\n\nUser Question: " + user_input)
                    ai_response = response.text
                
                st.session_state.chat_history.append({'role': 'assistant', 'content': ai_response})
                st.markdown(f'<div class="llm-msg">🤖 {ai_response}</div>', unsafe_allow_html=True)
                st.rerun()
                
        except ImportError:
            st.error("❌ Please install google-generativeai: `pip install google-generativeai`")
        except Exception as e:
            error_msg = str(e)
            if "API_KEY_INVALID" in error_msg or "API key not valid" in error_msg:
                st.error("❌ **Invalid API Key!**")
                st.markdown(f"""
                <div style="background-color: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.2); padding: 1rem; border-radius: 8px;">
                    <p style="color: #EF4444; font-weight: bold; margin-bottom: 0.5rem;">The API key you entered is not recognized by Google.</p>
                    <p style="color: #E2E8F0; font-size: 0.9rem;">Please follow these steps to get a working key:</p>
                    <ol style="color: #94A3B8; font-size: 0.85rem; line-height: 1.6;">
                        <li>Go to <a href="https://aistudio.google.com/apikey" target="_blank" style="color: #06B6D4;">Google AI Studio</a></li>
                        <li>Click <b>"Create API key"</b></li>
                        <li>Copy the key (it starts with <b>AIza...</b>)</li>
                        <li>Paste it into the field above and try again.</li>
                    </ol>
                    <p style="color: #94A3B8; font-size: 0.8rem; margin-top: 0.5rem;"><i>Note: It may take up to 30 seconds for a brand new key to become active.</i></p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error(f"❌ Error: {error_msg}")


# ─── Footer ───
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#64748B; padding:1rem;">
    <p>📦 <strong>Demand & Forecasting in Supply Chain Management</strong> | Powered by LLM</p>
    <p style="font-size:0.75rem;">Walmart Dataset • Statistical Forecasting • Google Gemini AI • Streamlit</p>
</div>
""", unsafe_allow_html=True)
