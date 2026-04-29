"""
Chart creation functions using Plotly.
"""
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# Color palette
COLORS = {
    'primary': '#7C3AED',
    'secondary': '#06B6D4',
    'accent': '#F59E0B',
    'success': '#10B981',
    'danger': '#EF4444',
    'bg': '#0F0F1A',
    'card': '#1A1A2E',
    'text': '#E2E8F0',
    'muted': '#94A3B8',
    'gradient': ['#7C3AED', '#6366F1', '#06B6D4', '#10B981', '#F59E0B'],
}

LAYOUT_DEFAULTS = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter, sans-serif', color=COLORS['text']),
    margin=dict(l=40, r=40, t=50, b=40),
    xaxis=dict(gridcolor='rgba(148,163,184,0.1)', showgrid=True),
    yaxis=dict(gridcolor='rgba(148,163,184,0.1)', showgrid=True),
    legend=dict(bgcolor='rgba(0,0,0,0)'),
    hoverlabel=dict(bgcolor=COLORS['card'], font_color=COLORS['text']),
)


def sales_trend_chart(agg_df):
    """Overall sales trend line chart."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=agg_df['Date'], y=agg_df['Total_Sales'],
        mode='lines', name='Total Weekly Sales',
        line=dict(color=COLORS['primary'], width=2),
        fill='tozeroy', fillcolor='rgba(124,58,237,0.1)',
        hovertemplate='%{x|%b %d, %Y}<br>Sales: $%{y:,.0f}<extra></extra>'
    ))
    ma = agg_df['Total_Sales'].rolling(8).mean()
    fig.add_trace(go.Scatter(
        x=agg_df['Date'], y=ma,
        mode='lines', name='8-Week Moving Avg',
        line=dict(color=COLORS['accent'], width=2, dash='dash'),
        hovertemplate='%{x|%b %d, %Y}<br>MA: $%{y:,.0f}<extra></extra>'
    ))
    fig.update_layout(**LAYOUT_DEFAULTS, title='📈 Weekly Sales Trend (All Stores)',
                       height=420, hovermode='x unified')
    return fig


def store_comparison_chart(df, metric='mean'):
    """Bar chart comparing stores."""
    if metric == 'mean':
        store_data = df.groupby('Store')['Weekly_Sales'].mean().reset_index()
        title = '🏪 Average Weekly Sales by Store'
    elif metric == 'sum':
        store_data = df.groupby('Store')['Weekly_Sales'].sum().reset_index()
        title = '🏪 Total Sales by Store'
    else:
        store_data = df.groupby('Store')['Weekly_Sales'].std().reset_index()
        title = '🏪 Sales Variability by Store (Std Dev)'

    store_data = store_data.sort_values('Weekly_Sales', ascending=True)
    colors = px.colors.sample_colorscale('Viridis', np.linspace(0.2, 0.9, len(store_data)))
    
    fig = go.Figure(go.Bar(
        x=store_data['Weekly_Sales'], y=store_data['Store'].astype(str),
        orientation='h', marker=dict(color=colors),
        hovertemplate='Store %{y}<br>Sales: $%{x:,.0f}<extra></extra>'
    ))
    fig.update_layout(**LAYOUT_DEFAULTS, title=title, height=700,
                       yaxis_title='Store', xaxis_title='Sales ($)')
    return fig


def forecast_chart(dates, actual, smoothed, future_dates, future_vals, method_name):
    """Forecast visualization with historical + predicted."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=actual, mode='lines', name='Actual Sales',
        line=dict(color=COLORS['muted'], width=1.5),
        hovertemplate='%{x|%b %d, %Y}<br>Actual: $%{y:,.0f}<extra></extra>'
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=smoothed, mode='lines', name=method_name,
        line=dict(color=COLORS['primary'], width=2.5),
        hovertemplate='%{x|%b %d, %Y}<br>Fitted: $%{y:,.0f}<extra></extra>'
    ))
    if future_dates is not None and future_vals is not None:
        fig.add_trace(go.Scatter(
            x=future_dates, y=future_vals, mode='lines+markers',
            name='Forecast', line=dict(color=COLORS['success'], width=2.5, dash='dot'),
            marker=dict(size=6, color=COLORS['success']),
            hovertemplate='%{x|%b %d, %Y}<br>Forecast: $%{y:,.0f}<extra></extra>'
        ))
        # Confidence band (±10%)
        upper = [v * 1.10 for v in future_vals]
        lower = [v * 0.90 for v in future_vals]
        fig.add_trace(go.Scatter(
            x=list(future_dates) + list(future_dates)[::-1],
            y=upper + lower[::-1], fill='toself', name='90% Confidence',
            fillcolor='rgba(16,185,129,0.1)', line=dict(width=0),
            hoverinfo='skip'
        ))
    fig.update_layout(**LAYOUT_DEFAULTS, title=f'📊 Demand Forecast — {method_name}',
                       height=450, hovermode='x unified')
    return fig


def holiday_impact_chart(df):
    """Holiday vs Non-Holiday comparison."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Average Sales', 'Sales Distribution'),
                        specs=[[{'type': 'bar'}, {'type': 'box'}]])
    
    holiday_avg = df[df['Holiday_Flag'] == 1]['Weekly_Sales'].mean()
    non_holiday_avg = df[df['Holiday_Flag'] == 0]['Weekly_Sales'].mean()
    
    fig.add_trace(go.Bar(
        x=['Holiday', 'Non-Holiday'], y=[holiday_avg, non_holiday_avg],
        marker=dict(color=[COLORS['accent'], COLORS['primary']]),
        text=[f'${holiday_avg:,.0f}', f'${non_holiday_avg:,.0f}'],
        textposition='outside', name='Average',
        hovertemplate='%{x}<br>$%{y:,.0f}<extra></extra>'
    ), row=1, col=1)
    
    fig.add_trace(go.Box(
        y=df[df['Holiday_Flag'] == 1]['Weekly_Sales'], name='Holiday',
        marker_color=COLORS['accent'], boxmean=True
    ), row=1, col=2)
    fig.add_trace(go.Box(
        y=df[df['Holiday_Flag'] == 0]['Weekly_Sales'], name='Non-Holiday',
        marker_color=COLORS['primary'], boxmean=True
    ), row=1, col=2)
    
    fig.update_layout(**LAYOUT_DEFAULTS, title='🎄 Holiday vs Non-Holiday Sales Impact',
                       height=420, showlegend=False)
    return fig


def correlation_scatter(df, factor):
    """Scatter plot of sales vs a factor."""
    color_map = {
        'Temperature': COLORS['accent'],
        'Fuel_Price': COLORS['danger'],
        'CPI': COLORS['success'],
        'Unemployment': COLORS['secondary']
    }
    emoji_map = {
        'Temperature': '🌡️', 'Fuel_Price': '⛽',
        'CPI': '📊', 'Unemployment': '👥'
    }
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[factor], y=df['Weekly_Sales'], mode='markers',
        marker=dict(color=color_map.get(factor, COLORS['primary']),
                     size=4, opacity=0.4),
        hovertemplate=f'{factor}: %{{x:.2f}}<br>Sales: $%{{y:,.0f}}<extra></extra>'
    ))
    
    # Add trendline
    z = np.polyfit(df[factor].values, df['Weekly_Sales'].values, 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[factor].min(), df[factor].max(), 100)
    fig.add_trace(go.Scatter(
        x=x_line, y=p(x_line), mode='lines', name='Trend',
        line=dict(color='white', width=2, dash='dash')
    ))
    
    corr = df[factor].corr(df['Weekly_Sales'])
    fig.update_layout(**LAYOUT_DEFAULTS,
                       title=f'{emoji_map.get(factor, "")} {factor} vs Sales (r = {corr:.3f})',
                       height=380, showlegend=False,
                       xaxis_title=factor, yaxis_title='Weekly Sales ($)')
    return fig


def monthly_heatmap(df):
    """Monthly sales heatmap by store."""
    pivot = df.pivot_table(values='Weekly_Sales', index='Store',
                           columns='Month', aggfunc='mean')
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=month_labels[:pivot.shape[1]],
        y=[f'Store {s}' for s in pivot.index],
        colorscale='Viridis', hovertemplate='%{y}, %{x}<br>Avg Sales: $%{z:,.0f}<extra></extra>'
    ))
    fig.update_layout(**LAYOUT_DEFAULTS, title='🗓️ Monthly Sales Heatmap by Store',
                       height=800)
    return fig


def yearly_comparison(df):
    """Year-over-year sales comparison."""
    yearly = df.groupby(['Year', 'Month']).agg(
        Avg_Sales=('Weekly_Sales', 'mean')
    ).reset_index()
    
    fig = go.Figure()
    colors_yr = {2010: COLORS['primary'], 2011: COLORS['secondary'], 2012: COLORS['accent']}
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    for year in sorted(yearly['Year'].unique()):
        yr_data = yearly[yearly['Year'] == year]
        fig.add_trace(go.Scatter(
            x=[month_labels[m - 1] for m in yr_data['Month']],
            y=yr_data['Avg_Sales'], mode='lines+markers',
            name=str(year), line=dict(color=colors_yr.get(year, COLORS['primary']), width=2.5),
            marker=dict(size=7),
            hovertemplate=f'{year} - %{{x}}<br>Avg Sales: $%{{y:,.0f}}<extra></extra>'
        ))
    
    fig.update_layout(**LAYOUT_DEFAULTS, title='📅 Year-over-Year Sales Comparison',
                       height=400, hovermode='x unified')
    return fig
