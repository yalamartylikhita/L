"""
Utility functions for data processing and forecasting.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression


def load_data(path="Walmart.csv"):
    """Load and preprocess the Walmart dataset."""
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
    df = df.sort_values(['Store', 'Date']).reset_index(drop=True)
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Month_Name'] = df['Date'].dt.strftime('%b')
    df['Quarter'] = df['Date'].dt.quarter
    return df


def get_aggregate_sales(df):
    """Aggregate weekly sales across all stores."""
    return df.groupby('Date').agg(
        Total_Sales=('Weekly_Sales', 'sum'),
        Avg_Sales=('Weekly_Sales', 'mean'),
        Stores=('Store', 'nunique')
    ).reset_index().sort_values('Date')


def moving_average(series, window=4):
    """Simple Moving Average forecast."""
    ma = series.rolling(window=window).mean()
    last_values = series.tail(window).values
    forecast_val = np.mean(last_values)
    return ma, forecast_val


def exponential_smoothing(series, alpha=0.3):
    """Simple Exponential Smoothing."""
    result = [series.iloc[0]]
    for i in range(1, len(series)):
        result.append(alpha * series.iloc[i] + (1 - alpha) * result[-1])
    smoothed = pd.Series(result, index=series.index)
    forecast_val = alpha * series.iloc[-1] + (1 - alpha) * result[-1]
    return smoothed, forecast_val


def linear_regression_forecast(series, n_future=12):
    """Linear Regression trend forecast."""
    X = np.arange(len(series)).reshape(-1, 1)
    y = series.values
    model = LinearRegression()
    model.fit(X, y)
    trend = model.predict(X)
    future_X = np.arange(len(series), len(series) + n_future).reshape(-1, 1)
    future_pred = model.predict(future_X)
    r_squared = model.score(X, y)
    return trend, future_pred, r_squared, model.coef_[0], model.intercept_


def generate_forecast(series, dates, method='ma', window=4, alpha=0.3, n_future=12):
    """Generate forecast based on selected method."""
    if method == 'ma':
        smoothed, next_val = moving_average(series, window)
        future_vals = [next_val] * n_future
        return smoothed, future_vals
    elif method == 'es':
        smoothed, next_val = exponential_smoothing(series, alpha)
        future_vals = [next_val] * n_future
        return smoothed, future_vals
    elif method == 'lr':
        trend, future_pred, r2, slope, intercept = linear_regression_forecast(series, n_future)
        return pd.Series(trend, index=series.index), future_pred.tolist()


def get_holiday_stats(df):
    """Compare holiday vs non-holiday sales."""
    holiday = df[df['Holiday_Flag'] == 1]['Weekly_Sales']
    non_holiday = df[df['Holiday_Flag'] == 0]['Weekly_Sales']
    return {
        'holiday_mean': holiday.mean(),
        'non_holiday_mean': non_holiday.mean(),
        'holiday_median': holiday.median(),
        'non_holiday_median': non_holiday.median(),
        'holiday_count': len(holiday),
        'non_holiday_count': len(non_holiday),
        'pct_increase': ((holiday.mean() - non_holiday.mean()) / non_holiday.mean()) * 100
    }


def get_correlation_data(df):
    """Get correlation matrix for numeric columns."""
    cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
    return df[cols].corr()


def prepare_llm_context(df):
    """Prepare a data summary for LLM context."""
    agg = get_aggregate_sales(df)
    holiday_stats = get_holiday_stats(df)
    corr = get_correlation_data(df)
    
    top_stores = df.groupby('Store')['Weekly_Sales'].mean().nlargest(5)
    bottom_stores = df.groupby('Store')['Weekly_Sales'].mean().nsmallest(5)
    
    summary = f"""
WALMART SALES DATASET SUMMARY:
- Period: {df['Date'].min().strftime('%b %Y')} to {df['Date'].max().strftime('%b %Y')}
- Stores: {df['Store'].nunique()} stores
- Total Records: {len(df)} weekly observations
- Total Sales: ${df['Weekly_Sales'].sum():,.0f}

SALES STATISTICS:
- Average Weekly Sales (per store): ${df['Weekly_Sales'].mean():,.0f}
- Max Weekly Sales: ${df['Weekly_Sales'].max():,.0f} (Store {df.loc[df['Weekly_Sales'].idxmax(), 'Store']})
- Min Weekly Sales: ${df['Weekly_Sales'].min():,.0f} (Store {df.loc[df['Weekly_Sales'].idxmin(), 'Store']})
- Std Deviation: ${df['Weekly_Sales'].std():,.0f}

TOP 5 STORES (by avg weekly sales):
{top_stores.to_string()}

BOTTOM 5 STORES (by avg weekly sales):
{bottom_stores.to_string()}

HOLIDAY IMPACT:
- Holiday Avg Sales: ${holiday_stats['holiday_mean']:,.0f}
- Non-Holiday Avg Sales: ${holiday_stats['non_holiday_mean']:,.0f}
- Holiday Premium: {holiday_stats['pct_increase']:.1f}%

CORRELATIONS WITH SALES:
- Temperature: {corr.loc['Weekly_Sales','Temperature']:.3f}
- Fuel Price: {corr.loc['Weekly_Sales','Fuel_Price']:.3f}
- CPI: {corr.loc['Weekly_Sales','CPI']:.3f}
- Unemployment: {corr.loc['Weekly_Sales','Unemployment']:.3f}

ECONOMIC INDICATORS RANGE:
- Temperature: {df['Temperature'].min():.1f}°F to {df['Temperature'].max():.1f}°F
- Fuel Price: ${df['Fuel_Price'].min():.3f} to ${df['Fuel_Price'].max():.3f}
- CPI: {df['CPI'].min():.2f} to {df['CPI'].max():.2f}
- Unemployment: {df['Unemployment'].min():.3f}% to {df['Unemployment'].max():.3f}%

MONTHLY SALES PATTERN:
{df.groupby('Month_Name')['Weekly_Sales'].mean().to_string()}
"""
    return summary
