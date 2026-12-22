import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix

st.set_page_config(
    page_title="Johor COVID-19 & Climate Early Warning Dashboard",
    page_icon="🏥",
    layout="wide"
)

# ==============================================================================
# 1. LOAD & HARMONIZE DATA (Uses johor_master_weekly.csv OR raw 3 CSVs)
# ==============================================================================
@st.cache_data
def load_and_prepare_data():
    try:
        df = pd.read_csv('johor_master_weekly.csv')
        df['week_start'] = pd.to_datetime(df['week_start'])
    except FileNotFoundError:
        cases = pd.read_csv('covid_cases.csv')
        vax = pd.read_csv('covid_cases_vaccine.csv')
        weather = pd.read_csv('weather_johor.csv', skiprows=2)

        cases_j = cases[cases['state'] == 'Johor'].copy()
        vax_j = vax[vax['state'] == 'Johor'].copy()
        weather = weather.rename(columns={
            'time': 'date',
            'temperature_2m_mean (°C)': 'temp_mean',
            'precipitation_sum (mm)': 'precip_sum',
            'relative_humidity_2m_mean (%)': 'humidity_mean'
        })

        df_daily = cases_j.merge(vax_j.drop(columns=['state']), on='date', how='inner')
        df_daily = df_daily.merge(weather, on='date', how='inner')
        df_daily['date'] = pd.to_datetime(df_daily['date'])
        df_daily = df_daily.sort_values('date').ffill().bfill()

        iso = df_daily['date'].dt.isocalendar()
        df_daily['iso_year'] = iso.year
        df_daily['iso_week'] = iso.week
        df_daily['year_week'] = df_daily['iso_year'].astype(str) + '-W' + df_daily['iso_week'].astype(str).str.zfill(2)

        df = df_daily.groupby(['iso_year', 'iso_week', 'year_week'], as_index=False).agg(
            week_start=('date', 'min'),
            days_count=('date', 'count'),
            cases_new=('cases_new', 'sum'),
            cases_active_mean=('cases_active', 'mean'),
            cases_cluster=('cases_cluster', 'sum'),
            cases_unvax=('cases_unvax', 'sum'),
            cases_fvax=('cases_fvax', 'sum'),
            cases_boost=('cases_boost', 'sum'),
            temp_mean=('temp_mean', 'mean'),
            precip_sum=('precip_sum', 'sum'),
            humidity_mean=('humidity_mean', 'mean')
        )
        df = df[df['days_count'] == 7].sort_values('week_start').reset_index(drop=True)

    # 1.5 * IQR Outlier Capping on Climate Variables
    for col in ['temp_mean', 'precip_sum', 'humidity_mean']:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[f'{col}_capped'] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    # Feature Engineering (Cases + Vaccine + 1/2-Week Weather Lags)
    df['log_cases'] = np.log1p(df['cases_new'])
    df['log_cases_lag1'] = df['log_cases'].shift(1)
    df['log_cases_lag2'] = df['log_cases'].shift(2)
    df['growth_1w'] = df['log_cases'] - df['log_cases_lag1']
    df['unvax_share'] = df['cases_unvax'] / (df['cases_new'] + 1)
    df['cluster_share'] = df['cases_cluster'] / (df['cases_new'] + 1)

    for lag in [1, 2]:
        df[f'precip_lag{lag}'] = df['precip_sum_capped'].shift(lag)
        df[f'temp_lag{lag}'] = df['temp_mean_capped'].shift(lag)
        df[f'humidity_lag{lag}'] = df['humidity_mean_capped'].shift(lag)

    # Adaptive Epidemic Threshold (8-week rolling mean + 1 SD)
    df['rolling_mean_8w'] = df['cases_new'].rolling(8, min_periods=4).mean()
    df['rolling_std_8w'] = df['cases_new'].rolling(8, min_periods=4).std().fillna(0)
    df['epidemic_threshold'] = df['rolling_mean_8w'] + 1.0 * df['rolling_std_8w']

    # Next-week surge target
    df['target_surge'] = ((df['cases_new'].shift(-1) > df['epidemic_threshold']) &
                          (df['cases_new'].shift(-1) >= 20)).astype(int)
    return df

@st.cache_resource
def train_model(df):
    features = [
        'log_cases', 'log_cases_lag1', 'log_cases_lag2', 'growth_1w',
        'unvax_share', 'cluster_share',
        'precip_lag1', 'precip_lag2', 'temp_lag1', 'temp_lag2',
        'humidity_lag1', 'humidity_lag2'
    ]
    df_model = df.dropna(subset=features + ['target_surge']).iloc[:-1].reset_index(drop=True)
    X = df_model[features]
    y = df_model['target_surge']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=8, class_weight='balanced', random_state=42))
    ])
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    return pipe, features, auc, cm

df = load_and_prepare_data()
model, features, test_auc, cm = train_model(df)

# ==============================================================================
# 2. SIDEBAR: DYNAMIC INTERACTIVE FILTERS (Mandatory: >= 2 filters)
# ==============================================================================
st.sidebar.header("🎛️ Dashboard Controls")

# Filter 1: Date Range Slider
min_date = df['week_start'].min().to_pydatetime()
max_date = df['week_start'].max().to_pydatetime()
date_range = st.sidebar.slider(
    "Select Surveillance Period",
    min_value=min_date,
    max_value=max_date,
    value=(min_date, max_date),
    format="YYYY-MM-DD"
)

# Filter 2: Alert Sensitivity Threshold Slider
alert_threshold = st.sidebar.slider(
    "Surge Alert Sensitivity Threshold (%)",
    min_value=20,
    max_value=80,
    value=50,
    step=5
)

# Filter 3: Climate Driver Selection for Scatter Plot
climate_var = st.sidebar.selectbox(
    "Select Climate Driver (2-Week Lag)",
    options={
        "temp_lag2": "Mean Temperature (°C)",
        "precip_lag2": "Total Precipitation (mm)",
        "humidity_lag2": "Relative Humidity (%)"
    },
    format_func=lambda x: {
        "temp_lag2": "2-Week Lagged Temp (°C)",
        "precip_lag2": "2-Week Lagged Rainfall (mm)",
        "humidity_lag2": "2-Week Lagged Humidity (%)"
    }[x]
)

# Filter DataFrame
filtered_df = df[(df['week_start'] >= date_range[0]) & (df['week_start'] <= date_range[1])].copy()

# Predict surge risk on the latest available week in the selected period
valid_latest = filtered_df.dropna(subset=features)
if len(valid_latest) > 0:
    latest_row = valid_latest.iloc[[-1]]
    risk_prob = model.predict_proba(latest_row[features])[0, 1] * 100
    latest_cases = int(latest_row['cases_new'].values[0])
    latest_baseline = latest_row['rolling_mean_8w'].values[0]
    latest_week = latest_row['year_week'].values[0]
else:
    risk_prob, latest_cases, latest_baseline, latest_week = 0.0, 0, 0.0, "N/A"

# ==============================================================================
# 3. HEADER & EXECUTIVE KPI SUMMARY CARDS
# ==============================================================================
st.title("🏥 Johor COVID-19 Outbreak Forecasting & Early Warning System")
st.caption("BIT34503 Data Science Project | UN SDG 3: Good Health & Well-Being | Harmonizing Epidemiological, Vaccine & Climate Data")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Active Region", "Johor, MY", f"Week: {latest_week}")
col2.metric("Latest Weekly Cases", f"{latest_cases:,}", f"{latest_cases - latest_baseline:+.0f} vs 8w avg")
col3.metric("8-Week Historical Baseline", f"{latest_baseline:,.1f}")
col4.metric("Next-Week Surge Risk", f"{risk_prob:.1f}%", f"ROC-AUC: {test_auc:.2f}")

st.markdown("---")

# ==============================================================================
# 4. ALL 4 ANALYTICAL GRAPHS (Connected to All 3 Datasets)
# ==============================================================================
row1_col1, row1_col2 = st.columns([1.4, 1])

# GRAPH 1: Descriptive — Longitudinal Fever Chart
with row1_col1:
    st.subheader("1️⃣ Descriptive: Longitudinal Fever Chart")
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=filtered_df['week_start'], y=filtered_df['cases_new'],
        mode='lines', name='Weekly New Cases', line=dict(color='#1f77b4', width=2)
    ))
    fig1.add_trace(go.Scatter(
        x=filtered_df['week_start'], y=filtered_df['epidemic_threshold'],
        mode='lines', name='Adaptive Threshold (8w Mean + 1 SD)',
        line=dict(color='#d62728', width=2, dash='dash')
    ))
    fig1.update_layout(
        xaxis_title="Week Start", yaxis_title="Weekly New Cases",
        hovermode="x unified", height=380, margin=dict(l=20, r=20, t=30, b=20)
    )
    st.plotly_chart(fig1, use_container_width=True)

# GRAPH 4 (Easy-to-Read Version): Traffic-Light Risk Bar + Last 10 Weeks Trend
with row1_col2:
    st.subheader("4️⃣ Predictive: Surge Risk ")

    # 1. Horizontal traffic-light bar for the current week
    fig_bar_status = go.Figure()
    fig_bar_status.add_trace(go.Bar(x=[35], y=["Status"], orientation="h", name="Normal (<35%)", marker_color="#22c55e"))
    fig_bar_status.add_trace(go.Bar(
        x=[max(alert_threshold - 35, 0)], y=["Status"], orientation="h",
        name=f"Watch (35–{alert_threshold-1}%)", marker_color="#f59e0b"
    ))
    fig_bar_status.add_trace(go.Bar(
        x=[max(100 - alert_threshold, 0)], y=["Status"], orientation="h",
        name=f"Critical (≥{alert_threshold}%)", marker_color="#ef4444"
    ))
    fig_bar_status.add_trace(go.Scatter(
        x=[risk_prob], y=["Status"], mode="markers+text",
        marker=dict(size=16, color="white", line=dict(color="black", width=2)),
        text=[f"{risk_prob:.0f}%"], textposition="top center",
        name="Current Risk", showlegend=False
    ))
    fig_bar_status.update_layout(
        barmode="stack", xaxis=dict(range=[0, 100], title="Risk (%)"),
        height=150, margin=dict(l=10, r=10, t=25, b=35)
    )
    st.plotly_chart(fig_bar_status, use_container_width=True)

    # 2. Bar chart of the last 10 weeks (model probabilities)
    recent_df = valid_latest.tail(10).copy()
    if len(recent_df) > 0:
        recent_probs = model.predict_proba(recent_df[features])[:, 1] * 100
        bar_colors = [
            "#ef4444" if p >= alert_threshold else ("#f59e0b" if p >= 35 else "#22c55e")
            for p in recent_probs
        ]
        fig_trend = go.Figure(go.Bar(
            x=recent_df["year_week"], y=recent_probs,
            marker_color=bar_colors,
            text=[f"{p:.0f}%" for p in recent_probs], textposition="outside"
        ))
        fig_trend.add_hline(
            y=alert_threshold, line_dash="dash", line_color="#ef4444",
            annotation_text=f"Limit {alert_threshold}%", annotation_position="top left"
        )
        fig_trend.update_layout(
            yaxis=dict(range=[0, 110], title="Risk (%)"),
            xaxis_title="Week", height=230, margin=dict(l=10, r=10, t=15, b=30)
        )
        st.plotly_chart(fig_trend, use_container_width=True)

row2_col1, row2_col2 = st.columns(2)

# GRAPH 2: Diagnostic — Correlation Heatmap (All 3 Datasets)
with row2_col1:
    st.subheader("2️⃣ Diagnostic: Correlation Heatmap (All 3 Datasets)")
    diag_cols = [
        'log_cases', 'log_cases_lag1', 'precip_lag2',
        'temp_lag2', 'humidity_lag2', 'unvax_share', 'cluster_share'
    ]
    corr_matrix = filtered_df[diag_cols].corr().round(2)
    fig2 = px.imshow(
        corr_matrix, text_auto=True, aspect="auto",
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1
    )
    fig2.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig2, use_container_width=True)

# GRAPH 3: Diagnostic — Lagged Climate vs Log Cases OLS Scatter (NumPy trendline)
with row2_col2:
    st.subheader("3️⃣ Diagnostic: 2-Week Lagged Climate vs. Log(Cases)")
    scatter_df = filtered_df.dropna(subset=[climate_var, 'log_cases', 'unvax_share']).copy()

    fig3 = px.scatter(
        scatter_df,
        x=climate_var,
        y='log_cases',
        color='unvax_share',
        color_continuous_scale='Viridis',
        labels={
            climate_var: climate_var.replace('_lag2', ' (2-Week Lag)'),
            'log_cases': 'Log(Weekly Cases + 1)',
            'unvax_share': 'Unvax Share'
        }
    )

    if len(scatter_df) >= 2:
        x_vals = scatter_df[climate_var].to_numpy()
        y_vals = scatter_df['log_cases'].to_numpy()
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        y_line = slope * x_line + intercept

        fig3.add_trace(go.Scatter(
            x=x_line,
            y=y_line,
            mode='lines',
            name=f'OLS Fit (slope={slope:.2f})',
            line=dict(color='#ef4444', width=2.5, dash='dash')
        ))

    fig3.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig3, use_container_width=True)

# ==============================================================================
# 5. PRESCRIPTIVE ANALYTICS: AUTOMATED ACTION PROTOCOL BANNER
# ==============================================================================
st.markdown("---")
st.subheader("🚨 Prescriptive Analytics: Automated Decision Support")

if risk_prob >= alert_threshold:
    st.error(f"**CRITICAL ALERT ({risk_prob:.1f}% Risk ≥ {alert_threshold}% Threshold)** — High probability of a COVID-19 surge next week in Johor.")
    st.markdown("""
    **Recommended Action Protocols:**
    * **Hospital Capacity:** Activate surge bed allocation protocols and alert district public health units in Johor.
    * **Targeted Intervention:** Prioritize booster & unvaccinated outreach (`unvax_share` monitoring) in active cluster areas.
    * **Indoor Air & Environmental Monitoring:** Inspect weather-driven indoor crowding trends following recent temperature/rainfall shifts.
    """)
elif risk_prob >= 35:
    st.warning(f"**MODERATE WATCH ({risk_prob:.1f}% Risk)** — Elevated case activity detected near the 8-week adaptive threshold.")
    st.markdown("""
    **Recommended Action Protocols:**
    * Increase weekly surveillance reporting frequency from district health clinics.
    * Prepare contingency ICU/isolation bed staffing rosters.
    """)
else:
    st.success(f"**NORMAL STATUS ({risk_prob:.1f}% Risk)** — Weekly cases are forecasted to remain below the adaptive epidemic threshold.")
    st.markdown("""
    **Recommended Action Protocols:**
    * Maintain routine epidemiological surveillance and standard vaccination reminders.
    """)
