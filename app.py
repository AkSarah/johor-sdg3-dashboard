import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Johor SDG 3 Outbreak Early Warning", layout="wide")
st.title("🏥 Johor Regional Disease Outbreak & Climate Surveillance (UN SDG 3)")

# Load & prepare data
df = pd.read_csv('johor_master_weekly.csv')
df['week_start'] = pd.to_datetime(df['week_start'])
df['year'] = df['week_start'].dt.year

# Feature Engineering & Threshold
df['log_cases'] = np.log1p(df['cases_new'])
df['log_cases_lag1'] = df['log_cases'].shift(1)
df['log_cases_lag2'] = df['log_cases'].shift(2)
df['growth_1w'] = df['log_cases'] - df['log_cases_lag1']
df['unvax_share'] = df['cases_unvax'] / (df['cases_new'] + 1)
df['cluster_share'] = df['cases_cluster'] / (df['cases_new'] + 1)
for lag in [1, 2]:
    df[f'precip_lag{lag}'] = df['precip_sum'].shift(lag)
    df[f'temp_lag{lag}'] = df['temp_mean'].shift(lag)
    df[f'humidity_lag{lag}'] = df['humidity_mean'].shift(lag)

df['rolling_mean_8w'] = df['cases_new'].rolling(8, min_periods=4).mean()
df['rolling_std_8w'] = df['cases_new'].rolling(8, min_periods=4).std().fillna(0)
df['epidemic_threshold'] = df['rolling_mean_8w'] + 1.0 * df['rolling_std_8w']
df['target_surge'] = ((df['cases_new'].shift(-1) > df['epidemic_threshold']) & (df['cases_new'].shift(-1) >= 20)).astype(int)

features = ['log_cases', 'log_cases_lag1', 'log_cases_lag2', 'growth_1w', 'unvax_share', 'cluster_share',
            'precip_lag1', 'precip_lag2', 'temp_lag1', 'temp_lag2', 'humidity_lag1', 'humidity_lag2']
df_clean = df.dropna(subset=features).reset_index(drop=True)

# Train Random Forest
pipe = Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=200, max_depth=5, class_weight='balanced', random_state=42))])
pipe.fit(df_clean[features].iloc[:-1], df_clean['target_surge'].iloc[:-1])
df_clean['risk_prob'] = pipe.predict_proba(df_clean[features])[:, 1] * 100

# --- SIDEBAR FILTERS ---
st.sidebar.header("Surveillance Controls")
selected_years = st.sidebar.multiselect("Select Year(s)", sorted(df_clean['year'].unique()), default=sorted(df_clean['year'].unique()))
selected_week = st.sidebar.selectbox("Select Target Week for Risk Assessment", df_clean['year_week'].iloc[::-1])
alert_cutoff = st.sidebar.slider("Critical Alert Sensitivity Threshold (%)", 40, 85, 70)

filtered_df = df_clean[df_clean['year'].isin(selected_years)]
row = df_clean[df_clean['year_week'] == selected_week].iloc[0]
risk_val = row['risk_prob']

# --- 1. EXECUTIVE KPI CARDS ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Monitored Region", "Johor (Statewide)")
c2.metric(f"Weekly Cases ({selected_week})", f"{int(row['cases_new']):,}")
c3.metric("Dynamic Warning Limit", f"{row['epidemic_threshold']:.0f} cases")
c4.metric("Next-Week Outbreak Risk", f"{risk_val:.1f}%")

# --- 2. LONGITUDINAL FEVER CHART & RISK GAUGE ---
col_left, col_right = st.columns([2, 1])

with col_left:
    fig_fever = go.Figure()
    fig_fever.add_trace(go.Scatter(x=filtered_df['week_start'], y=filtered_df['cases_new'], name='Observed Weekly Cases', line=dict(color='#1f77b4')))
    fig_fever.add_trace(go.Scatter(x=filtered_df['week_start'], y=filtered_df['epidemic_threshold'], name='Epidemic Threshold (8w Mean + 1 SD)', line=dict(color='#d62728', dash='dash')))
    fig_fever.update_layout(title="Longitudinal Epidemic Fever Chart (Johor)", xaxis_title="Week", yaxis_title="Weekly Cases")
    st.plotly_chart(fig_fever, use_container_width=True)

with col_right:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=risk_val,
        title={'text': f"Surge Risk Gauge ({selected_week})"},
        gauge={'axis': {'range': [0, 100]},
               'bar': {'color': "black"},
               'steps': [
                   {'range': [0, 30], 'color': "#2ecc71"},
                   {'range': [30, alert_cutoff], 'color': "#f1c40f"},
                   {'range': [alert_cutoff, 100], 'color': "#e74c3c"}]}
    ))
    st.plotly_chart(fig_gauge, use_container_width=True)

# --- 3. DIAGNOSTIC & PRESCRIPTIVE PANEL ---
col_diag, col_presc = st.columns([1.3, 1])
with col_diag:
    fig_scatter = px.scatter(filtered_df, x='temp_lag2', y='log_cases', trendline="ols",
                             title="Diagnostic: 2-Week Lagged Temp (°C) vs Log(Cases)",
                             labels={'temp_lag2': '2-Week Lagged Mean Temp (°C)', 'log_cases': 'Log(Weekly Cases + 1)'})
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_presc:
    st.subheader("Prescriptive Decision Protocol (JKNJ)")
    if risk_val >= alert_cutoff:
        st.error(f"🚨 CRITICAL ALERT ({risk_val:.1f}%): Activate Johor Hospital Surge Bed Protocol, deploy mobile testing units to high-cluster districts, and issue public health advisories.")
    elif risk_val >= 30:
        st.warning(f"⚠️ MODERATE WATCH ({risk_val:.1f}%): Place district clinics (Johor Bahru / Batu Pahat) on standby, audit PPE & antiviral inventory, and intensify booster outreach.")
    else:
        st.success(f"✅ NORMAL SURVEILLANCE ({risk_val:.1f}%): Maintain routine weekly epidemiological monitoring and standard clinic staffing.")
