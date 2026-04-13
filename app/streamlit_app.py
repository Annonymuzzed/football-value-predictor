import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Football Player Value Predictor",
    page_icon="⚽",
    layout="wide"
)

# ── Load models & data ───────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(base)
    rf      = joblib.load(os.path.join(root, 'models', 'rf_model.pkl'))
    xgb     = joblib.load(os.path.join(root, 'models', 'xgb_model.pkl'))
    scaler  = joblib.load(os.path.join(root, 'models', 'scaler.pkl'))
    return rf, xgb, scaler

@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(base)
    df = pd.read_csv(os.path.join(root, 'data', 'processed', '03_model_ready.csv'))
    return df

rf_model, xgb_model, scaler = load_models()
df = load_data()

FEATURES = [
    'age', 'age_squared', 'age_from_peak', 'is_prime_age',
    'total_appearances', 'total_goals', 'total_assists',
    'total_yellows', 'total_reds',
    'goals_per90', 'assists_per90', 'goal_contributions_per90',
    'total_goal_contributions', 'league_prestige',
    'pos_Defender', 'pos_Forward', 'pos_Goalkeeper', 'pos_Midfielder'
]

LEAGUE_MAP = {
    'Premier League (England)': 5,
    'La Liga (Spain)': 4,
    'Serie A (Italy)': 3,
    'Bundesliga (Germany)': 2,
    'Ligue 1 (France)': 1
}

# ── Header ───────────────────────────────────────────────────
st.title("⚽ Football Player Market Value Predictor")
st.markdown(
    "Predict a player's market value using machine learning trained on "
    "Transfermarkt data from the **Top 5 European Leagues (2015–2024)**."
)
st.divider()

# ── Tabs ─────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Predict a Player", "📊 Explore the Data", "🧠 Model Insights"])

# ═══════════════════════════════════════════════════════
# TAB 1 — Predict
# ═══════════════════════════════════════════════════════
with tab1:
    st.subheader("Enter Player Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Player Profile**")
        age = st.slider("Age", min_value=16, max_value=40, value=24)
        position = st.selectbox("Position", ["Forward", "Midfielder", "Defender", "Goalkeeper"])
        league = st.selectbox("League", list(LEAGUE_MAP.keys()))
    
    with col2:
        st.markdown("**Career Statistics**")
        appearances = st.number_input("Total Appearances", min_value=0, max_value=700, value=100)
        goals       = st.number_input("Total Goals",       min_value=0, max_value=400, value=20)
        assists     = st.number_input("Total Assists",     min_value=0, max_value=400, value=15)
    
    with col3:
        st.markdown("**Disciplinary & Minutes**")
        minutes  = st.number_input("Total Minutes Played", min_value=1, max_value=60000, value=8000)
        yellows  = st.number_input("Yellow Cards", min_value=0, max_value=200, value=10)
        reds     = st.number_input("Red Cards",    min_value=0, max_value=50,  value=1)

    st.divider()

    if st.button("🔮 Predict Market Value", type="primary", use_container_width=True):
        
        # Build feature vector
        goals_p90   = round(goals   / minutes * 90, 4) if minutes > 0 else 0
        assists_p90 = round(assists / minutes * 90, 4) if minutes > 0 else 0
        gc_p90      = goals_p90 + assists_p90
        total_gc    = goals + assists
        age_sq      = age ** 2
        age_peak    = abs(age - 26.5)
        is_prime    = 1 if 24 <= age <= 28 else 0
        prestige    = LEAGUE_MAP[league]

        input_dict = {
            'age': age, 'age_squared': age_sq,
            'age_from_peak': age_peak, 'is_prime_age': is_prime,
            'total_appearances': appearances, 'total_goals': goals,
            'total_assists': assists, 'total_yellows': yellows,
            'total_reds': reds, 'goals_per90': goals_p90,
            'assists_per90': assists_p90,
            'goal_contributions_per90': gc_p90,
            'total_goal_contributions': total_gc,
            'league_prestige': prestige,
            'pos_Defender':   1 if position == 'Defender'   else 0,
            'pos_Forward':    1 if position == 'Forward'    else 0,
            'pos_Goalkeeper': 1 if position == 'Goalkeeper' else 0,
            'pos_Midfielder': 1 if position == 'Midfielder' else 0,
        }
        
        input_df = pd.DataFrame([input_dict])[FEATURES]
        
        # Predictions from both models
        pred_rf  = np.expm1(rf_model.predict(input_df)[0])
        pred_xgb = np.expm1(xgb_model.predict(input_df)[0])
        ensemble = (pred_rf + pred_xgb) / 2

        # Display results
        r1, r2, r3 = st.columns(3)
        r1.metric("🌲 Random Forest",   f"€{pred_rf/1e6:.2f}M")
        r2.metric("⚡ XGBoost (Tuned)", f"€{pred_xgb/1e6:.2f}M")
        r3.metric("🎯 Ensemble Average", f"€{ensemble/1e6:.2f}M", 
                  help="Average of both models")

        st.success(f"**Predicted Market Value: €{ensemble/1e6:.2f} million**")

        # SHAP waterfall for this prediction
        with st.expander("🔍 Why this value? (SHAP Explanation)"):
            try:
                explainer   = shap.TreeExplainer(xgb_model)
                shap_values = explainer.shap_values(input_df)
                
                fig, ax = plt.subplots(figsize=(9, 5))
                shap_df = pd.DataFrame({
                    'Feature':    FEATURES,
                    'SHAP Value': shap_values[0]
                }).sort_values('SHAP Value', key=abs, ascending=True).tail(10)
                
                colors = ['#e74c3c' if v > 0 else '#3498db' 
                          for v in shap_df['SHAP Value']]
                ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
                ax.axvline(0, color='black', linewidth=0.8)
                ax.set_xlabel('SHAP Value (impact on predicted log value)')
                ax.set_title('Top 10 Feature Contributions for This Player')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                st.caption("🔴 Red = increases value | 🔵 Blue = decreases value")
            except Exception as e:
                st.warning(f"SHAP explanation unavailable: {e}")

# ═══════════════════════════════════════════════════════
# TAB 2 — Explore Data
# ═══════════════════════════════════════════════════════
with tab2:
    st.subheader("📊 Dataset Explorer")
    
    col1, col2 = st.columns(2)
    with col1:
        pos_filter = st.multiselect(
            "Filter by Position",
            options=['Forward','Midfielder','Defender','Goalkeeper'],
            default=['Forward','Midfielder','Defender','Goalkeeper']
        )
    with col2:
        league_filter = st.multiselect(
            "Filter by League",
            options=['GB1','ES1','IT1','L1','FR1'],
            default=['GB1','ES1','IT1','L1','FR1']
        )
    
    filtered = df[
        df['position_group'].isin(pos_filter) &
        df['domestic_competition_id'].isin(league_filter)
    ].copy()
    
    filtered['market_value_M'] = (filtered['market_value_in_eur'] / 1e6).round(2)
    
    st.markdown(f"**{len(filtered):,} players** match your filters")
    
    display_cols = ['name', 'position_group', 'domestic_competition_id',
                    'market_value_M', 'total_appearances', 
                    'total_goals', 'total_assists']
    
    st.dataframe(
        filtered[display_cols]
        .sort_values('market_value_M', ascending=False)
        .rename(columns={
            'name': 'Player', 'position_group': 'Position',
            'domestic_competition_id': 'League',
            'market_value_M': 'Value (€M)',
            'total_appearances': 'Apps',
            'total_goals': 'Goals', 'total_assists': 'Assists'
        })
        .reset_index(drop=True),
        use_container_width=True,
        height=400
    )

    # Value by position chart
    st.markdown("#### Market Value Distribution by Position")
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    pos_data = [
        filtered[filtered['position_group'] == p]['market_value_in_eur'].dropna() / 1e6
        for p in ['Forward','Midfielder','Defender','Goalkeeper']
    ]
    ax2.boxplot(pos_data, labels=['Forward','Midfielder','Defender','Goalkeeper'],
                patch_artist=True,
                boxprops=dict(facecolor='steelblue', alpha=0.6))
    ax2.set_ylabel('Market Value (€M)')
    ax2.set_title('Value Distribution by Position')
    ax2.set_ylim(0, 50)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

# ═══════════════════════════════════════════════════════
# TAB 3 — Model Insights
# ═══════════════════════════════════════════════════════
with tab3:
    st.subheader("🧠 Model Performance Summary")

    metrics_data = {
        'Model':  ['Ridge Regression', 'XGBoost (default)', 
                   'XGBoost (tuned)', 'Random Forest'],
        'R²':     [0.5009, 0.7247, 0.7458, 0.7536],
        'RMSE':   [1.2881, 0.9567, 0.9193, 0.9050],
        'MAE (€M)': [8.91,  3.18,   2.97,   3.07]
    }
    metrics_df = pd.DataFrame(metrics_data)
    
    st.dataframe(
        metrics_df.style.highlight_max(subset=['R²'], color='#d4edda')
                        .highlight_min(subset=['RMSE','MAE (€M)'], color='#d4edda')
                        .format({'R²': '{:.4f}', 'RMSE': '{:.4f}', 'MAE (€M)': '{:.2f}'}),
        use_container_width=True
    )

    st.markdown("""
    #### Key Findings
    - 🌲 **Random Forest** achieves the highest R² (0.7536) and lowest RMSE (0.9050)  
    - ⚡ **XGBoost (tuned)** achieves the lowest MAE in € (€2.97M) — marginally better for real-world error  
    - 📉 **Ridge Regression** (linear) R²=0.50 confirms player valuation is a **non-linear problem**  
    - 🎯 Tuning XGBoost improved R² from 0.7247 → 0.7458 (+2.9pp)

    #### Top Predictors (SHAP Analysis)
    | Feature | Importance | Direction |
    |---|---|---|
    | Age | Highest | Younger = higher value |
    | Total Appearances | 2nd | More games = higher value |
    | Total Goal Contributions | 3rd | Goals + assists combined |
    | League Prestige | 4th | Premier League adds value |
    """)

    st.info(
        "**Model selected**: Random Forest — highest overall R² and RMSE on unseen test data. "
        "XGBoost retained for SHAP explanations due to native TreeExplainer support."
    )