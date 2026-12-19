import os
import joblib
import pandas as pd
import streamlit as st
import re

# Page configuration
st.set_page_config(
    page_title="PUBG Cheater Detector",
    page_icon="🤖",
    layout="wide"
)

# Load saved model, feature column order, and config
@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join("Models", "best_cheater_model.pkl"))
    feature_cols = joblib.load(os.path.join("Models", "feature_columns.pkl"))
    config = joblib.load(os.path.join("Models", "model_config.pkl"))
    return model, feature_cols, config


def compute_engineered_features(raw_dict: dict) -> pd.DataFrame:
    """Compute the exact same engineered features used during training."""
    df_fe = pd.DataFrame([raw_dict])
    eps = 1e-5

    # 1. Aimbot & Accuracy
    df_fe["missed_shots"] = (df_fe["is_shot_sum"] - df_fe["is_hit_sum"]).clip(lower=0)
    df_fe["aim_efficiency"] = df_fe["accuracy_rate"] / (df_fe["angle_error_mean"] + eps)
    df_fe["angle_error_diff"] = df_fe["angle_error_max"] - df_fe["angle_error_mean"]
    df_fe["angle_spike_ratio"] = df_fe["angle_error_max"] / (df_fe["angle_error_mean"] + eps)

    # 2. Speed Hack
    df_fe["speed_diff"] = df_fe["speed_max"] - df_fe["speed_mean"]
    df_fe["speed_ratio"] = df_fe["speed_max"] / (df_fe["speed_mean"] + eps)
    df_fe["hit_while_fast"] = df_fe["is_hit_sum"] * df_fe["speed_mean"]

    # 3. Infinite Health
    df_fe["damage_to_health_ratio"] = df_fe["is_received_damage_sum"] / (df_fe["health_mean"] + eps)

    # 4. Infinite Ammo
    df_fe["ammo_drop"] = (df_fe["ammo_max"] - df_fe["ammo_left_min"]).clip(lower=0)

    # 5. Combat Engagement
    df_fe["combat_activity"] = df_fe["is_shot_sum"] + df_fe["is_received_damage_sum"]
    df_fe["aggression_index"] = df_fe["is_shot_sum"] * df_fe["speed_mean"]

    return df_fe


model, feature_columns, config = load_artifacts()

# Header
st.title("🤖 PUBG Cheater Detection System")
st.caption(
    f"Model: **{config['model_name']}** | "
    f"Test Accuracy: **{config['test_accuracy_050']*100:.2f}%** | "
    f"ROC-AUC: **{config['test_roc_auc']:.4f}**"
)

# Preset samples for quick testing
LEGIT_PRESET = {
    "angle_error_mean": 0.0052, "angle_error_max": 0.0066,
    "speed_mean": 0.0361, "speed_max": 0.0316,
    "is_shot_sum": 0.2000, "is_hit_sum": 0.2000,
    "is_received_damage_sum": 0.1250, "health_mean": 0.8250,
    "ammo_left_min": 0.1250, "ammo_max": 0.3125,
    "accuracy_rate": 1.0000, "infinite_ammo_ratio": 0.0500,
}

CHEATER_PRESET = {
    "angle_error_mean": 0.8038, "angle_error_max": 0.9832,
    "speed_mean": 0.4233, "speed_max": 0.2024,
    "is_shot_sum": 0.1000, "is_hit_sum": 0.1500,
    "is_received_damage_sum": 0.1250, "health_mean": 1.0000,
    "ammo_left_min": 1.0000, "ammo_max": 1.0000,
    "accuracy_rate": 1.0000, "infinite_ammo_ratio": 0.1000,
}

if "inputs" not in st.session_state:
    st.session_state.inputs = LEGIT_PRESET.copy()

# Sidebar: Presets & Decision Threshold
st.sidebar.header("⚙️ Controls")
if st.sidebar.button("Load Legitimate Player Sample", use_container_width=True):
    st.session_state.inputs = LEGIT_PRESET.copy()
    st.rerun()

if st.sidebar.button("Load Cheater Sample", use_container_width=True):
    st.session_state.inputs = CHEATER_PRESET.copy()
    st.rerun()

st.sidebar.divider()
threshold = st.sidebar.slider(
    "Decision Threshold (Cheat Probability)",
    min_value=0.10,
    max_value=0.95,
    value=float(config["default_threshold"]),
    step=0.05,
    help="Higher threshold reduces false bans on clean players."
)

# Main input form (normalized 0.0 - 1.0 telemetry)
st.subheader("Player Match Telemetry (Normalized 0.0 – 1.0)")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Aim & Accuracy**")
    angle_error_mean = st.number_input("angle_error_mean", 0.0, 1.0, float(st.session_state.inputs["angle_error_mean"]), format="%.4f")
    angle_error_max = st.number_input("angle_error_max", 0.0, 1.0, float(st.session_state.inputs["angle_error_max"]), format="%.4f")
    accuracy_rate = st.number_input("accuracy_rate", 0.0, 1.0, float(st.session_state.inputs["accuracy_rate"]), format="%.4f")
    is_shot_sum = st.number_input("is_shot_sum", 0.0, 1.0, float(st.session_state.inputs["is_shot_sum"]), format="%.4f")

with col2:
    st.markdown("**Hits & Movement**")
    is_hit_sum = st.number_input("is_hit_sum", 0.0, 1.0, float(st.session_state.inputs["is_hit_sum"]), format="%.4f")
    speed_mean = st.number_input("speed_mean", 0.0, 1.0, float(st.session_state.inputs["speed_mean"]), format="%.4f")
    speed_max = st.number_input("speed_max", 0.0, 1.0, float(st.session_state.inputs["speed_max"]), format="%.4f")
    health_mean = st.number_input("health_mean", 0.0, 1.0, float(st.session_state.inputs["health_mean"]), format="%.4f")

with col3:
    st.markdown("**Damage & Ammo**")
    is_received_damage_sum = st.number_input("is_received_damage_sum", 0.0, 1.0, float(st.session_state.inputs["is_received_damage_sum"]), format="%.4f")
    ammo_left_min = st.number_input("ammo_left_min", 0.0, 1.0, float(st.session_state.inputs["ammo_left_min"]), format="%.4f")
    ammo_max = st.number_input("ammo_max", 0.0, 1.0, float(st.session_state.inputs["ammo_max"]), format="%.4f")
    infinite_ammo_ratio = st.number_input("infinite_ammo_ratio", 0.0, 1.0, float(st.session_state.inputs["infinite_ammo_ratio"]), format="%.4f")

# Prediction button
if st.button("🔍 Predict Player Status", type="primary", use_container_width=True):
    raw_input = {
        "angle_error_mean": angle_error_mean,
        "angle_error_max": angle_error_max,
        "speed_mean": speed_mean,
        "speed_max": speed_max,
        "is_shot_sum": is_shot_sum,
        "is_hit_sum": is_hit_sum,
        "is_received_damage_sum": is_received_damage_sum,
        "health_mean": health_mean,
        "ammo_left_min": ammo_left_min,
        "ammo_max": ammo_max,
        "accuracy_rate": accuracy_rate,
        "infinite_ammo_ratio": infinite_ammo_ratio,
    }

    # Engineer features and align column order with training data
    engineered_df = compute_engineered_features(raw_input)
    model_input = engineered_df[feature_columns]

    cheat_prob = float(model.predict_proba(model_input)[0, 1])
    is_cheater = cheat_prob >= threshold

    st.divider()
    res_col1, res_col2 = st.columns([2, 1])
    with res_col1:
        if is_cheater:
            st.error(f"🚨 **CHEATER DETECTED (Label = 1)** — Probability: **{cheat_prob*100:.2f}%** (Threshold: {threshold:.2f})")
        else:
            st.success(f"✅ **LEGITIMATE PLAYER (Label = 0)** — Cheat Probability: **{cheat_prob*100:.2f}%** (Threshold: {threshold:.2f})")

    with res_col2:
        st.metric("Cheat Probability", f"{cheat_prob*100:.2f}%", delta=f"Threshold {threshold*100:.0f}%")

    with st.expander("View Computed Engineered Features (23 Total Features)"):
        st.dataframe(model_input, use_container_width=True)
st.divider()
st.subheader("📋 Quick Test: Paste a Row from test.csv / Excel")
pasted_row = st.text_area(
    "Paste a row copied from Excel or CSV (23 features, or 24 values including es_trampa_max):",
    placeholder="Example: 0.0052\t0.0066\t0.0361\t...",
    height=80
)

if st.button("⚡ Predict Pasted Row", use_container_width=True):
    if not pasted_row.strip():
        st.warning("Please paste a row first.")
    else:
        try:
            # Split by tab (Excel), comma (CSV), or whitespace
            tokens = [t for t in re.split(r"[\t,\s]+", pasted_row.strip()) if t]
            values = [float(x) for x in tokens]

            if len(values) not in (23, 24):
                st.error(f"Expected 23 or 24 numeric values, but got {len(values)}.")
            else:
                features_only = values[:23]
                actual_label = int(values[23]) if len(values) == 24 else None

                row_df = pd.DataFrame([features_only], columns=feature_columns)
                cheat_prob = float(model.predict_proba(row_df)[0, 1])
                is_cheater = cheat_prob >= threshold

                if is_cheater:
                    st.error(f"🚨 **Predicted: CHEATER (1)** — Probability: **{cheat_prob*100:.2f}%** (Threshold: {threshold:.2f})")
                else:
                    st.success(f"✅ **Predicted: LEGITIMATE (0)** — Cheat Probability: **{cheat_prob*100:.2f}%** (Threshold: {threshold:.2f})")

                if actual_label is not None:
                    actual_text = "CHEATER (1)" if actual_label == 1 else "LEGITIMATE (0)"
                    match_icon = "✅ Match!" if int(is_cheater) == actual_label else "❌ Mismatch"
                    st.info(f"**Actual Label in test.csv:** {actual_text} — {match_icon}")

        except ValueError:
            st.error("Invalid input: make sure the pasted row contains only numbers (do not copy the header row).")