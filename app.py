import pathlib
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# Page config
st.set_page_config(
    page_title="Hotel Cancellation Risk",
    page_icon="🏨",
    layout="wide",
)

# Constants
MODEL_PATH = pathlib.Path(__file__).resolve().parent / "model" / "xgb_model.joblib"

# Numeric features: quantitative booking and guest characteristics
NUM_COLS = [
    "lead_time", "arrival_date_year", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
    "total_stay", "has_prior_cancellation", "commitment_score",  # Derived features added by derive_features()
]
# Categorical features: hotel type, timing, meal plan, market info
CAT_COLS = [
    "hotel", "arrival_date_month", "meal", "market_segment",
    "distribution_channel", "reserved_room_type", "customer_type",
]

# Complete feature set in exact order required by the model
FEATURE_COLS = NUM_COLS + CAT_COLS

# Cancellation probability thresholds for risk tiers (controls intervention recommendations)
TIER_THRESHOLDS = {
    "critical": 0.75,  # >= 75% → request deposit
    "high":     0.50,  # 50-75% → pre-stay engagement
    "medium":   0.30,  # 30-50% → overbook buffer
    # < 30% → low risk, monitor only
}

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


# Model loading from model/
# if not available, will prompt user to train the model first
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    """
    Load the artifact dict saved by main.py.
    Cached so model is loaded only once per session.
    """
    if not MODEL_PATH.exists():
        st.error(
            f"**Model not found at `{MODEL_PATH}`.**\n\n"
            "Run `python -m src.main` first to train and save the model."
        )
        st.stop()
    # Returns dict with keys: 'model' (Pipeline)
    return joblib.load(MODEL_PATH)


# Build SHAP explainer once and cache it (expensive to rebuild)
@st.cache_resource
def _build_explainer(_pipeline):
    """Cache a TreeExplainer for the underlying XGBoost estimator.
    Extracts the model from the sklearn Pipeline and builds the explainer.
    Cached to avoid recomputation on every prediction.
    """
    return shap.TreeExplainer(_pipeline.named_steps["model"])


def derive_features(row: dict) -> dict:
    """Compute derived features from raw user inputs.
    """
    # Aggregate stay nights into total length (stronger signal)
    row["total_stay"] = row["stays_in_week_nights"] + row["stays_in_weekend_nights"]
    # Flag for repeat cancellers (binary is stronger than raw count)
    row["has_prior_cancellation"] = int(row["previous_cancellations"] > 0)
    # Commitment proxy: add-on requests indicate lower cancellation likelihood
    row["commitment_score"] = (row["total_of_special_requests"] + row["required_car_parking_spaces"])
    return row


def get_tier(prob: float) -> tuple[str, str]:
    """Map cancellation probability to intervention tier and emoji.
    Returns: (tier_description, emoji_icon)
    """
    if prob >= TIER_THRESHOLDS["critical"]:
        return "Critical: Request deposit", "🔴"
    elif prob >= TIER_THRESHOLDS["high"]:
        return "High: Pre-stay engagement", "🟠"
    elif prob >= TIER_THRESHOLDS["medium"]:
        return "Medium: Add to overbook buffer", "🟡"
    else:
        return "Low: Monitor only", "🟢"


# UI
st.title("🏨 Hotel Booking Cancellation Risk")
st.markdown(
    "Enter booking details below to get a **real-time cancellation probability** "
    "and recommended intervention tier."
)

artifact = load_model()

# Sidebar: booking form
with st.sidebar:
    st.header("Booking Details")

    hotel = st.selectbox("Hotel type", ["City Hotel", "Resort Hotel"])
    arrival_month = st.selectbox("Arrival month", MONTHS, index=6)
    arrival_year = st.selectbox("Arrival year", [2024, 2025, 2026], index=1)
    lead_time = st.slider("Lead time (days)", 0, 500, 60)

    st.divider()

    col_wkd, col_wkn = st.columns(2)
    with col_wkd:
        weekend_nights = st.number_input("Weekend nights", 0, 10, 1)
    with col_wkn:
        week_nights = st.number_input("Week nights", 0, 20, 3)

    st.divider()

    col_a, col_c, col_b = st.columns(3)
    with col_a:
        adults = st.number_input("Adults", 1, 10, 2)
    with col_c:
        children = st.number_input("Children", 0, 10, 0)
    with col_b:
        babies = st.number_input("Babies", 0, 5, 0)

    st.divider()

    meal = st.selectbox("Meal plan", ["BB", "HB", "FB", "SC", "Undefined"])
    market_segment = st.selectbox(
        "Market segment",
        ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups",
         "Complementary", "Aviation"],
    )
    distribution_channel = st.selectbox(
        "Distribution channel",
        ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"],
    )
    reserved_room = st.selectbox(
        "Reserved room type",
        ["A", "B", "C", "D", "E", "F", "G", "H", "L"],
    )
    customer_type = st.selectbox(
        "Customer type",
        ["Transient", "Transient-Party", "Contract", "Group"],
    )

    st.divider()

    adr = st.number_input("Average daily rate (€)", 0.0, 1000.0, 100.0, step=5.0)
    parking = st.number_input("Car parking spaces", 0, 5, 0)
    special_requests = st.slider("Special requests", 0, 5, 0)

    st.divider()

    is_repeated = st.checkbox("Returning guest")
    prev_cancellations = st.number_input("Previous cancellations", 0, 20, 0)
    prev_not_canceled = st.number_input("Previous bookings kept", 0, 50, 0)

    predict_btn = st.button("Calculate Risk", use_container_width=True, type="primary")

# Main panel: results

if predict_btn:
    # Collect all raw inputs from form
    raw = {
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_year": arrival_year,
        "arrival_date_month": arrival_month,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights,
        "adults": adults,
        "children": float(children),
        "babies": babies,
        "meal": meal,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": int(is_repeated),
        "previous_cancellations": prev_cancellations,
        "previous_bookings_not_canceled": prev_not_canceled,
        "reserved_room_type": reserved_room,
        "adr": adr,
        "required_car_parking_spaces": parking,
        "total_of_special_requests": special_requests,
        "customer_type": customer_type,
    }

    # Compute derived features (must be done before inference)
    raw = derive_features(raw)
    # Create DataFrame and enforce exact feature order/alignment with training
    input_df = pd.DataFrame([raw])[FEATURE_COLS]
    # Get cancellation probability (class 1 in binary classification)
    prob = float(artifact["model"].predict_proba(input_df)[0, 1])
    tier, emoji = get_tier(prob)

    # Probability display
    st.markdown("---")
    st.metric("Cancellation Probability", f"{prob:.1%}")
    st.progress(prob, text=f"{emoji} {tier}")

    # Recommended action
    st.markdown("---")
    st.subheader("💡 Recommended Action")
    actions = {
        "Critical: Request deposit": (
            "🔴 **Very high risk.** Request a non-refundable deposit "
            "or pre-authorisation. Flag for immediate follow-up."
        ),
        "High: Pre-stay engagement": (
            "🟠 **Elevated risk.** Send a pre-stay engagement message "
            "(upgrade offer, early check-in) and add to overbook buffer."
        ),
        "Medium: Add to overbook buffer": (
            "🟡 **Moderate risk.** Add to overbook buffer and monitor. "
            "A light touch-point (confirmation email) may help."
        ),
        "Low: Monitor only": (
            "🟢 **Low risk.** No action needed, standard workflow applies."
        ),
    }
    st.info(actions[tier])

    # Feature-level explainability using SHAP
    st.markdown("---")
    st.subheader("🔍 Feature Drivers")

    # Extract model components
    pipeline = artifact["model"]
    pre = pipeline.named_steps["preprocessor"]
    explainer = _build_explainer(pipeline)

    # SHAP requires transformed features (same as model training)
    X_transformed = pre.transform(input_df)
    shap_raw = explainer.shap_values(X_transformed)

    # Handle different TreeExplainer output formats (XGBoost vs RandomForest)
    if isinstance(shap_raw, list):
        shap_vals = shap_raw[1][0]  # RandomForest: take positive class [1]
    else:
        shap_vals = shap_raw[0]  # XGBoost: single array for binary classification

    # Clean feature names (remove preprocessing step prefixes like "num__")
    feat_names = [
        n.split("__", 1)[-1] for n in pre.get_feature_names_out()
    ]

    # Select top 12 features by absolute SHAP value magnitude
    shap_series = pd.Series(shap_vals, index=feat_names)
    top_idx = shap_series.abs().nlargest(12).index
    top = shap_series[top_idx].sort_values()

    # Color: red increases cancellation risk, green decreases it
    colours = ["#e74c3c" if v > 0 else "#2ecc71" for v in top.values]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top.index, top.values, color=colours)
    ax.axvline(0, color="#555", linewidth=0.8)
    ax.set_xlabel("SHAP value  (pushes probability ↑ red / ↓ green)")
    ax.set_title("Top 12 features driving this prediction")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Display key booking details for reference
    st.markdown("---")
    st.subheader("📊 Booking Summary")
    summary_cols = st.columns(4)
    # Layout 8 metrics in 4 columns (2 rows)
    items = [
        ("Hotel", hotel),
        ("Arrival", f"{arrival_month} {arrival_year}"),
        ("Lead time", f"{lead_time} days"),
        ("Stay length", f"{weekend_nights + week_nights} nights"),
        ("Guests", f"{adults} adults, {children} children"),
        ("ADR", f"€{adr:.0f}"),
        ("Market", market_segment),
        ("Prev. cancellations", prev_cancellations),
    ]
    for i, (label, val) in enumerate(items):
        with summary_cols[i % 4]:
            st.metric(label, val)

else:
    st.info(
        "Fill in the booking details in the sidebar and click **Calculate Risk** "
        "to see the cancellation probability."
    )

    st.markdown("""
    ### How this works
    This app uses an **XGBoost classifier** trained on the
    [Hotel Booking Demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
    (119,390 bookings from two Portuguese hotels, 2015–2017).

    **Features used:**
    - Booking characteristics: lead time, stay length, arrival month, ADR
    - Guest profile: customer type, market segment, repeat guest status
    - Commitment signals: special requests, parking spaces
    - History: previous cancellations, previous bookings kept

    **Intervention tiers** (based on probability thresholds from the project notebook):

    | Tier | Threshold | Action |
    |------|-----------|--------|
    | 🔴 Critical | ≥ 75% | Request deposit |
    | 🟠 High | 50–75% | Pre-stay engagement |
    | 🟡 Medium | 30–50% | Overbook buffer |
    | 🟢 Low | < 30% | Monitor only |
    """)