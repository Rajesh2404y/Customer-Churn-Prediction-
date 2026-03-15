import streamlit as st
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.inference.predict import predict, load_artifacts

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def get_artifacts():
    return load_artifacts()

_, _, threshold, _ = get_artifacts()

st.title("Customer Churn Predictor")
st.markdown("Predict whether a customer will leave the service and get retention recommendations.")
st.divider()

# ── Sidebar Inputs ────────────────────────────────────────────────────────────
st.sidebar.header("Customer Details")
tenure          = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 0.0, 200.0, 65.0, step=0.5)
total_charges   = st.sidebar.number_input(
    "Total Charges ($)", min_value=0.0, max_value=10000.0,
    value=float(round(monthly_charges * max(tenure, 1), 2))
)

st.sidebar.subheader("Service Details")
contract         = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment_method   = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])

st.sidebar.subheader("Account Details")
paperless_billing = st.sidebar.radio("Paperless Billing", ["Yes", "No"])
senior_citizen    = st.sidebar.radio("Senior Citizen", ["Yes", "No"])

# ── Layout ────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Customer Summary")
    for key, val in {
        "Tenure": "{} months".format(tenure),
        "Monthly Charges": "${:.2f}".format(monthly_charges),
        "Total Charges": "${:.2f}".format(total_charges),
        "Contract": contract,
        "Internet Service": internet_service,
        "Payment Method": payment_method,
        "Paperless Billing": paperless_billing,
        "Senior Citizen": senior_citizen,
    }.items():
        st.markdown("**{}:** {}".format(key, val))

with col2:
    st.subheader("Churn Prediction")

    if st.button("Predict Churn Risk", type="primary", use_container_width=True):
        result = predict(
            tenure, monthly_charges, total_charges, senior_citizen,
            contract, internet_service, payment_method, paperless_billing
        )

        prob       = result["churn_probability"]
        churn_flag = result["churn_prediction"]
        risk       = result["risk_level"]
        prob_pct   = prob * 100

        risk_color = {"High": "red", "Medium": "orange", "Low": "green"}[risk]
        risk_icon  = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}[risk]

        st.metric("Churn Probability", "{:.1f}%".format(prob_pct))
        st.markdown(
            "<h3 style='color:{}'>{} {} RISK</h3>".format(risk_color, risk_icon, risk.upper()),
            unsafe_allow_html=True
        )
        st.progress(int(prob_pct))
        st.divider()

        if churn_flag:
            st.error("This customer is likely to churn.")
        else:
            st.success("This customer is likely to stay.")

        st.subheader("Retention Recommendations")
        recs = []
        if contract == "Month-to-month":
            recs.append("Offer a discounted annual or two-year contract.")
        if monthly_charges > 70:
            recs.append("Provide a loyalty discount or bundle offer.")
        if tenure < 12:
            recs.append("Assign a dedicated onboarding support agent.")
        if internet_service == "Fiber optic" and churn_flag:
            recs.append("Check for service quality issues with Fiber optic plan.")
        if payment_method == "Electronic check":
            recs.append("Encourage auto-pay setup for convenience.")
        if not recs:
            recs.append("Customer appears satisfied. Maintain current service quality.")
        for rec in recs:
            st.markdown("- " + rec)
    else:
        st.info("Fill in customer details on the left and click **Predict Churn Risk**.")
