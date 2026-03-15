import streamlit as st
import pandas as pd
import joblib

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    artifact = joblib.load("churn_model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return artifact["model"], artifact["scaler"], artifact["threshold"], feature_columns

model, scaler, threshold, feature_columns = load_model()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("Customer Churn Predictor")
st.markdown("Predict whether a customer will leave the service and get retention recommendations.")
st.divider()

# ── Sidebar Inputs ────────────────────────────────────────────────────────────
st.sidebar.header("Customer Details")

tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 0.0, 200.0, 65.0, step=0.5)
total_charges = st.sidebar.number_input(
    "Total Charges ($)", min_value=0.0, max_value=10000.0,
    value=float(round(monthly_charges * max(tenure, 1), 2))
)

st.sidebar.subheader("Service Details")
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment_method = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])

st.sidebar.subheader("Account Details")
paperless_billing = st.sidebar.radio("Paperless Billing", ["Yes", "No"])
senior_citizen = st.sidebar.radio("Senior Citizen", ["Yes", "No"])

# ── Prediction ────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Customer Summary")
    summary = {
        "Tenure": f"{tenure} months",
        "Monthly Charges": f"${monthly_charges:.2f}",
        "Total Charges": f"${total_charges:.2f}",
        "Contract": contract,
        "Internet Service": internet_service,
        "Payment Method": payment_method,
        "Paperless Billing": paperless_billing,
        "Senior Citizen": senior_citizen,
    }
    for key, val in summary.items():
        st.markdown(f"**{key}:** {val}")

with col2:
    st.subheader("Churn Prediction")

    if st.button("Predict Churn Risk", type="primary", use_container_width=True):
        # Build feature vector
        avg_spend = total_charges / max(tenure, 1)
        tenure_group = "New" if tenure <= 12 else ("Medium" if tenure <= 36 else "Loyal")

        raw = {
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
            "AverageSpend": avg_spend,
            "Contract_{}".format(contract): 1,
            "InternetService_{}".format(internet_service): 1,
            "PaymentMethod_{}".format(payment_method): 1,
            "PaperlessBilling_Yes": 1 if paperless_billing == "Yes" else 0,
            "TenureGroup_{}".format(tenure_group): 1,
        }

        input_df = pd.DataFrame([raw]).reindex(columns=feature_columns, fill_value=0)
        if scaler is not None:
            input_arr = scaler.transform(input_df)
            prob = model.predict_proba(input_arr)[0][1]
        else:
            prob = model.predict_proba(input_df)[0][1]
        # use optimal threshold from training
        churn_flag = prob > threshold
        prob_pct = prob * 100

        # Risk level
        if prob >= 0.7:
            risk_label = "HIGH RISK"
            risk_color = "red"
            risk_icon = "🔴"
        elif prob >= 0.4:
            risk_label = "MEDIUM RISK"
            risk_color = "orange"
            risk_icon = "🟡"
        else:
            risk_label = "LOW RISK"
            risk_color = "green"
            risk_icon = "🟢"

        # Display results
        st.metric("Churn Probability", f"{prob_pct:.1f}%")
        st.markdown(
            f"<h3 style='color:{risk_color}'>{risk_icon} {risk_label}</h3>",
            unsafe_allow_html=True
        )
        st.progress(int(prob_pct))

        st.divider()

        # Verdict using optimal threshold
        if churn_flag:
            st.error("This customer is likely to churn.")
        else:
            st.success("This customer is likely to stay.")

        # Retention Recommendations
        st.subheader("Retention Recommendations")
        recommendations = []

        if contract == "Month-to-month":
            recommendations.append("Offer a discounted annual or two-year contract.")
        if monthly_charges > 70:
            recommendations.append("Provide a loyalty discount or bundle offer.")
        if tenure < 12:
            recommendations.append("Assign a dedicated onboarding support agent.")
        if internet_service == "Fiber optic" and churn_flag:
            recommendations.append("Check for service quality issues with Fiber optic plan.")
        if payment_method == "Electronic check":
            recommendations.append("Encourage auto-pay setup for convenience.")
        if not recommendations:
            recommendations.append("Customer appears satisfied. Maintain current service quality.")

        for rec in recommendations:
            st.markdown(f"- {rec}")
    else:
        st.info("Fill in customer details on the left and click **Predict Churn Risk**.")
