import streamlit as st

from src.prediction import predict_churn


# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# Custom styling
st.markdown("""
<style>
    .main-title {
        font-size: 36px;
        font-weight: 700;
        color: #2563EB;
    }

    .subtitle {
        font-size: 16px;
        color: #64748B;
    }

    .result-card {
        padding: 20px;
        border-radius: 12px;
        background-color: #F1F5F9;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    '<div class="main-title">Customer Churn Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine learning-powered telecom customer churn analysis</div>',
    unsafe_allow_html=True
)

st.divider()

st.write(
    "Enter customer details below to estimate the probability "
    "that the customer will leave the telecom service."
)


# Customer input form
with st.form("customer_prediction_form"):

    st.subheader("1. Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:
        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

    with col3:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12,
            step=1
        )

    st.divider()

    st.subheader("2. Services Information")

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.subheader("3. Contract and Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col2:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=840.0,
            step=10.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Churn",
        type="primary",
        use_container_width=True
    )


# Prediction
if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    validation_errors = []

    if phone_service == "No" and multiple_lines != "No phone service":
        validation_errors.append(
            "When Phone Service is No, Multiple Lines must be No phone service."
        )

    if internet_service == "No":

        internet_features = {
            "Online Security": online_security,
            "Online Backup": online_backup,
            "Device Protection": device_protection,
            "Tech Support": tech_support,
            "Streaming TV": streaming_tv,
            "Streaming Movies": streaming_movies
        }

        for feature, value in internet_features.items():

            if value != "No internet service":
                validation_errors.append(
                    f"{feature} must be No internet service."
                )

    if internet_service != "No":

        internet_features = [
            online_security,
            online_backup,
            device_protection,
            tech_support,
            streaming_tv,
            streaming_movies
        ]

        if "No internet service" in internet_features:
            validation_errors.append(
                "Internet-related options must match the selected Internet Service."
            )

    if validation_errors:

        for error in validation_errors:
            st.warning(error)

    else:
        # Place your existing prediction code here.
        pass

    try:
        result = predict_churn(customer_data)

        churn_probability = result["churn_probability"]
        risk_level = result["risk_level"]

        st.divider()
        st.subheader("4. Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Risk Level",
                risk_level
            )

        with col3:
            st.metric(
                "Decision Threshold",
                f"{result['threshold']:.2f}"
            )

        st.progress(churn_probability)

        if result["prediction"] == 1:

            st.error(
                "Prediction: Customer is likely to churn."
            )

            st.markdown("### Suggested Retention Actions")

            st.write(
                "- Consider offering a suitable contract plan."
            )

            st.write(
                "- Review whether the current pricing is competitive."
            )

            st.write(
                "- Check whether the customer needs technical support."
            )

            st.write(
                "- Consider a personalized retention offer."
            )

        else:

            st.success(
                "Prediction: Customer is unlikely to churn."
            )

            st.markdown("### Suggested Customer Actions")

            st.write(
                "- Continue providing reliable service."
            )

            st.write(
                "- Monitor customer satisfaction."
            )

            st.write(
                "- Maintain regular customer engagement."
            )

        st.caption(
            "This prediction is a machine learning estimate, "
            "not a guarantee of future customer behavior."
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )
