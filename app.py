import streamlit as st
import requests

API_BASE_URL = st.secrets["API_BASE_URL"].rstrip("/")

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

with st.sidebar:
    st.title("About this project")
    st.write(
        "A telecom customer churn prediction project using customer "
        "demographic, account, service, and billing information."
    )
    st.caption("Dataset: IBM Telco Customer Churn")

    st.subheader("How the model works")
    st.write(
        "A tuned XGBoost classifier estimates each customer's churn "
        "probability from the information entered. A probability at or "
        "above the optimized 62% decision threshold is classified as "
        "likely to churn."
    )
    st.caption(
        "Risk bands: Low < 30%, Medium 30% to < 60%, High ≥ 60%."
    )

    # st.subheader("Model evaluation")
    # st.caption("Reported results for the tuned XGBoost model")
    # st.metric("Accuracy", "78.6%")
    # st.metric("Precision", "58.0%")
    # st.metric("Recall", "69.8%")
    # st.metric("F1 score", "63.3%")
    # st.metric("ROC-AUC", "84.5%")
    # st.metric("PR-AUC", "66.4%")

    st.info(
        "**Estimates only:** :red[Predictions are not guaranteed outcomes "
        "and should support, not replace, informed customer-service decisions.]"
    )


FORM_FIELDS = (
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "tenure",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "contract",
    "paperless_billing",
    "payment_method",
    "monthly_charges",
    "total_charges",
)


def reset_customer_form():
    for field in FORM_FIELDS:
        st.session_state[field] = None


if "customer_form_initialized" not in st.session_state:
    reset_customer_form()
    st.session_state.customer_form_initialized = True


# Custom styling
st.markdown("""
<style>
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 3rem;
    }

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

    .risk-card {
        padding: 18px 22px;
        margin: 12px 0;
        border: 1px solid;
        border-radius: 12px;
    }

    .risk-low {
        color: #166534;
        background-color: #F0FDF4;
        border-color: #86EFAC;
    }

    .risk-medium {
        color: #92400E;
        background-color: #FFFBEB;
        border-color: #FCD34D;
    }

    .risk-high {
        color: #991B1B;
        background-color: #FEF2F2;
        border-color: #FCA5A5;
    }

    .risk-card strong {
        font-size: 1.25rem;
    }

    .probability-labels {
        display: flex;
        justify-content: space-between;
        color: #64748B;
        font-size: 0.8rem;
        margin-top: -0.5rem;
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
            ["Male", "Female"],
            index=None,
            placeholder="Select gender",
            key="gender"
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            index=None,
            placeholder="Select an option",
            format_func=lambda x: "Yes" if x == 1 else "No",
            key="senior_citizen"
        )

    with col2:
        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"],
            index=None,
            placeholder="Select an option",
            key="partner"
        )

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"],
            index=None,
            placeholder="Select an option",
            key="dependents"
        )

    with col3:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=None,
            step=1,
            key="tenure"
        )

    st.divider()

    st.subheader("2. Services Information")

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"],
            index=None,
            placeholder="Select an option",
            key="phone_service"
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"],
            index=None,
            placeholder="Select an option",
            key="multiple_lines"
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"],
            index=None,
            placeholder="Select an option",
            key="internet_service"
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option",
            key="online_security"
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option",
            key="online_backup"
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option",
            key="device_protection"
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option",
            key="tech_support"
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option",
            key="streaming_tv"
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option",
            key="streaming_movies"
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
            ],
            index=None,
            placeholder="Select a contract",
            key="contract"
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"],
            index=None,
            placeholder="Select an option",
            key="paperless_billing"
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ],
            index=None,
            placeholder="Select a payment method",
            key="payment_method"
        )

    with col2:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=None,
            step=1.0,
            key="monthly_charges"
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=None,
            step=10.0,
            key="total_charges"
        )

    st.divider()

    predict_clicked = st.form_submit_button(
        "Predict Churn",
        type="primary",
        use_container_width=True
    )

st.button(
    "Clear / Reset Form",
    type="secondary",
    use_container_width=True,
    on_click=reset_customer_form
)


def get_prediction_from_api(customer_data):
    """
    Send customer information to FastAPI
    and return the churn prediction.
    """

    api_url = f"{API_BASE_URL}/predict"

    try:
        response = requests.post(
            api_url,
            json=customer_data,
            timeout=30
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.ConnectionError:
        raise Exception(
            "Unable to connect to the prediction API. "
            "Please make sure the FastAPI server is running."
        )

    except requests.exceptions.Timeout:
        raise Exception(
            "The prediction API request timed out."
        )

    except requests.exceptions.HTTPError as error:
        raise Exception(
            f"API request failed: {error.response.text}"
        )

    except requests.exceptions.RequestException as error:
        raise Exception(
            f"An unexpected API error occurred: {error}"
        )


# Prediction
if predict_clicked:
    missing_fields = [
        field for field in FORM_FIELDS
        if st.session_state.get(field) is None
    ]

    if missing_fields:
        st.error("Please fill in every field to predict churn.")

    else:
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
            try:
                result = get_prediction_from_api(customer_data)
            except Exception as error:
                st.error(f"Prediction failed: {error}")
                st.stop()

            churn_probability = result["churn_probability"]
            risk_level = result["risk_level"]
            risk_style = risk_level.lower()

            st.divider()
            st.subheader("4. Prediction Results")

            st.markdown(
                f"""
                <div class="risk-card risk-{risk_style}">
                    <strong>{risk_level} risk</strong>
                    <div>
                        {"Likely" if result["prediction"] == 1 else "Unlikely"}
                        to churn based on the configured decision threshold.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"**Churn probability: {churn_probability * 100:.2f}%**"
            )
            st.progress(
                max(0.0, min(1.0, churn_probability)),
                text=f"{churn_probability * 100:.2f}% estimated churn probability"
            )
            st.markdown(
                '<div class="probability-labels">'
                '<span>0% — Lower probability</span>'
                '<span>100% — Higher probability</span>'
                '</div>',
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Decision Threshold",
                    f"{result['threshold']:.0%}"
                )

            with col2:
                st.metric(
                    "Prediction",
                    "Likely to churn" if result["prediction"] == 1
                    else "Unlikely to churn"
                )

            if result["prediction"] == 1:
                st.markdown("### Suggested Retention Actions")
                st.write("- Consider offering a suitable contract plan.")
                st.write("- Review whether the current pricing is competitive.")
                st.write("- Check whether the customer needs technical support.")
                st.write("- Consider a personalized retention offer.")
            else:
                st.markdown("### Suggested Customer Actions")
                st.write("- Continue providing reliable service.")
                st.write("- Monitor customer satisfaction.")
                st.write("- Maintain regular customer engagement.")

            st.caption(
                "This model provides an estimate, not a guaranteed outcome. "
                "Use the result alongside customer context and professional "
                "judgment."
            )
