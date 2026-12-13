"""A small Streamlit front end for the API.

Start the API first, then:  streamlit run app/ui.py
It talks to the API over HTTP on purpose: the page has no model code in it, so
it proves the deployed service works, not just the local script.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="ChurnGuard", page_icon="📉", layout="wide")

SAMPLES = {
    "New month-to-month customer (high risk)": {
        "gender": "Female", "senior_citizen": 0, "partner": "No", "dependents": "No",
        "tenure": 2, "phone_service": "Yes", "multiple_lines": "No",
        "internet_service": "Fiber optic", "online_security": "No",
        "online_backup": "No", "device_protection": "No", "tech_support": "No",
        "streaming_tv": "Yes", "streaming_movies": "Yes",
        "contract": "Month-to-month", "paperless_billing": "Yes",
        "payment_method": "Electronic check", "monthly_charges": 95.5,
        "total_charges": 191.0,
    },
    "Loyal two-year customer (low risk)": {
        "gender": "Male", "senior_citizen": 0, "partner": "Yes", "dependents": "Yes",
        "tenure": 60, "phone_service": "Yes", "multiple_lines": "Yes",
        "internet_service": "DSL", "online_security": "Yes",
        "online_backup": "Yes", "device_protection": "Yes", "tech_support": "Yes",
        "streaming_tv": "No", "streaming_movies": "No",
        "contract": "Two year", "paperless_billing": "No",
        "payment_method": "Credit card (automatic)", "monthly_charges": 45.0,
        "total_charges": 2700.0,
    },
}


def api_get(path: str):
    return requests.get(f"{API_URL}{path}", timeout=5)


def api_post(path: str, payload: dict):
    return requests.post(f"{API_URL}{path}", json=payload, timeout=10)


st.title("ChurnGuard")
st.caption("Predicts the chance a telecom customer leaves, from three trained models.")

# --- connection check -------------------------------------------------------
try:
    health = api_get("/health").json()
    st.success(f"API connected. Live model: **{health['model']}** "
               f"({', '.join(health['models_loaded'])})")
except Exception:
    st.error(f"Cannot reach the API at {API_URL}. Start it with "
             f"`uvicorn app.server:app` first.")
    st.stop()

info = api_get("/model-info").json()
test = info["metrics"]["test"]

left, right = st.columns([1.15, 1])

with left:
    st.subheader("Customer details")
    sample_name = st.selectbox("Start from a sample, or fill the form",
                               ["Blank form"] + list(SAMPLES))
    seed = SAMPLES.get(sample_name, {})

    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Gender", ["Female", "Male"],
                              index=["Female", "Male"].index(seed.get("gender", "Female")))
        senior = c2.selectbox("Senior citizen", [0, 1],
                              index=[0, 1].index(seed.get("senior_citizen", 0)))
        partner = c3.selectbox("Partner", ["No", "Yes"],
                               index=["No", "Yes"].index(seed.get("partner", "No")))

        c4, c5, c6 = st.columns(3)
        dependents = c4.selectbox("Dependents", ["No", "Yes"],
                                  index=["No", "Yes"].index(seed.get("dependents", "No")))
        tenure = c5.slider("Tenure (months)", 0, 72, int(seed.get("tenure", 12)))
        contract = c6.selectbox("Contract", ["Month-to-month", "One year", "Two year"],
                                index=["Month-to-month", "One year", "Two year"]
                                .index(seed.get("contract", "Month-to-month")))

        c7, c8 = st.columns(2)
        internet = c7.selectbox("Internet service", ["DSL", "Fiber optic", "No"],
                                index=["DSL", "Fiber optic", "No"]
                                .index(seed.get("internet_service", "Fiber optic")))
        payment = c8.selectbox("Payment method",
                               ["Electronic check", "Mailed check",
                                "Bank transfer (automatic)", "Credit card (automatic)"],
                               index=["Electronic check", "Mailed check",
                                      "Bank transfer (automatic)", "Credit card (automatic)"]
                               .index(seed.get("payment_method", "Electronic check")))

        c9, c10 = st.columns(2)
        monthly = c9.number_input("Monthly charges", 0.0, 500.0,
                                  float(seed.get("monthly_charges", 70.0)), step=1.0)
        total = c10.number_input("Total charges", 0.0, 20000.0,
                                 float(seed.get("total_charges",
                                                round(monthly * max(tenure, 1), 2))), step=10.0)

        st.markdown("**Add-ons**")
        c11, c12, c13 = st.columns(3)
        phone = c11.selectbox("Phone service", ["Yes", "No"],
                              index=["Yes", "No"].index(seed.get("phone_service", "Yes")))
        multiple = c12.selectbox("Multiple lines", ["No", "Yes", "No phone service"],
                                 index=["No", "Yes", "No phone service"]
                                 .index(seed.get("multiple_lines", "No")))
        paperless = c13.selectbox("Paperless billing", ["Yes", "No"],
                                  index=["Yes", "No"].index(seed.get("paperless_billing", "Yes")))

        c14, c15, c16 = st.columns(3)
        security = c14.selectbox("Online security", ["No", "Yes", "No internet service"],
                                 index=["No", "Yes", "No internet service"]
                                 .index(seed.get("online_security", "No")))
        support = c15.selectbox("Tech support", ["No", "Yes", "No internet service"],
                                index=["No", "Yes", "No internet service"]
                                .index(seed.get("tech_support", "No")))
        backup = c16.selectbox("Online backup", ["No", "Yes", "No internet service"],
                               index=["No", "Yes", "No internet service"]
                               .index(seed.get("online_backup", "No")))

        c17, c18, c19 = st.columns(3)
        protection = c17.selectbox("Device protection", ["No", "Yes", "No internet service"],
                                   index=["No", "Yes", "No internet service"]
                                   .index(seed.get("device_protection", "No")))
        streaming = c18.selectbox("Streaming TV", ["No", "Yes", "No internet service"],
                                  index=["No", "Yes", "No internet service"]
                                  .index(seed.get("streaming_tv", "No")))
        movies = c19.selectbox("Streaming movies", ["No", "Yes", "No internet service"],
                               index=["No", "Yes", "No internet service"]
                               .index(seed.get("streaming_movies", "No")))

        submitted = st.form_submit_button("Predict churn risk", type="primary",
                                          use_container_width=True)

    payload = {
        "gender": gender, "senior_citizen": int(senior), "partner": partner,
        "dependents": dependents, "tenure": int(tenure),
        "phone_service": phone, "multiple_lines": multiple,
        "internet_service": internet, "online_security": security,
        "online_backup": backup, "device_protection": protection,
        "tech_support": support, "streaming_tv": streaming,
        "streaming_movies": streaming, "contract": contract,
        "paperless_billing": paperless, "payment_method": payment,
        "monthly_charges": float(monthly), "total_charges": float(total),
    }

with right:
    st.subheader("Prediction")
    if submitted:
        response = api_post("/predict", payload)
        if response.status_code != 200:
            st.error(f"API returned {response.status_code}: {response.text}")
        else:
            result = response.json()
            probability = result["churn_probability"]
            st.metric("Churn probability", f"{probability:.1%}")
            st.progress(min(probability, 1.0))
            band = result["risk_band"]
            label = {"high": "High risk", "medium": "Medium risk", "low": "Low risk"}[band]
            message = {
                "high": "Above the decision threshold. Worth a retention call.",
                "medium": "Near the threshold. Watch this account.",
                "low": "Below the decision threshold. No action needed.",
            }[band]
            getattr(st, {"high": "error", "medium": "warning", "low": "success"}[band])(
                f"**{label}.** {message} "
                f"(threshold {result['threshold']:.2f})")

            st.markdown("**All three models**")
            for name, value in result["model_probabilities"].items():
                st.write(f"- {name.replace('_', ' ')}: **{value:.1%}**")
            if result["model_agreement"]:
                st.caption("All three models agree on the decision.")
            else:
                st.caption("The models disagree on the decision. Treat the score as a prompt "
                           "for a human review, not a verdict.")
    else:
        st.info("Fill the form and press Predict churn risk.")

    st.divider()
    st.markdown("**How good is the model?**")
    st.write(
        f"On {test['true_positive'] + test['false_positive'] + test['true_negative'] + test['false_negative']:,} "
        f"customers held out from training, it catches "
        f"**{test['recall']:.0%}** of the customers who leave, and "
        f"**{test['precision']:.0%}** of the customers it flags really do leave. "
        f"ROC AUC {test['roc_auc']:.3f}."
    )
    with st.expander("Top signals the model uses"):
        for row in info["top_features"][:8]:
            st.write(f"- {row['feature']}: {row['share']:.0%} of the model's weight")

st.divider()
st.caption("ChurnGuard demo. Trained on the public IBM Telco Customer Churn dataset. "
           "Nothing here is saved: the API scores the request and returns the number.")
