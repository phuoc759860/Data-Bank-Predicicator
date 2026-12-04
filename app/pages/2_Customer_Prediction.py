"""Individual customer prediction page."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.theme import (
    apply_theme,
    configure_page,
    insight_card,
    page_header,
    render_footer,
    section_header,
)
from app.utils.formatting import probability_text
from src.app_utils import (
    load_best_model_bundle,
    load_categorical_options,
    load_numeric_ranges,
    predict_customer,
)

configure_page("Customer Prediction")
apply_theme()

try:
    artifact = load_best_model_bundle()
    categories = load_categorical_options()
    ranges = load_numeric_ranges()
except (RuntimeError, FileNotFoundError, ValueError) as exc:
    st.error("The prediction model could not be loaded.")
    st.exception(exc)
    st.stop()

page_header(
    "Decision support",
    "Score an individual customer",
    "Enter pre-call customer and campaign information. The app applies the saved "
    "Phase 2 preprocessing pipeline and the selected Phase 4 model. Call duration "
    "is intentionally excluded because it is only known after the call.",
    meta=[
        f"{artifact['model_name']} · threshold {float(artifact['threshold']):.2f}",
        "Pre-call fields only · duration excluded",
    ],
)

form_column, result_column = st.columns([1.55, 1], gap="large")

with form_column:
    with st.form("customer_prediction_form", clear_on_submit=False):
        with st.container(border=True):
            section_header(
                "Client profile",
                "Stable customer characteristics available before campaign contact.",
                kicker="01",
            )
            left, right = st.columns(2)
            with left:
                age = st.number_input(
                    "Age",
                    min_value=18,
                    max_value=120,
                    value=40,
                    step=1,
                    help="Client age in years.",
                )
                job = st.selectbox(
                    "Job",
                    categories["job"],
                    index=categories["job"].index("management"),
                )
                marital = st.selectbox(
                    "Marital status",
                    categories["marital"],
                    index=categories["marital"].index("married"),
                )
            with right:
                education = st.selectbox(
                    "Education",
                    categories["education"],
                    index=categories["education"].index("secondary"),
                )
                default = st.selectbox("Credit in default?", ["no", "yes"])
                balance = st.number_input(
                    "Average yearly balance (EUR)",
                    min_value=int(ranges["balance"][0]) - 1000,
                    max_value=int(ranges["balance"][1]) + 1000,
                    value=1500,
                    step=100,
                    help="Average yearly account balance in euros.",
                )

        with st.container(border=True):
            section_header(
                "Contact context",
                "Details from the current campaign and the selected contact window.",
                kicker="02",
            )
            left, right = st.columns(2)
            with left:
                housing = st.selectbox("Housing loan?", ["no", "yes"])
                loan = st.selectbox("Personal loan?", ["no", "yes"])
                contact = st.selectbox("Contact channel", categories["contact"])
            with right:
                month = st.selectbox("Last contact month", categories["month"])
                day = st.number_input(
                    "Last contact day of month",
                    min_value=1,
                    max_value=31,
                    value=15,
                    step=1,
                )
                campaign = st.number_input(
                    "Contacts in current campaign",
                    min_value=1,
                    max_value=63,
                    value=1,
                    step=1,
                    help="Contacts performed during this campaign, including the last contact.",
                )

        with st.container(border=True):
            section_header(
                "Previous engagement",
                "Campaign history is transformed into recency and prior-success signals.",
                kicker="03",
            )
            left, right = st.columns(2)
            with left:
                previous = st.number_input(
                    "Contacts before this campaign",
                    min_value=0,
                    max_value=275,
                    value=0,
                    step=1,
                    help="Contacts performed before this campaign for this client.",
                )
                pdays = st.number_input(
                    "Days since previous contact (-1 = never)",
                    min_value=-1,
                    max_value=871,
                    value=-1,
                    step=1,
                    help="Use -1 when the client was never contacted in a previous campaign.",
                )
            with right:
                poutcome = st.selectbox(
                    "Previous campaign outcome",
                    categories["poutcome"],
                    index=categories["poutcome"].index("unknown"),
                )
                st.caption(
                    "The raw pdays sentinel -1 becomes a 'no previous contact' flag. "
                    "No post-call field is used."
                )

        submitted = st.form_submit_button("Estimate subscription probability")

if submitted:
    record = {
        "age": int(age),
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": int(balance),
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": int(day),
        "month": month,
        "campaign": int(campaign),
        "pdays": int(pdays),
        "previous": int(previous),
        "poutcome": poutcome,
    }
    try:
        st.session_state["customer_prediction"] = predict_customer(record)
    except ValueError as exc:
        st.session_state.pop("customer_prediction", None)
        st.error("The customer record could not be scored.")
        st.error(str(exc))

result = st.session_state.get("customer_prediction")
with result_column:
    if not result:
        insight_card(
            "Ready to score",
            "Complete the pre-call profile and submit the form. The result will "
            "show an estimated probability, the Phase 4 threshold, and a plain-language "
            "decision cue.",
            icon="target",
        )
        section_header("What happens next", "No prediction is produced until you submit.")
        st.markdown(
            "1. Raw fields are validated.\n"
            "2. Phase 2 feature engineering is applied.\n"
            "3. The saved preprocessing pipeline creates 59 model columns.\n"
            "4. The saved Random Forest returns a probability.\n"
            "5. Threshold `0.20` converts the probability into a Yes/No cue."
        )
    else:
        section_header(
            "Model estimate",
            "The probability is a ranking signal, not a certainty.",
            kicker="Result",
        )
        st.metric("Predicted probability", probability_text(result["probability"]))
        st.metric("Decision threshold", f"{result['threshold']:.2f}")

        if result["prediction"] == "Yes":
            st.success("### Likely to subscribe")
            st.write(
                "This customer's estimated probability is at or above the selected "
                "decision threshold. The customer is a candidate for prioritised "
                "outreach, subject to campaign capacity and offer economics."
            )
        else:
            st.warning("### Below the decision threshold")
            st.write(
                "This customer's estimated probability is below the selected "
                "decision threshold. They may still subscribe; the estimate is a "
                "ranking signal, not a certainty."
            )

        st.progress(
            min(1.0, max(0.0, float(result["probability"]))),
            text=f"Estimated probability: {probability_text(result['probability'])}",
        )
        st.caption(
            f"Model used: {artifact['model_name']} | Selected Phase 4 threshold: "
            f"{float(artifact['threshold']):.2f} | Duration excluded."
        )

    insight_card(
        "Important interpretation",
        "The probability is a model estimate based on historical patterns, not a "
        "guarantee. A high-probability customer can decline, and a lower-probability "
        "customer can accept. Use the result to prioritise outreach, not to deny "
        "service or make automated decisions without human review.",
        tone="warning",
    )

with st.expander("How the estimate is produced"):
    st.markdown(
        "The app validates the 15 pre-call fields, reproduces the Phase 2 feature "
        "engineering, and sends the engineered record through the saved "
        "preprocessing pipeline. The resulting 59-column matrix is scored by the "
        "selected Random Forest. The Phase 4 threshold is then applied. "
        "`duration` is absent from every step of this path."
    )

render_footer()
