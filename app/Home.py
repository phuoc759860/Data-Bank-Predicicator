"""Landing page for the Bank Marketing Intelligence application."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.components.theme import (
    apply_theme,
    configure_page,
    insight_card,
    kpi_row,
    page_header,
    render_footer,
    section_header,
    status_grid,
)
from app.utils.formatting import int_text, pct_text
from src.app_utils import (
    check_required_artifacts,
    load_best_model_bundle,
    load_kmeans_bundle,
    load_model_metadata,
    load_raw_data,
    overall_summary,
)

configure_page("Home")
apply_theme()

try:
    check_required_artifacts()
    data = load_raw_data()
    metadata = load_model_metadata()
    best_model = load_best_model_bundle()
    kmeans = load_kmeans_bundle()
except (RuntimeError, FileNotFoundError, ValueError) as exc:
    st.error("The application cannot start with the current artifacts.")
    st.exception(exc)
    st.stop()

summary = overall_summary(data)
test_metrics = metadata.get("test_metrics_at_selected_threshold", {})
threshold = float(best_model["threshold"])
cluster_count = int(kmeans.named_steps["kmeans"].n_clusters)

page_header(
    "Bank Marketing Intelligence System",
    "Turn customer signals into campaign decisions.",
    "A decision-support workspace built on the real UCI Bank Marketing dataset, "
    "the selected Phase 4 Random Forest, and the Phase 3 K-Means segmentation. "
    "Explore observed performance, score customers before a call, and plan the "
    "next campaign with evidence.",
    hero=True,
    meta=[
        f"{int_text(summary['total'])} records",
        f"{best_model['model_name']} · threshold {threshold:.2f}",
        f"K-Means · {cluster_count} segments",
    ],
)

kpi_row(
    [
        {
            "label": "Customers in dataset",
            "value": int_text(summary["total"]),
            "note": "Original UCI Bank Marketing records",
            "icon": "database",
            "tone": "blue",
        },
        {
            "label": "Observed subscribers",
            "value": int_text(summary["subscribers"]),
            "note": "Customers with y = yes",
            "icon": "check-circle",
            "tone": "teal",
        },
        {
            "label": "Subscription rate",
            "value": pct_text(summary["subscription_rate"]),
            "note": "Overall observed rate in the dataset",
            "icon": "percent",
            "tone": "amber",
        },
        {
            "label": "Selected model F1",
            "value": f"{float(test_metrics.get('f1', 0)):.4f}",
            "note": "Phase 4 test set, yes class",
            "icon": "target",
            "tone": "violet",
        },
    ]
)

section_header(
    "System readiness",
    "Read directly from the project artifacts at runtime. The app never substitutes "
    "a model or fabricates a prediction.",
    kicker="Verified at startup",
)
status_grid(
    [
        {
            "name": "Customer dataset",
            "status": "Ready",
            "tone": "ok",
            "text": (
                f"{int_text(summary['total'])} customers loaded from "
                "data/raw/bank-full.csv. The original file is preserved."
            ),
        },
        {
            "name": "Prediction model",
            "status": "Ready",
            "tone": "ok",
            "text": (
                f"{best_model['model_name']} · threshold {threshold:.2f}. "
                "Saved Phase 2 preprocessing is reused and duration is excluded."
            ),
        },
        {
            "name": "Segmentation",
            "status": "Ready",
            "tone": "ok",
            "text": (
                f"Phase 3 K-Means with {cluster_count} segments. No target label "
                "and no duration in the clustering inputs."
            ),
        },
    ]
)

section_header(
    "Choose a workspace",
    "Start with the campaign overview, then move from a single decision to a "
    "scored audience and a segment-led contact plan.",
    kicker="Workflows",
)
nav_one, nav_two, nav_three = st.columns(3)
with nav_one:
    with st.container(border=True):
        st.html('<div class="workflow-step">01 · Explore</div>')
        st.markdown("#### Campaign performance")
        st.write(
            "Filter the customer base and compare observed subscription rates "
            "across jobs, education, contact channels, and campaign history."
        )
        st.page_link(
            "pages/1_Executive_Dashboard.py",
            label="Open executive dashboard",
        )
with nav_two:
    with st.container(border=True):
        st.html('<div class="workflow-step">02 · Decide</div>')
        st.markdown("#### Individual prediction")
        st.write(
            "Enter pre-call information for one customer. The selected model "
            "returns a probability and applies the Phase 4 decision threshold."
        )
        st.page_link(
            "pages/2_Customer_Prediction.py",
            label="Score a customer",
        )
with nav_three:
    with st.container(border=True):
        st.html('<div class="workflow-step">03 · Act</div>')
        st.markdown("#### Audience scoring")
        st.write(
            "Upload a validated CSV, review probability summaries, and download "
            "the scored list for campaign prioritisation."
        )
        st.page_link(
            "pages/3_Batch_Prediction.py",
            label="Score a customer list",
        )

section_header(
    "Selected model at a glance",
    "Actual Phase 4 test-set values. Accuracy is shown for completeness but is not "
    "the selection criterion for this imbalanced target.",
    kicker="Random Forest",
)
kpi_row(
    [
        {
            "label": "ROC-AUC",
            "value": f"{float(test_metrics.get('roc_auc', 0)):.4f}",
            "note": "Ranking quality across thresholds",
            "icon": "activity",
            "tone": "blue",
        },
        {
            "label": "PR-AUC",
            "value": f"{float(test_metrics.get('average_precision', 0)):.4f}",
            "note": "Precision-recall balance for yes class",
            "icon": "chart",
            "tone": "teal",
        },
        {
            "label": "Recall · yes",
            "value": f"{float(test_metrics.get('recall', 0)):.4f}",
            "note": "Share of actual subscribers found",
            "icon": "search",
            "tone": "amber",
        },
        {
            "label": "Precision · yes",
            "value": f"{float(test_metrics.get('precision', 0)):.4f}",
            "note": "Share of predicted subscribers who subscribed",
            "icon": "target",
            "tone": "violet",
        },
    ]
)

with st.expander("View the complete evaluation summary"):
    model_summary = pd.DataFrame(
        [
            {
                "Model": best_model["model_name"],
                "Decision threshold": f"{threshold:.2f}",
                "Accuracy": f"{float(test_metrics.get('accuracy', 0)):.4f}",
                "Precision (yes)": f"{float(test_metrics.get('precision', 0)):.4f}",
                "Recall (yes)": f"{float(test_metrics.get('recall', 0)):.4f}",
                "F1 (yes)": f"{float(test_metrics.get('f1', 0)):.4f}",
                "ROC-AUC": f"{float(test_metrics.get('roc_auc', 0)):.4f}",
                "PR-AUC": f"{float(test_metrics.get('average_precision', 0)):.4f}",
            }
        ]
    )
    st.dataframe(model_summary, hide_index=True, width="stretch")
    st.caption(
        "The test set contains 9,043 customers and was not used for model or "
        "threshold selection."
    )

section_header(
    "More ways to plan",
    "Use the same verified artifacts for segmentation and campaign analytics.",
)
link_one, link_two = st.columns(2)
with link_one:
    st.page_link(
        "pages/4_Customer_Segmentation.py",
        label="Review customer segments",
    )
with link_two:
    st.page_link(
        "pages/5_Marketing_Analytics.py",
        label="Open marketing analytics",
    )

insight_card(
    "How to read the probability",
    "A model probability is an estimated likelihood based on historical patterns, "
    "not a guarantee that a specific customer will subscribe. Use it to prioritise "
    "outreach and combine it with campaign capacity, offer economics, and human judgement.",
    tone="warning",
)
render_footer()
