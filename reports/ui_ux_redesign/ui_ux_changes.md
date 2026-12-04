# UI/UX Redesign — Change Log

**Project:** Bank Marketing Intelligence System
**Scope:** Presentation layer only. No data, model, feature-engineering, threshold,
or evaluation logic was changed.
**Date:** 2026-12-04

---

## 1. What Changed

The Streamlit interface was rebuilt around a reusable enterprise analytics design
system. The application still loads the same raw dataset, the same Phase 4 Random
Forest artifact, and the same Phase 3 K-Means artifact.

### New visual assets

| File | Purpose |
|---|---|
| `app/assets/styles.css` | Single source of truth for layout, surfaces, typography, controls, charts, responsive rules, and reduced-motion behaviour |
| `app/assets/logo.svg` | Sidebar wordmark |
| `app/assets/mark.svg` | Square app mark / page icon and collapsed-sidebar identity |
| `design-system/bank-marketing-intelligence/MASTER.md` | Persisted `ui-ux-pro-max` generator output with an implementation note |
| `reports/ui_ux_redesign/` | Design system, this change log, and the testing report |

### Central theme and components

`app/components/theme.py` was refactored into a small component library:

- Shared tokens for colours, typography, spacing, radii, borders, shadows, and motion.
- `apply_theme()` injects the stylesheet and renders the logo lockup.
- `page_header()` supports both a regular page header and the Home hero.
- `section_header()` gives every page the same title / kicker / explanation rhythm.
- `kpi_row()` renders responsive KPI cards from real page values.
- `status_grid()` renders verified artifact readiness.
- `segment_grid()` renders real K-Means profiles as colour-keyed cards.
- `insight_card()` renders evidence, warnings, and caveats.
- `chart_panel()` wraps Plotly charts in consistent bordered surfaces.
- `style_figure()` centralises Plotly typography, margins, grid, legend, hover, and title behaviour.
- `render_footer()` carries dataset, model, segmentation, and non-causal provenance.
- CSS-masked icons survive Streamlit HTML sanitisation while keeping one icon vocabulary.

Streamlit components are used natively: `st.container`, `st.columns`, `st.tabs`,
`st.form`, `st.dataframe`, `st.file_uploader`, `st.download_button`, `st.page_link`,
`st.metric`, `st.progress`, `st.html`, and `st.logo`. No JavaScript or third-party
front-end framework was added.

---

## 2. Page-by-Page Changes

### Home (`app/Home.py`)
- Dark, restrained hero with provenance chips for dataset size, model/threshold,
  and segmentation.
- Four real KPI cards: customers, subscribers, observed rate, and selected-model F1.
- System-readiness cards read directly from artifacts at runtime.
- Three workflow cards link to the dashboard, individual scoring, and batch scoring.
- Model-at-a-glance KPI row for ROC-AUC, PR-AUC, recall, and precision.
- Evaluation-summary expander retains the complete real test metrics.
- Interpretation warning clarifies that probabilities are not guarantees.

### Executive Dashboard (`app/pages/1_Executive_Dashboard.py`)
- Filtered-view KPI row: customers in view, subscribers, non-subscribers, rate.
- Charts regrouped into audience composition and campaign performance.
- Consistent panel headings, reference lines, and hover context.
- “Signals to investigate” callouts state that job/contact patterns are descriptive.
- Filtered-record preview kept in an expander.

### Customer Prediction (`app/pages/2_Customer_Prediction.py`)
- Form split into three numbered, explained sections: client profile, contact
  context, previous engagement.
- Right-hand result rail starts with a clear “ready to score” state.
- Results show predicted probability, decision threshold, plain-language cue,
  probability bar, model name, and the duration-exclusion note.
- `duration` remains absent from the form and from every scoring step.
- Existing real prediction function and session-state flow preserved.

### Batch Prediction (`app/pages/3_Batch_Prediction.py`)
- CSV expectations are explicit and expanded by default.
- Upload area keeps native Streamlit accessibility and the 50MB limit.
- Validation success/warning states explain unseen categories.
- Batch summary KPI cards use actual uploaded-row counts and model output.
- Results table preserves original inputs and appends model outputs.
- Score-distribution chart uses the saved Phase 4 threshold.
- CSV download remains functional and includes probabilities, labels, threshold,
  and model name.

### Customer Segmentation (`app/pages/4_Customer_Segmentation.py`)
- Uses the real Phase 3 K-Means artifact and training split.
- KPI row shows training customers, 4 segments, silhouette, and inertia.
- Cluster size, observed-rate, and PCA views use actual cluster assignments.
- Segment profile table retained; profile cards add readable, colour-keyed summaries.
- K-Means input scope is shown explicitly (`y` and `duration` absent).
- Cluster-profile download retained.

### Marketing Analytics (`app/pages/5_Marketing_Analytics.py`)
- Sidebar filters and minimum-group-size control remain.
- KPI row summarises view size, observed rate, highest job rate, and highest age-band rate.
- Three native tabs: Customer profile, Campaign history, Evidence and caveats.
- Observed-rate charts use percentage labels plus hover sample sizes.
- Evidence tab includes non-causal caveats, group summaries, and a suggested next step.

### Shared charts (`app/components/charts.py`)
- Consistent IBM Plex typography, palette, axes, legends, gridlines, and hover labels.
- Removed the Plotly “undefined” title artefact by setting an explicit empty title.
- Subscription-rate labels show percentages only; sample size and subscriber count
  are in hover text. This prevents label clipping on narrow screens while keeping
  group evidence available.
- Donut, histogram, bar, rate, PCA, and threshold visualisations retained.

### Sidebar filters (`app/components/filters.py`)
- Section label and filter explanation styled for the navy rail.
- “X of Y customers in view” summary card with the non-causal reminder.
- Filter semantics and returned dataframe unchanged.

### Configuration (`.streamlit/config.toml`)
- Added a matching Streamlit theme (`#1E3A8A` primary, `#F6F8FB` background,
  white surfaces, navy text).
- `toolbarMode = "minimal"` removes developer chrome such as Deploy from the
  production view.
- Existing 50MB upload limit and usage-statistics preference retained.

---

## 3. Behaviour Preservation

Verified unchanged:

- Raw dataset `data/raw/bank-full.csv` (45,211 rows) and its SHA-256.
- Phase 2 preprocessing and feature engineering.
- Selected Phase 4 Random Forest and decision threshold `0.20`.
- Test metrics: F1 `0.4902`, ROC-AUC `0.8046`, PR-AUC `0.4557`,
  predicted positives `1,239`.
- Phase 3 K-Means `k=4`; cluster sizes `11,833 / 890 / 5,696 / 17,749`;
  observed rates `10.39% / 14.49% / 21.01% / 9.44%`.
- `duration` exclusion from individual and batch prediction.
- K-Means logic and training split.
- CSV validation, unseen-category warnings, and download schema.
- Existing automated tests and Phase 5 checks.

`src/app_utils.py`, the data files, model artifacts, and tests were not modified.

---

## 4. Files Changed

```
.streamlit/config.toml
app/Home.py
app/components/charts.py
app/components/filters.py
app/components/theme.py
app/pages/1_Executive_Dashboard.py
app/pages/2_Customer_Prediction.py
app/pages/3_Batch_Prediction.py
app/pages/4_Customer_Segmentation.py
app/pages/5_Marketing_Analytics.py
app/assets/logo.svg                  (new)
app/assets/mark.svg                  (new)
app/assets/styles.css                (new)
design-system/bank-marketing-intelligence/MASTER.md   (new)
reports/ui_ux_redesign/design_system.md               (new)
reports/ui_ux_redesign/ui_ux_changes.md               (new)
reports/ui_ux_redesign/testing_report.md              (new)
```

---

## 5. Deliberate Non-Changes

- No new project, framework, page, or model was introduced.
- No business data or prediction values were fabricated.
- No causal claim was added; descriptive language and caveats were strengthened.
- No animation-heavy hero, glassmorphism, oversized type, or emoji iconography.
- The generated App Store landing-page pattern was not applied.
