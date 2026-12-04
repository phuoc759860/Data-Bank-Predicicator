# UI/UX Redesign — Testing Report

**Date:** 2026-12-04
**Environment:** Windows, Python 3.14.6, Streamlit 1.62.0, Plotly 6.9.0,
pandas 2.3.3, scikit-learn 1.7.2, pytest 9.1.1
**Method:** existing automated tests, Phase 5 application checks, live Streamlit
startup, headless Microsoft Edge at the four target widths, DOM assertions,
keyboard-focus checks, contrast calculations, and interactive workflow tests.

---

## 1. Automated Regression Suite

Command:

```powershell
python -m pytest -q
```

Result:

```text
57 passed
```

The suite covers data loading, feature engineering, model and segmentation
artifacts, prediction behaviour, page loading, batch upload/download, invalid
input handling, and security checks. The final re-run after all UI changes also
reported **57 passed**.

`pip check`:

```text
No broken requirements found.
```

`git diff --check`:

```text
DIFF_CHECK=PASS
```

---

## 2. Phase 5 Application Checks

Command:

```powershell
python src\phase5_app_checks.py
```

Result:

```text
PASS artifacts and metadata
PASS model reload and prediction (F1=0.4902, positives=1,239)
PASS Phase 2 feature-engineering parity; duration absent
PASS individual prediction (No, probability=0.1511)
PASS batch prediction (5 rows)
PASS invalid batch input handling
PASS segmentation ({0: 11833, 1: 890, 2: 5696, 3: 17749})
PASS page: Home
PASS page: Executive Dashboard
PASS page: Customer Prediction
PASS page: Batch Prediction
PASS page: Customer Segmentation
PASS page: Marketing Analytics
PASS individual prediction form submission
PASS batch upload and download UI
PASS batch invalid-CSV error UI
ALL PHASE 5 CHECKS PASSED
```

---

## 3. Live Startup

Command used for the verification server:

```powershell
python -m streamlit run app/Home.py --server.headless true --server.port 8507
```

Checks:

```text
GET /_stcore/health  -> 200 ok
GET /                 -> 200
```

Six pages loaded against the real artifacts:

- `/` Home
- `/Executive_Dashboard`
- `/Customer_Prediction`
- `/Batch_Prediction`
- `/Customer_Segmentation`
- `/Marketing_Analytics`

No page raised an exception. The Home and dashboard checks loaded 8 KPI cards,
8 dashboard chart surfaces, 4 segmentation KPI cards, 3 segmentation charts, and
8 marketing-analytics chart surfaces across the active tabs.

---

## 4. Responsive Verification

Measured with headless Microsoft Edge (fresh local storage for each run):

| Page | 1440px | 1024px | 768px | 375px |
|---|---|---|---|---|
| Home | Pass | — | Pass | Pass |
| Executive Dashboard | Pass | Pass | Pass | Pass |
| Customer Prediction | Pass | — | Pass | Pass |
| Batch Prediction | Pass | — | — | — |
| Customer Segmentation | Pass | — | — | Pass |
| Marketing Analytics | Pass | — | — | — |

Measured results:

- Page-level horizontal overflow: **0px at every tested page and width**.
- 1440px: sidebar 300px, content 1140px.
- 1024px: sidebar 300px, content 724px; KPI grid drops to two columns.
- 768px: sidebar collapses to its rail (`right = -299px`), content 767px;
  Streamlit columns stack to one per row.
- 375px: sidebar remains off-canvas, content 375px; KPI/status/workflow/segment
  grids use one column.
- Navigation is available in the mobile drawer; it opened to 300px with all
  six links present.
- Wide dataframes scroll inside the dataframe; the page itself does not scroll
  horizontally.
- No raw HTML leaked into page text (`'<article class='`/`'<div class='` absent).
- No Plotly `undefined` titles remained after the chart-title fix.
- All rendered `.app-icon` elements had a computed CSS mask (`emptyIcons = 0`).
- Each tested page reported exactly one active sidebar navigation item.

---

## 5. Interactive Workflow Tests

### Individual prediction

- Loaded the prediction page and waited for all 15 labelled fields.
- Confirmed **no duration field** exists.
- Submitted the default pre-call profile through the real form button.
- Result returned: probability **36.2%**, threshold **0.20**,
  decision cue **“Likely to subscribe”**.
- Result note confirmed the selected Random Forest and “Duration excluded”.
- Screenshot: `prediction_result_1440.png`.

### Batch upload and download

- Uploaded a 12-row CSV derived from the real `bank-full.csv` structure.
- Validation passed for all 12 rows.
- Summary: 12 rows scored, 0 predicted subscribers at threshold 0.20,
  mean probability 2.4%.
- CSV download clicked and written to disk:
  - file: `bank_marketing_predictions.csv`
  - shape: **12 × 22**
  - appended columns: `predicted_probability`, `predicted_subscription`,
    `predicted_label`, `decision_threshold`, `model_name`.
- Original input columns were preserved.
- Screenshot: `batch_results_1440.png`.

### Marketing analytics tabs

- Customer profile tab: observed-rate charts loaded.
- Campaign history tab: switched successfully; previous-outcome and contact charts loaded.
- Evidence and caveats tab: switched successfully; the non-causal warning and
  group-summary table appeared.
- Screenshots: `analytics_campaign_1440.png`, `analytics_evidence_1440.png`.

### Sidebar filter

- Selected `management` in the Job multiselect on Executive Dashboard.
- KPI “Customers in view” changed from **45,211** to **9,458**.
- All charts and observed rates updated.
- Screenshot: `dashboard_filtered_1440.png`.

### Mobile navigation

- At 375px the sidebar drawer opens to 300px and exposes all six page links.
- Content remains full-width behind the drawer and is not permanently displaced.

---

## 6. Accessibility Checks

### Contrast

Calculated WCAG 2.x ratios for the implemented palette. Key results:

| Pair | Ratio | Result |
|---|---|---|
| Body text `#0F172A` on background `#F6F8FB` | 16.78 | Pass |
| Muted `#475569` on white | 7.58 | Pass |
| Muted `#475569` on background | 7.12 | Pass |
| Subtle `#64748B` on white | 4.76 | Pass |
| Sidebar link `#B8C7D8` on navy `#08111F` | 10.99 | Pass |
| White on primary `#1E3A8A` | 10.36 | Pass |
| Teal `#0F766E` on white | 5.47 | Pass |
| Green `#047857` on `#ECFDF5` | 5.21 | Pass |
| Amber `#B45309` on `#FEF3C7` | 4.51 | Pass |

Two initial failures were corrected before sign-off:

- Section kickers and footer text moved from `#64748B` to `#475569`.
- Focus outlines on the navy sidebar use teal `#5EEAD4` instead of blue.

### Keyboard focus

Tabbed through the application with CDP keyboard events:

```text
Logo link                 -> 2px solid teal outline
Sidebar page links        -> 2px solid teal outline
Main form controls        -> 2px solid blue outline
```

Focus is visible on both light and dark surfaces.

### Structure and labels

- One `h1` per page.
- Prediction form exposes 15 visible labels matching its 15 fields.
- Icons are decorative and `aria-hidden`; the logo link has an accessible name.
- Native tabs expose `role="tab"` and selection state.
- `prefers-reduced-motion: reduce` disables transitions and animations.

---

## 7. Known Remaining UI Limitations

1. **Streamlit-native widget internals.** Styling targets Streamlit `data-testid`
   attributes. A major Streamlit version change may require selector updates.
2. **Wide tables.** Batch and profile dataframes scroll horizontally inside the
   table on mobile. This is intentional and does not create page-level overflow.
3. **Plotly point-level accessibility.** Charts have headings, legends, hover
   text, and colour cues, but individual Plotly points are not fully keyboard
   traversable. The surrounding tables and KPI values provide the same evidence.
4. **Shortened bar labels.** Rate bars show percentages on the bar; sample size
   and subscriber count are in hover text. This avoids clipping at 375px.
5. **Sidebar state persistence.** Streamlit remembers whether the drawer was open.
   On mobile, an already-open sidebar overlays the page like a drawer until closed.
6. **No pixel-perfect visual-regression baseline.** Screenshots were inspected at
   the four target widths, but there is no CI screenshot-diff suite.

---

## 8. Exact PowerShell Commands

From the project root:

```powershell
Set-Location -LiteralPath "D:\LEARNING\Information System Manangement\Project"
```

Install dependencies (only if setting up a fresh environment):

```powershell
python -m pip install -r requirements.txt
```

Run the full test suite:

```powershell
python -m pytest -q
```

Run the Phase 5 application checks:

```powershell
python src\phase5_app_checks.py
```

Check installed dependencies:

```powershell
python -m pip check
```

Start the application:

```powershell
python -m streamlit run app/Home.py
```

Start a headless verification server:

```powershell
python -m streamlit run app/Home.py --server.headless true --server.port 8507
```

Check the running server:

```powershell
Invoke-WebRequest http://localhost:8507/_stcore/health -UseBasicParsing
Invoke-WebRequest http://localhost:8507/ -UseBasicParsing
```

Stop the verification server started from a saved PID:

```powershell
$pidFile = Join-Path $env:TEMP 'ui_server_pid.txt'
if (Test-Path $pidFile) { Stop-Process -Id (Get-Content $pidFile) -Force }
```

---

## 9. Acceptance Summary

| Requirement | Result |
|---|---|
| Existing ML/data behaviour preserved | Pass — 57 tests and all Phase 5 checks |
| Real artifacts used | Pass — Random Forest threshold 0.20, K-Means k=4 |
| `duration` excluded from prediction | Pass — absent from form and scoring path |
| All five pages plus Home redesigned | Pass |
| Desktop 1440 / laptop 1024 / tablet 768 / mobile 375 | Pass, no page-level overflow |
| Forms, upload, download, tabs, filters exercised | Pass |
| Chart legends, labels, thresholds | Pass |
| Keyboard focus and contrast | Pass after two corrections |
| Redesign documentation created | Pass |
