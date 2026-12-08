# Evidence Checklist

**Project:** Bank Marketing Success Prediction and Customer Segmentation Using Data Mining  
**Group:** [GROUP NUMBER]  
**Purpose:** A single register of every item needed to write, evidence, and defend the final report.  
**Rule:** If an item is not in this register, it is not ready. If an item is unavailable, mark it **Unavailable** and explain why in the report.

---

## 0. Status Labels

| Label | Meaning |
|---|---|
| **Available** | Exists in the repository or has been captured; verify before submission. |
| **Needs collection** | Must be produced from the real system. |
| **Needs verification** | Exists, but a number, citation, or caption must be checked. |
| **Needs permission** | Requires a stakeholder, lecturer, or data-owner approval. |
| **Unavailable** | Cannot be obtained; report the limitation honestly. |
| **Not applicable** | The feature was not implemented and must not be claimed. |

**Owner codes:** M1 = Data Analyst; M2 = ML Engineer; M3 = App Developer; M4 = Lead.

---

## A. Administrative and Front Matter

| ID | Item | Owner | Source / action | Status | Notes |
|---|---|---|---|---|---|
| A-01 | University name, faculty, logo | M4 | Course template | Needs collection | Use official logo only |
| A-02 | Course code and course name | M4 | Course outline | Needs collection | |
| A-03 | Lecturer name and title | M4 | Course outline | Needs collection | |
| A-04 | Group number | M4 | Class list | Needs collection | |
| A-05 | Four member names and student IDs | M4 | Student records | Needs collection | Check spelling |
| A-06 | Approved project title | M4 | Lecturer approval | Needs collection | Use consistently |
| A-07 | Submission date and word limit | M4 | Course outline | Needs collection | |
| A-08 | Declaration wording and signature requirements | M4 | University policy | Needs collection | Do not invent |
| A-09 | Cover template and margin/font rules | M4 | University template | Needs collection | |
| A-10 | Abstract (250–300 words) | M4 + all | Draft after results are frozen | Needs collection | No citations |
| A-11 | Table of contents, lists of figures/tables | M4 | Generate from final document | Needs collection | Update last |
| A-12 | Abbreviations list | M4 | Final terminology check | Needs collection | |
| A-13 | Contribution statement / signed matrix | All | `member_contribution_matrix.md` | Needs collection | Sign before submission |
| A-14 | Plagiarism/AI-use declaration, if required | M4 | University policy | Needs verification | Follow policy exactly |

---

## B. Dataset and Exploratory Evidence

| ID | Item | Owner | Source / path | Status | Notes |
|---|---|---|---|---|---|
| B-01 | Raw dataset file | M1 | `data/raw/bank-full.csv` | Available | Do not modify |
| B-02 | Dataset dimensions: 45,211 × 17 | M1 | Actual file | Available | Verified |
| B-03 | Dataset size: 4,610,348 bytes | M1 | Actual file | Available | Verify before submission |
| B-04 | Raw checksum `d1513ec6...f849ed32d` | M1 | Phase 2 summary / test | Available | Recompute if needed |
| B-05 | Dataset source URL and citation | M1 | UCI Bank Marketing page | Available | CC BY 4.0; verify at submission |
| B-06 | Target distribution: 5,289 yes / 39,922 no | M1 | Phase 1 report | Available | 11.70% / 88.30% |
| B-07 | Missing values: 0 | M1 | Phase 1 report | Available | |
| B-08 | Duplicate rows: 0 | M1 | Phase 1 report | Available | |
| B-09 | Unknown-value counts: 52,124 total | M1 | `unknown_values.csv` | Available | `poutcome` and `contact` dominate |
| B-10 | `pdays = -1` count: 36,954 (81.74%) | M1 | Phase 1/2 | Available | Sentinel, not duration |
| B-11 | Numerical summary table | M1 | `numerical_summary.csv` | Available | |
| B-12 | Categorical summary table | M1 | `categorical_summary.csv` | Available | |
| B-13 | Target distribution figure | M1 | `reports/phase1/01_target_distribution.png` | Available | |
| B-14 | Age distribution figure | M1 | `reports/phase1/02_age_distribution.png` | Available | |
| B-15 | Job distribution figure | M1 | `reports/phase1/03_job_distribution.png` | Available | |
| B-16 | Balance distribution figure | M1 | `reports/phase1/04_balance_distribution.png` | Available | |
| B-17 | Subscription rate by job | M1 | `05_subscription_rate_by_job.png` | Available | |
| B-18 | Subscription rate by age group | M1 | `06_subscription_rate_by_age_group.png` | Available | |
| B-19 | Subscription rate by marital status | M1 | `07_...marital_status.png` | Available | |
| B-20 | Subscription rate by education | M1 | `08_...education.png` | Available | |
| B-21 | Subscription rate by previous outcome | M1 | `09_...poutcome.png` | Available | |
| B-22 | Subscription rate by contact channel | M1 | `10_...contact.png` | Available | |
| B-23 | Correlation heatmap | M1 | `11_correlation_heatmap.png` | Available | Add sentinel caution |
| B-24 | Full data dictionary (17 attributes) | M1 | `bank-names.txt`; `feature_dictionary.csv` | Needs collection | Fill business meaning |
| B-25 | Stakeholder/interview evidence for the “current process” | M4 | Lecturer/industry contact | Needs permission | Otherwise label as assumption |
| B-26 | Dataset licence evidence | M1 | UCI page | Available | CC BY 4.0 |

---

## C. Preprocessing and Feature Engineering Evidence

| ID | Item | Owner | Source | Status | Notes |
|---|---|---|---|---|---|
| C-01 | Phase 2 narrative summary | M1 | `data/processed/preprocessing_summary.md` | Available | |
| C-02 | Split table: 36,168 / 9,043 | M1 | Phase 2 summary | Available | |
| C-03 | Train/test positive rates | M1 | Phase 2 summary | Available | 11.70% each |
| C-04 | 19 engineered inputs → 59 features | M1 | metadata / feature dictionary | Available | |
| C-05 | 6 scaled numeric + 5 binary + 48 one-hot | M1 | Phase 2 summary | Available | |
| C-06 | Pipeline diagram (your own) | M1 | Create from documentation | Needs collection | Do not copy without attribution |
| C-07 | Feature dictionary (59 rows + duration) | M1 | `feature_dictionary.csv` | Available | |
| C-08 | `duration` exclusion evidence | M1 | Phase 2, metadata, app form | Available | State consistently |
| C-09 | `pdays` transformation example | M1 | Phase 2 summary | Available | |
| C-10 | Unknown-category handling evidence | M1 | Phase 2 summary | Available | Retained as levels |
| C-11 | Outlier investigation table | M1 | `outlier_investigation.csv` | Available | Retained, not capped |
| C-12 | Preprocessing pipeline artifact | M1 | `models/preprocessing_pipeline.joblib` | Available | Do not modify |
| C-13 | Reproduction command/output | M1 | `python src/phase2_preprocessing.py` | Needs collection | Save dated log |
| C-14 | Feature-engineering parity test evidence | M1 | `src/phase5_app_checks.py` / pytest | Available | Verify |

---

## D. Model Development and Evaluation Evidence

| ID | Item | Owner | Source | Status | Notes |
|---|---|---|---|---|---|
| D-01 | Baseline Decision Tree report | M2 | `reports/phase3/decision_tree_report.txt` | Available | |
| D-02 | Baseline Random Forest report | M2 | `reports/phase3/random_forest_report.txt` | Available | |
| D-03 | Baseline comparison table | M2 | `reports/phase3/classification_comparison.csv` | Available | |
| D-04 | Optimized model results | M2 | `reports/phase4/optimized_model_results.csv` | Available | |
| D-05 | Final model selection report | M2 | `reports/phase4/final_model_selection.md` | Available | |
| D-06 | Model metadata JSON | M2 | `models/best_model_metadata.json` | Available | Source of truth |
| D-07 | Decision Tree confusion matrix | M2 | Phase 3/4 PNG | Available | Use final one |
| D-08 | Random Forest confusion matrix | M2 | Phase 3/4 PNG | Available | Use final one |
| D-09 | ROC curve comparison | M2 | `roc_curve_comparison.png` | Available | |
| D-10 | Precision–recall curve | M2 | `precision_recall_curve.png` | Available | |
| D-11 | Threshold analysis figure/table | M2 | `threshold_analysis.png`, CSV | Available | |
| D-12 | Cross-validation results | M2 | `cv_results_*.csv` | Available | |
| D-13 | Feature importance table/figure | M2 | `feature_importance.csv/png` | Available | Not causal |
| D-14 | Decision rules / tree visualization | M2 | Phase 3 outputs | Available | Top levels only |
| D-15 | K-Means elbow figure | M2 | `elbow_method.png` | Available | |
| D-16 | Silhouette figure | M2 | `silhouette_scores.png` | Available | |
| D-17 | Cluster PCA figure | M2 | `customer_clusters.png` | Available | Display only |
| D-18 | Cluster profiles table | M2 | `cluster_profiles.csv` | Available | |
| D-19 | Clustering metrics table | M2 | `clustering_metrics.csv` | Available | |
| D-20 | Search-space table (DT/RF) | M2 | Phase 4 report / source | Available | |
| D-21 | Actual test metrics (all) | M2 | metadata | Available | F1 0.4902, etc. |
| D-22 | Reproduction log for Phase 3/4 | M2 | Run scripts | Needs collection | Save dated output |
| D-23 | Model limitations memo | M2 | Write | Needs collection | For Chapter V.6 |

**Verified model numbers to cross-check, not retype blindly:**

| Metric | Value |
|---|---:|
| RF test accuracy | 0.8705 |
| RF precision | 0.4544 |
| RF recall | 0.5321 |
| RF F1 | 0.4902 |
| RF ROC-AUC | 0.8046 |
| RF PR-AUC | 0.4557 |
| RF TN / FP / FN / TP | 7,309 / 676 / 495 / 563 |
| RF predicted positives | 1,239 |
| DT optimized F1 / threshold | 0.4861 / 0.73 |
| DT baseline F1 / threshold | 0.4417 / 0.50 |
| RF baseline F1 / threshold | 0.4862 / 0.50 |
| K-Means k | 4 |
| Inertia | 150,512.02 |
| Silhouette | 0.1674 |
| Cluster sizes | 11,833 / 890 / 5,696 / 17,749 |
| Cluster observed rates | 10.39% / 14.49% / 21.01% / 9.44% |

---

## E. Application Screenshot Register

**Important:** Temporary screenshots from earlier validation may exist under `C:\Users\ASUS\AppData\Local\Temp\bm_ui_final` or `bm_ui_shots3`, but they are not durable. Re-capture the final application and store approved images in `reports/final_report/figures/`. Use the real app, not mock-ups.

| Figure ID | Screenshot title | Route/page | Viewport | Must show | Owner | Status |
|---|---|---|---|---|---|---|
| Fig 6.1 | Home — system readiness | `/` | 1440×1100 | Hero, KPIs, status cards, workflow links | M3 | Needs collection |
| Fig 6.2 | Executive Dashboard — overview | `/Executive_Dashboard` | 1440×1100 | KPIs, filters, charts, caveat | M3 | Needs collection |
| Fig 6.3 | Dashboard — filtered view | `/Executive_Dashboard` | 1440×1100 | Active filter and updated KPIs | M3 | Needs collection |
| Fig 6.4 | Dashboard — empty filter state | `/Executive_Dashboard` | 1440×1100 | Clear empty-state message | M3 | Needs collection |
| Fig 6.5 | Individual prediction — form | `/Customer_Prediction` | 1440×1100 | All form sections, no duration | M3 | Needs collection |
| Fig 6.6 | Individual prediction — result | `/Customer_Prediction` | 1440×1100 | Probability, threshold 0.20, decision, caveat | M3 | Needs collection |
| Fig 6.7 | Batch prediction — empty upload | `/Batch_Prediction` | 1440×1100 | Required-column guidance, uploader | M3 | Needs collection |
| Fig 6.8 | Batch prediction — validation error | `/Batch_Prediction` | 1440×1100 | Missing-column or type error | M3 | Needs collection |
| Fig 6.9 | Batch prediction — results | `/Batch_Prediction` | 1440×1100 | Summary KPIs, preview, distribution | M3 | Needs collection |
| Fig 6.10 | Batch prediction — download | `/Batch_Prediction` | 1440×1100 | Download button and output schema | M3 | Needs collection |
| Fig 6.11 | Segmentation — overview | `/Customer_Segmentation` | 1440×1100 | Cluster KPIs and size chart | M3 | Needs collection |
| Fig 6.12 | Segmentation — PCA view | `/Customer_Segmentation` | 1440×1100 | PCA scatter with cluster colours | M3 | Needs collection |
| Fig 6.13 | Segmentation — profiles | `/Customer_Segmentation` | 1440×1100 | Profile cards/table and observed rates | M3 | Needs collection |
| Fig 6.14 | Analytics — customer profile tab | `/Marketing_Analytics` | 1440×1100 | Observed-rate charts | M3 | Needs collection |
| Fig 6.15 | Analytics — campaign history tab | `/Marketing_Analytics` | 1440×1100 | Campaign charts | M3 | Needs collection |
| Fig 6.16 | Analytics — evidence/caveats tab | `/Marketing_Analytics` | 1440×1100 | Non-causal warning and summary | M3 | Needs collection |
| Fig 6.17 | Mobile Home | `/` | 375×900 | Readable single-column layout | M3 | Needs collection |
| Fig 6.18 | Mobile Dashboard | `/Executive_Dashboard` | 375×900 | Off-canvas sidebar, chart stacking | M3 | Needs collection |
| Fig 6.19 | Tablet Dashboard | `/Executive_Dashboard` | 768×1000 | Collapsed rail and stacked charts | M3 | Needs collection |
| Fig 6.20 | Error state — missing artifacts | Startup | N/A | Clear failure message | M3 | Optional / if safely reproducible |

**Screenshot quality rules:**

- Use the final UI after all changes.
- Show the browser at a stable viewport; hide personal bookmarks/toolbars.
- Do not include real customer data beyond the public dataset.
- Include the full page or a clearly cropped region; do not obscure labels.
- Record the route, viewport, date, and commit/version.
- Add a caption and explanatory paragraph in Chapter IV.5.

---

## F. Testing Evidence

| ID | Item | Owner | Source / action | Status | Notes |
|---|---|---|---|---|---|
| F-01 | Final pytest output | M3/M4 | `python -m pytest -q` | Needs collection | Save timestamped log |
| F-02 | Test distribution (6 files, 57 tests) | M3 | Phase 6 report | Available | Verify count |
| F-03 | Phase 5 smoke-check output | M3 | `python src\phase5_app_checks.py` | Available | Save final output |
| F-04 | Live health check | M3 | `Invoke-WebRequest .../_stcore/health` | Needs collection | Record 200/ok |
| F-05 | Root page status | M3 | `Invoke-WebRequest .../` | Needs collection | Record 200 |
| F-06 | Individual form test | M3 | UI interaction | Needs collection | Record exact input/result |
| F-07 | Batch valid upload test | M3 | UI interaction | Needs collection | Record row count/output |
| F-08 | Batch invalid upload test | M3 | UI interaction | Needs collection | Screenshot error |
| F-09 | Download file verification | M3 | Downloaded CSV | Needs collection | Shape/columns |
| F-10 | Dashboard filter test | M3 | UI interaction | Needs collection | Record before/after |
| F-11 | Segmentation assignment test | M2/M3 | pytest/Phase 5 | Available | Cluster counts |
| F-12 | Security/integrity tests | M4 | pytest | Available | Checksum, secrets, upload limit |
| F-13 | Edge-case table | M3/M4 | `tests` + UI | Needs collection | Missing/type/range/unseen |
| F-14 | Performance measurement | M3 | Stopwatch/log | Needs collection | Do not invent |
| F-15 | Concurrency/load test | M3 | Not performed | Unavailable | State limitation |
| F-16 | Accessibility checks | M3/M4 | UI review | Needs collection | Contrast/focus/responsive |
| F-17 | Test environment table | M4 | Package queries | Available | Python 3.14.6 etc. |

---

## G. Business and ISM Evidence

| ID | Item | Owner | Source / action | Status | Notes |
|---|---|---|---|---|---|
| G-01 | Stakeholder interview notes | M4 | Lecturer/industry contact | Needs permission | Cannot invent |
| G-02 | Current-process description | M4 | Interview/project brief | Needs collection | Label assumptions |
| G-03 | Campaign cost/revenue/capacity data | M4 | Bank partner | Unavailable unless provided | Do not invent ROI |
| G-04 | Business-value mechanism table | M4 | Write | Needs collection | Expected vs measured |
| G-05 | ISM concept mapping table | M4 | Write | Needs collection | DSS/BI/data mining/components |
| G-06 | Privacy/responsible-use discussion | M4 | Policy/literature | Needs collection | Public dataset vs real bank data |
| G-07 | Fairness/bias discussion | M4 | Literature | Needs collection | No formal audit performed |
| G-08 | User acceptance feedback | M3/M4 | Pilot users | Needs collection | If no users, state unavailable |
| G-09 | Competitive-advantage argument | M4 | Literature | Needs collection | Avoid unsupported claims |
| G-10 | Limitations memo from each member | All | Write | Needs collection | Consolidate in Chapter V.6 |

---

## H. Reference Evidence

| ID | Item | Owner | Status | Notes |
|---|---|---|---|---|
| H-01 | UCI dataset citation and DOI | M1 | Available | Moro, Rita, & Cortez (2014), https://doi.org/10.24432/C5K306 |
| H-02 | Dataset paper (Moro, Cortez, & Rita, 2014) | M1/M2 | Needs verification | Read full paper before citing findings |
| H-03 | 3–5 related studies | All | Needs collection | Use library databases; record search terms |
| H-04 | DSS source | M4 | Needs verification | Power; Sharda et al. |
| H-05 | BI source | M4 | Needs verification | Chen et al. (2012) |
| H-06 | ISM textbook | M4 | Needs verification | Laudon & Laudon |
| H-07 | Decision Tree source | M2 | Available | Quinlan (1986) |
| H-08 | Random Forest source | M2 | Available | Breiman (2001) |
| H-09 | K-Means source | M2 | Needs verification | MacQueen (1967) |
| H-10 | Silhouette source | M2 | Available | Rousseeuw (1987) |
| H-11 | ROC source | M2 | Available | Fawcett (2006) |
| H-12 | PR curve/imbalance source | M2 | Available | Saito & Rehmsmeier (2015) |
| H-13 | CRISP-DM source | M4 | Needs verification | Wirth & Hipp (2000) |
| H-14 | Software citations | M3 | Needs verification | Check lecturer requirement |
| H-15 | Reference-manager export | M4 | Needs collection | APA 7; check duplicates |

**Rule:** Every in-text citation must appear in the reference list, and every reference must be cited. Verify DOI/URL/page range on the publisher page, not a search snippet.

---

## I. Tables and Figures Master Register

### I.1 Required tables

| Table ID | Title | Owner | Status |
|---|---|---|---|
| Table 3.1 | Stakeholder analysis | M4 | Needs collection |
| Table 3.2 | Functional requirements | M4/M3 | Needs collection |
| Table 3.3 | Non-functional requirements | M4/M3 | Needs collection |
| Table 3.4 | Feasibility summary | M4 | Needs collection |
| Table 4.1 | Data dictionary | M1 | Needs collection |
| Table 4.2 | Dataset summary | M1 | Available |
| Table 4.3 | Data-quality assessment | M1 | Available |
| Table 4.4 | Feature-engineering summary | M1 | Available |
| Table 4.5 | Train/test split | M1 | Available |
| Table 5.1 | Algorithm configuration | M2 | Available |
| Table 5.2 | Baseline vs optimized metrics | M2 | Available |
| Table 5.3 | Confusion matrices | M2 | Available |
| Table 5.4 | Threshold analysis | M2 | Available |
| Table 5.5 | Cluster profiles | M2 | Available |
| Table 6.1 | Technology stack | M3 | Needs verification |
| Table 6.2 | Module responsibilities | M3 | Available |
| Table 6.3 | Screenshot register | M3 | Needs collection |
| Table 7.1 | Functional test cases | M3/M4 | Needs collection |
| Table 7.2 | Test summary | M3/M4 | Needs collection |
| Table 8.1 | ISM concept mapping | M4 | Needs collection |
| Table 8.2 | Business value assessment | M4 | Needs collection |
| Table 9.1 | Future improvements | M4 | Needs collection |

### I.2 Required figures

| Figure ID | Title | Owner | Status |
|---|---|---|---|
| Fig 2.1 | Conceptual framework | M4 | Needs collection |
| Fig 3.1 | System architecture | M4/M3 | Needs collection |
| Fig 3.2 | Use case diagram | M4 | Needs collection |
| Fig 4.1–4.11 | EDA charts | M1 | Available |
| Fig 5.1 | Decision Tree visualization | M2 | Available |
| Fig 5.2 | Feature importance | M2 | Available |
| Fig 5.3 | Confusion matrices | M2 | Available |
| Fig 5.4 | ROC comparison | M2 | Available |
| Fig 5.5 | Precision–recall curve | M2 | Available |
| Fig 5.6 | Threshold analysis | M2 | Available |
| Fig 5.7 | Elbow method | M2 | Available |
| Fig 5.8 | Silhouette scores | M2 | Available |
| Fig 5.9 | PCA cluster view | M2 | Available |
| Fig 6.1–6.20 | Application screenshots | M3 | Needs collection |
| Fig 7.1 | Test evidence / workflow | M3/M4 | Needs collection |

---

## J. Missing Information Summary

The following items are **not available** in the current repository and must be collected or explicitly declared unavailable:

1. Group identity, university, lecturer, and submission details.
2. Formal stakeholder interviews and current-process evidence.
3. Five reviewed related studies with verified findings.
4. A complete, verified APA 7 reference list.
5. Persistent final screenshots inside the repository.
6. Dated final test logs and exact reproduction evidence.
7. User acceptance testing / pilot feedback.
8. Campaign cost, revenue, and call-capacity data for ROI or profit-optimal threshold.
9. Privacy impact assessment and fairness/bias audit.
10. Production security, authentication, TLS, and monitoring evidence.
11. Concurrency/load testing and formal accessibility automation.
12. Phase 7 deliverables, if required.
13. Final presentation slides and rehearsal evidence.

**Do not fabricate any of these.** If an item cannot be obtained, write a limitation and explain how it affects the conclusions.

---

## K. Evidence Quality Gate

Before the report is considered submission-ready:

- [ ] Every factual number is traced to a file, test, or cited source.
- [ ] Every screenshot is from the final app and has a figure ID.
- [ ] Every table is referenced in the text.
- [ ] Every citation is verified and listed.
- [ ] No claim of SQLite/database implementation.
- [ ] No claim of production deployment.
- [ ] No claim of measured ROI.
- [ ] No claim that `duration` is used in prediction.
- [ ] No claim that the test set tuned the model.
- [ ] No claim that K-Means segments are causal or definitive.
- [ ] Limitations and human-oversight sections are present.
- [ ] Contribution matrix is signed.
- [ ] All member-written sections have been cross-reviewed.
