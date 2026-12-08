# Bank Marketing Intelligence System — Academic Report Outline

**Project title:** Bank Marketing Success Prediction and Customer Segmentation Using Data Mining  
**Alternative system title:** Bank Marketing Decision Support System Using Data Mining  
**Course:** Information Systems Management  
**Document purpose:** A detailed, fillable academic report framework for a four-member group. This is **not** the final report and contains no invented findings.  
**Prepared:** 2026-12-04  
**Project repository:** `D:\LEARNING\Information System Manangement\Project`

> **How to use this document**
> 1. Read the verified project fact sheet below before writing.
> 2. Assign ownership using `member_contribution_matrix.md`.
> 3. Draft each section in `fillable_report_template.md`.
> 4. Collect every required asset using `evidence_checklist.md`.
> 5. Follow the cross-cutting rules in `report_writing_guide.md`.
> 6. Replace every bracketed placeholder with real evidence, or explicitly mark the item as not applicable/not collected.

---

## 0. Verified Project Fact Sheet

Use these values only after confirming them against the repository at the time of writing. Do not retype metrics from memory; copy from the cited artifact and record the verification date.

| Item | Verified status / value | Source of truth |
|---|---|---|
| Project lifecycle | Phases 1–6 complete; Phase 7 not started | `reports/phase6/final_project_summary.md` |
| Raw dataset | `data/raw/bank-full.csv`; 45,211 rows × 17 columns; semicolon-separated | Actual file inspection |
| Dataset size | 4,610,348 bytes (about 4.4 MiB) | Actual file inspection |
| Dataset checksum | `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d` | `data/processed/preprocessing_summary.md`; security test |
| Target | `y` (`yes` = subscribed; `no` = did not subscribe) | Dataset |
| Class distribution | 5,289 yes (11.70%); 39,922 no (88.30%) | Phase 1 report |
| Data quality | 0 missing cells; 0 duplicate rows; 52,124 `unknown` category cells | Phase 1 report |
| Split | 80/20 stratified, `random_state=42`; 36,168 train / 9,043 test | Phase 2 summary |
| Train positives / test positives | 4,231 (11.70%) / 1,058 (11.70%) | Phase 2 summary |
| Model inputs | 19 engineered input fields → 59 transformed features | `feature_dictionary.csv`; metadata |
| Selected classifier | Random Forest | `models/best_model_metadata.json` |
| Decision threshold | 0.20 | metadata and artifact |
| Test accuracy | 0.8705 | metadata |
| Test precision (yes) | 0.4544 | metadata |
| Test recall (yes) | 0.5321 | metadata |
| Test F1 (yes) | 0.4902 | metadata |
| Test ROC-AUC | 0.8046 | metadata |
| Test PR-AUC / average precision | 0.4557 | metadata |
| Test confusion matrix | TN 7,309; FP 676; FN 495; TP 563 | Phase 4 report |
| Predicted positives | 1,239 (13.70% of test rows) | metadata |
| Baseline Decision Tree F1 | 0.4417 at threshold 0.50 | Phase 3 report |
| Baseline Random Forest F1 | 0.4862 at threshold 0.50 | Phase 3 report |
| Optimized Decision Tree F1 | 0.4861 at threshold 0.73 | Phase 4 report |
| Clustering | K-Means, `k=4`, 12 features, no `y`, no `duration` | Phase 3 clustering report |
| Clustering quality | inertia 150,512.02; training silhouette 0.1674 | clustering metrics |
| Cluster sizes | 11,833 / 890 / 5,696 / 17,749 | cluster profiles |
| Observed cluster rates | 10.39% / 14.49% / 21.01% / 9.44% | cluster profiles |
| Application | Streamlit, six pages, Plotly charts, local deployment | `reports/phase5/application_documentation.md` |
| Automated tests | 57 passed in the last recorded local runs | Phase 6 report; pytest |
| Live health check | HTTP 200 / `ok` | Phase 6 report |
| Database | **No SQLite or DBMS implemented**; storage is CSV + joblib artifacts | Repository inspection |
| Deployment | Local only; no authentication, TLS, cloud hosting, or production monitoring | Phase 6 summary |

### 0.1 What is complete

- Dataset exploration and data-quality analysis.
- Cleaning, feature engineering, preprocessing, and stratified split.
- Decision Tree and Random Forest baselines.
- Hyperparameter optimization, threshold analysis, and final Random Forest selection.
- K-Means segmentation with profile interpretation.
- Streamlit decision-support application with all five required feature pages plus Home.
- UI/UX redesign and responsive verification.
- Automated testing, integration checks, security checks, and documentation.
- Local deployment preparation.

### 0.2 What is incomplete or not yet evidenced

The group must not claim these are complete unless the evidence is produced:

- Final report narrative, abstract, references, and appendices.
- Formal literature review with 3–5 reviewed studies.
- Stakeholder interviews, requirements validation, and user acceptance testing.
- Bank-specific cost, revenue, call-capacity, and campaign-performance data.
- Persistent report-ready screenshots stored inside the repository.
- A database implementation. SQLite is **not** implemented; do not describe the system as database-driven.
- Production deployment, authentication, access control, TLS, monitoring, or multi-user concurrency testing.
- Formal fairness/bias audit and privacy impact assessment.
- Phase 7 work, if Phase 7 is a separate course requirement.
- Final presentation and contribution evidence.

---

## 1. Recommended Report Structure at a Glance

| Part | Main purpose | Approx. pages | Primary owner |
|---|---|---:|---|
| Front matter | Cover, acknowledgments, TOC, lists of figures and tables | 6–8 | Member 4 |
| I. Introduction | Business problem, objectives, research questions, scope, significance, organisation | 5–7 | Member 4 |
| II. Literature review and theoretical foundation | ISM, DSS, BI, data mining, algorithms, evaluation, related studies, framework | 8–10 | Member 4 + all |
| III. Planning and system analysis | Methodology, current process, proposed system, stakeholders, requirements, architecture, feasibility, work plan | 6–7 | Member 4 |
| IV. Project activities and achievements | Data understanding, preparation, models, segmentation, implementation, testing, achievements | 24–28 | Members 1–3 |
| V. Project assessment | Interpretation, business value, ISM contribution, limitations, skills, responsibilities, future work | 7–8 | Member 4 + all |
| Appendix | Dataset reference, additional analysis, model configuration, evaluation, screenshots, tests, code, user manual, contribution record | 8–12 | All |
| References | Provide consistent APA 7 or IEEE citations | 2–3 | Member 4 |

The report uses five Roman-numeral chapters. The detailed outline below keeps its
original topic chapters 1–9 as a writing plan; map them onto the final structure
as follows: outline chapters 1–3 → final chapters I–III; outline chapters 4–7 →
final chapter IV; outline chapters 8–9 → final chapter V. The
`fillable_report_template.md` is the authoritative structure.

**Total main body:** approximately 50–60 pages, excluding front matter, references, and appendices. Adjust to the lecturer's limit. If the limit is shorter, compress Chapter II theory and move detailed tables to appendices; do not cut evidence or limitations.

### 1.1 Figure and table conventions

- Number figures by chapter: Figure 4.1, Figure 4.2; tables: Table 5.1, Table 5.2.
- Every figure needs a caption, source note, and an in-text reference.
- Screenshots must show the real application, not mock-ups, unless explicitly labelled as a design mock-up.
- Never place a screenshot without explaining what the user is doing and what the result means.
- Put large raw outputs, full code listings, and exhaustive test logs in appendices; keep the main body analytical.

---

## 2. Front Matter

### 2.1 Cover page

**Purpose:** Identify the report and satisfy institutional submission requirements.

**Must include:** University and faculty, course name and code, report title, group number, four member names and student IDs, lecturer's name, submission date, and any required degree/programme line.

**Questions to answer:** Is the official university template mandatory? Is a specific cover colour, logo, or declaration wording required?

**Evidence required:** Official template or lecturer instruction; current student ID details.

**Suggested structure:** Follow the university template exactly. Use the approved project title consistently on the cover, abstract, and chapter 1.

**Placeholders:**

```text
[UNIVERSITY NAME]
[FACULTY / SCHOOL NAME]
[COURSE CODE — COURSE NAME]
[APPROVED PROJECT TITLE]
Group [GROUP NUMBER]
[MBR 1 FULL NAME] — [STUDENT ID]
[MBR 2 FULL NAME] — [STUDENT ID]
[MBR 3 FULL NAME] — [STUDENT ID]
[MBR 4 FULL NAME] — [STUDENT ID]
Lecturer: [LECTURER NAME]
Submission date: [DATE]
```

### 2.2 Declaration

**Purpose:** Confirm original work and specify each member's contribution, if required.

**Must include:** Statement of originality, signatures/names, date, and any required word about external sources, data, or AI tools.

**Evidence required:** University policy wording; group contribution records.

**Placeholders:**

```text
We declare that this report is our own work except where referenced. [INSERT REQUIRED DECLARATION WORDING].
Member signatures: [NAME / SIGNATURE / DATE] × 4
```

### 2.3 Acknowledgement

**Purpose:** Thank the lecturer, industry contact, dataset provider, or other supporters without overstating their involvement.

**Evidence required:** Names and permissions to name individuals.

**Placeholders:**

```text
We thank [LECTURER / DEPARTMENT] for [SPECIFIC SUPPORT].
We acknowledge the UCI Machine Learning Repository and the dataset creators for the Bank Marketing dataset.
[ADD ONLY GENUINE ACKNOWLEDGEMENTS]
```

### 2.4 Abstract

**Purpose:** Give a self-contained summary of the business problem, method, system, actual findings, and significance in about 250–300 words. No citations, no invented results.

**Must include, in order:**

1. Business problem and context.
2. Objective.
3. Dataset and methodology.
4. System developed.
5. Main actual findings.
6. Business and ISM significance.
7. Scope/limitation sentence.

**Questions to answer:** What problem does the system solve? What data and methods were used? What did the system actually achieve? What should a manager take away? What can the system not do?

**Evidence required:** Verified metrics, app functionality, test result, and one concise business interpretation.

**Suggested paragraph structure:**

- **Paragraph 1:** Banking marketing context and the targeting problem.
- **Paragraph 2:** Dataset, preprocessing, Decision Tree, Random Forest, K-Means, and evaluation protocol.
- **Paragraph 3:** Streamlit DSS and its five functional areas.
- **Paragraph 4:** Actual results (F1, recall, ROC-AUC, cluster differences) and their managerial meaning.
- **Paragraph 5:** Contribution to ISM and limitations.

**Placeholders:**

```text
[WRITE 1–2 SENTENCES ON THE BUSINESS PROBLEM]
This project developed [SYSTEM NAME], a data-driven decision support system using the UCI Bank Marketing dataset ([ROWS] records, [COLUMNS] attributes).
[DESCRIBE PREPROCESSING AND MODELS].
The system provides [DASHBOARD / INDIVIDUAL SCORING / BATCH SCORING / SEGMENTATION / ANALYTICS].
On the untouched test set, the selected [MODEL] achieved F1 [ACTUAL VALUE], recall [ACTUAL VALUE], precision [ACTUAL VALUE], and ROC-AUC [ACTUAL VALUE] at threshold [ACTUAL VALUE].
K-Means produced [N] segments with observed subscription rates ranging from [ACTUAL MIN] to [ACTUAL MAX].
[ONE SENTENCE ON BUSINESS VALUE].
[ONE SENTENCE ON LIMITATIONS AND HUMAN OVERSIGHT].
```

### 2.5 Table of contents, list of figures, list of tables, abbreviations

**Purpose:** Help the reader navigate and satisfy formatting requirements.

**Must include:** Page numbers generated from the final document; figure/table numbers matching captions; abbreviations used at least twice or technical terms needing definition.

**Suggested abbreviations table:**

| Abbreviation | Meaning |
|---|---|
| AUC | Area Under the Curve |
| BI | Business Intelligence |
| CRISP-DM | Cross-Industry Standard Process for Data Mining |
| DSS | Decision Support System |
| EDA | Exploratory Data Analysis |
| F1 | Harmonic mean of precision and recall |
| ISM | Information Systems Management |
| KDD | Knowledge Discovery in Databases |
| KPI | Key Performance Indicator |
| PR-AUC | Area under the Precision–Recall curve |
| ROC | Receiver Operating Characteristic |
| UCI | University of California, Irvine |

**Evidence required:** Final heading list and caption list; update automatically after the last edit.

---

## Chapter 1 — Introduction

**Chapter objective:** Establish the business problem, the need for a decision-support system, the project's measurable objectives, scope, and methodology.

**Approximate allocation:** 5–7 pages.

**Required evidence checklist:** Problem context from credible sources; project scope decisions; objective-to-evidence mapping; methodology diagram or workflow description.

**Expected outcome:** A reader understands why the project exists, what it will deliver, what it will not deliver, and how the work proceeds.

### 1.1 Background of the study

**Purpose:** Explain the banking/marketing context and why customer information and analytical support matter.

**Must explain:** The role of marketing in retail banking; term-deposit campaigns; the cost of untargeted contact; the growth of customer data; why manual analysis is insufficient; the shift from intuition to evidence-based targeting.

**Questions to answer:** Why is term-deposit marketing important to a bank? What decisions do marketing managers make? What makes targeting difficult? What information would improve those decisions? What is the ISM angle rather than a pure ML angle?

**Evidence required:** 2–4 credible references on banking marketing, customer analytics, or DSS/BI; no invented bank statistics. If using an industry statistic, cite it precisely and date it.

**Suggested paragraph structure:** (1) banking context and campaign problem; (2) data growth and analytical opportunity; (3) limitations of current manual practice; (4) project response and ISM relevance.

**Placeholders:**

```text
[EXPLAIN THE BANKING CONTEXT WITH CITATIONS]
[EXPLAIN THE TARGETING PROBLEM]
[EXPLAIN WHY CUSTOMER DATA IS BOTH AN ASSET AND A MANAGEMENT CHALLENGE]
[INTRODUCE THE PROJECT AS A DSS/BI RESPONSE]
```

### 1.2 Problem statement

**Purpose:** State a precise, evidence-based problem that the system addresses.

**Must explain:** Difficulty identifying likely subscribers; inefficient use of campaign capacity; fragmented or manual analysis; lack of a repeatable probability-based ranking; lack of accessible segment and campaign insight; the gap between raw data and managerial action.

**Questions to answer:** What specifically is inefficient or unavailable today? Who experiences the problem? What decision is currently made with poor information? What would improve if the problem were solved? Which claims are based on project observation versus stakeholder evidence?

**Evidence required:** Project brief; stakeholder interview notes if available; dataset evidence of class imbalance and heterogeneous conversion rates. Do not claim a real bank's internal process unless documented.

**Suggested paragraph structure:** (1) decision context; (2) current limitations; (3) consequence; (4) problem statement in one paragraph.

**Placeholders:**

```text
The project addresses the problem of [SPECIFIC DECISION PROBLEM].
Currently, [DESCRIBE OBSERVED OR DOCUMENTED PRACTICE]. This creates [CONSEQUENCE].
The dataset shows [RELEVANT EVIDENCE, e.g., 11.70% positive rate and strongly different segment rates].
Therefore, the project investigates how [DATA MINING + DSS] can support [TARGET DECISION].
```

### 1.3 Project objectives

**Purpose:** Convert the problem into one general objective and measurable specific objectives.

**Suggested general objective:** Develop a data-driven decision support system that predicts term-deposit subscription likelihood, segments customers, and presents analytical evidence to support bank marketing decisions.

**Suggested specific objectives:**

1. Analyse the UCI Bank Marketing dataset and document its quality, distribution, and limitations.
2. Build a reproducible preprocessing and feature-engineering pipeline that excludes post-call leakage.
3. Train and compare Decision Tree and Random Forest classifiers for pre-call subscription prediction.
4. Evaluate models with imbalance-aware metrics and select an operating threshold using training-only evidence.
5. Apply K-Means clustering to identify interpretable customer segments.
6. Develop a Streamlit decision-support application with dashboard, individual, batch, segmentation, and analytics functions.
7. Test the integrated system and evaluate its business value and limitations.

**Evidence required:** Each objective must map to a chapter, artifact, or test. Add an objective–evidence table in the appendix.

**Placeholders:**

```text
General objective: [WRITE ONE SENTENCE]
Specific objective 1: [WRITE MEASURABLE OBJECTIVE] → evidence: [ARTIFACT]
...
```

### 1.4 Research questions

**Purpose:** Frame the analytical investigation.

**Suggested questions:**

- RQ1: Which customer, contact, and campaign-history characteristics are associated with term-deposit subscription?
- RQ2: How well can Decision Tree and Random Forest models rank likely subscribers on unseen data?
- RQ3: What precision–recall trade-off is appropriate for a bank with limited campaign capacity?
- RQ4: What customer segments emerge from K-Means, and how do their observed subscription rates differ?
- RQ5: How can prediction and segmentation outputs be presented in a DSS to support managerial decisions?
- RQ6: What business value and risks arise when data-mining results are embedded in a marketing workflow?

**Evidence required:** Each RQ answered in Chapters 4, 5, 7, or 8; avoid questions the project cannot answer (e.g., causal impact or profit optimisation without cost data).

**Placeholders:** `[REFINE RQ WORDING TO MATCH YOUR LECTURER'S EXPECTATIONS]`

### 1.5 Project scope

**Purpose:** Set boundaries and prevent overclaiming.

**Must explain:**

- **Covers:** UCI Bank Marketing data; pre-call prediction; Decision Tree and Random Forest; K-Means; evaluation; Streamlit DSS; local deployment; testing.
- **Does not cover:** real bank production deployment; live customer data; causal experimentation; profit optimisation without cost/revenue data; automated decision-making; customer contact execution; authentication/role management; database implementation.
- **Users:** bank marketing managers and marketing analysts; system administrator only as an operational role, not an implemented login role.
- **Dataset limitations:** one Portuguese bank, 2008–2010 campaign data, 17 attributes, no year, no cost/revenue, historical behaviour.

**Evidence required:** Phase 6 final summary; README limitations; application documentation.

**Placeholders:**

```text
In scope: [LIST]
Out of scope: [LIST]
Intended users: [LIST]
Dataset boundary: [DESCRIBE]
```

### 1.6 Significance of the project

**Purpose:** Explain why the work matters to different stakeholders.

**Must discuss:** Bank management (better prioritisation and visibility); marketing teams (repeatable ranking, segment insight, faster analysis); customers (less irrelevant contact, responsible use); ISM learning (integration of people, process, data, technology, and decisions).

**Evidence required:** Link each claimed benefit to a system function or documented limitation. Label expected benefits as expected, not measured.

**Placeholders:**

```text
For bank management, the system is expected to [BENEFIT], because [FUNCTION/EVIDENCE].
For marketing teams, [BENEFIT].
For customers, [RESPONSIBLE BENEFIT AND CAVEAT].
For ISM, [LEARNING].
```

### 1.7 Project methodology overview

**Purpose:** Explain the overall workflow and justify it.

**Must explain:** CRISP-DM-style lifecycle or an equivalent phases 1–6 workflow: business understanding → data understanding → preparation → modelling → evaluation → deployment/application → testing. Note that the project used phase-based scripts and artifacts, not an ad hoc notebook-only process.

**Evidence required:** Methodology figure; phase mapping table; command evidence.

**Suggested diagram description:** A left-to-right flow: Business problem → Data collection/understanding → Preprocessing → Classification and clustering → Evaluation/selection → DSS application → Testing and business interpretation.

**Placeholders:**

```text
[INSERT METHODOLOGY FIGURE]
[EXPLAIN WHY CRISP-DM OR YOUR CHOSEN LIFECYCLE FITS]
[EXPLAIN HOW EACH PHASE PRODUCED AN ARTIFACT USED BY THE NEXT PHASE]
```

### 1.8 Report organisation

**Purpose:** Guide the reader through the chapters.

**Suggested structure:** One short paragraph per chapter, emphasising the logical progression from problem to theory, requirements, data, models, system, tests, business discussion, and conclusion.

**Placeholders:** `[WRITE ONE SENTENCE PER CHAPTER]`

---

## Chapter 2 — Theoretical Background and Literature Review

**Chapter objective:** Build the academic foundation for treating the project as an ISM decision-support system, not only a model-building exercise.

**Approximate allocation:** 8–10 pages.

**Required evidence checklist:** Credible sources for ISM, DSS, BI, data mining, algorithms, evaluation, segmentation, and business value; a related-studies table with at least 3–5 entries; conceptual framework figure.

**Expected outcome:** The reader can explain why the system is a DSS/BI artifact and understands the methods well enough to judge the implementation.

### 2.1 Overview of Information Systems Management

**Purpose:** Define ISM and connect it to the project.

**Must explain:** IS as a sociotechnical system; the five components (people, hardware, software, data, procedures); management of information resources; information quality; systems supporting operations, management, and strategy.

**Questions to answer:** What is an information system? Why is management of information systems more than software? Which IS components appear in this project? What would fail if one component were missing?

**Evidence required:** ISM textbook or peer-reviewed source; a five-component table applied to the project.

**Suggested paragraph structure:** Definition → components → management perspective → application to the bank marketing system.

**Placeholders:**

```text
[DEFINE ISM WITH CITATION]
[EXPLAIN THE FIVE COMPONENTS]
[APPLY EACH COMPONENT TO THE PROJECT]
```

### 2.2 Information systems in the banking industry

**Purpose:** Explain how banking uses information systems and why data-intensive marketing is a natural ISM setting.

**Must explain:** Core banking, CRM, campaign management, channels, analytics, reporting, regulation, data quality, and customer trust. Avoid unsupported claims about a specific bank.

**Evidence required:** 1–2 credible banking-IS/CRM sources; dataset context from Moro et al. (2014).

**Placeholders:**

```text
[DESCRIBE BANKING INFORMATION SYSTEMS]
[EXPLAIN WHERE MARKETING ANALYTICS FITS]
[CONNECT TO THE DATASET AND PROJECT]
```

### 2.3 Decision Support Systems (DSS)

**Purpose:** Establish the core theoretical lens.

**Must explain:** Definition and characteristics; components (data management, model management, user interface, knowledge/users); semi-structured decisions; what-if and evidence-based support; DSS vs automation; human judgement.

**Questions to answer:** Why is campaign targeting semi-structured? How does the system support rather than replace a manager? Which DSS components are present? What decisions remain human?

**Evidence required:** DSS source (e.g., Power, 2002; Sharda et al., 2020); mapping table from DSS component to project artifact.

**Suggested paragraph structure:** DSS definition → components → decision type → project mapping → boundary of automation.

**Placeholders:**

```text
[DEFINE DSS]
[EXPLAIN DSS COMPONENTS]
[EXPLAIN WHY TARGETING IS SEMI-STRUCTURED]
[SHOW HOW THE PROJECT IMPLEMENTS EACH DSS COMPONENT]
```

### 2.4 Business Intelligence (BI)

**Purpose:** Distinguish BI reporting/analytics from DSS and data mining.

**Must explain:** BI definition; architecture and workflow (source data → integration → storage → analysis → presentation); dashboards, KPIs, self-service analytics; BI as a management capability; relationship to DSS.

**Questions to answer:** Which parts of the application are BI? Which are data mining? Where does BI end and DSS begin? How do dashboards support monitoring versus prediction?

**Evidence required:** BI source (e.g., Chen et al., 2012); screenshot references for dashboard and analytics.

**Suggested paragraph structure:** BI definition → workflow → dashboard role → relationship with DSS → project examples.

**Placeholders:**

```text
[DEFINE BI]
[DESCRIBE THE BI WORKFLOW]
[EXPLAIN THE DASHBOARD AND ANALYTICS AS BI]
[CONTRAST BI WITH DATA MINING AND DSS]
```

### 2.5 Data mining

**Purpose:** Define data mining and place it within knowledge discovery.

**Must explain:** Data mining as extraction of non-obvious, potentially useful patterns; KDD/CRISP-DM process; supervised vs unsupervised learning; classification and clustering; banking applications; the difference between description, prediction, and causation.

**Evidence required:** KDD/CRISP-DM source; algorithm sources; clear definition of the project's task.

**Placeholders:**

```text
[DEFINE DATA MINING]
[DESCRIBE THE KDD OR CRISP-DM PROCESS]
[EXPLAIN CLASSIFICATION AND CLUSTERING]
[EXPLAIN WHY THE PROJECT USES BOTH]
```

### 2.6 Machine learning techniques used

**Purpose:** Explain the theory, configuration, strengths, weaknesses, and fit of each algorithm.

**Must include:**

- **Decision Tree:** recursive partitioning, impurity (Gini/entropy), depth/leaf controls, interpretability, instability, overfitting.
- **Random Forest:** bootstrap aggregation, random feature subsets, variance reduction, feature importance, reduced interpretability, computational cost.
- **K-Means:** centroid objective, distance metric, scaling requirement, k selection, spherical-cluster assumption, sensitivity to initialization, descriptive use.

**Questions to answer:** Why these algorithms? What assumptions do they make? What are their business trade-offs? How were they configured in this project?

**Evidence required:** Algorithm citations; actual parameter tables from Phase 3/4.

**Suggested table:**

| Method | Learning type | Key idea | Actual configuration | Strengths | Limitations | Project role |
|---|---|---|---|---|---|---|
| Decision Tree | Supervised | [FILL] | [FILL] | [FILL] | [FILL] | Interpretable baseline |
| Random Forest | Supervised ensemble | [FILL] | [FILL] | [FILL] | [FILL] | Selected ranking model |
| K-Means | Unsupervised | [FILL] | [FILL] | [FILL] | [FILL] | Descriptive segmentation |

**Placeholders:** `[EXPLAIN EACH ALGORITHM IN 1–2 PARAGRAPHS WITH CITATIONS]`

### 2.7 Model evaluation concepts

**Purpose:** Justify the evaluation approach for an imbalanced classification problem and a clustering problem.

**Must explain:** Accuracy; precision; recall; F1; confusion matrix; ROC-AUC; precision–recall curve and average precision; class imbalance; threshold selection; lift; silhouette score; inertia.

**Include formulas where relevant:**

- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 × (Precision × Recall) / (Precision + Recall)
- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Silhouette compares within-cluster distance to nearest-cluster distance; range roughly −1 to 1.

**Questions to answer:** Why is accuracy misleading here? Why report PR-AUC? Why is threshold a business choice? What does a modest silhouette mean?

**Evidence required:** Evaluation sources; actual metric table from Phase 3/4.

**Placeholders:**

```text
[EXPLAIN EACH METRIC AND WHY IT MATTERS]
[EXPLAIN THE 88.30% MAJORITY-CLASS BASELINE]
[EXPLAIN THE PRECISION–RECALL TRADE-OFF]
[EXPLAIN SILHOUETTE AND INERTIA]
```

### 2.8 Customer segmentation in banking

**Purpose:** Explain why segmentation is useful and how it complements prediction.

**Must explain:** Segmentation bases (demographic, behavioural, value, lifecycle); descriptive vs predictive segmentation; targeting, personalisation, resource allocation; limitations of K-Means segments; ethical use.

**Evidence required:** Segmentation literature; actual cluster profile table.

**Placeholders:**

```text
[EXPLAIN SEGMENTATION CONCEPTS]
[EXPLAIN HOW BANKS USE SEGMENTS]
[EXPLAIN WHY THIS PROJECT USES K-MEANS]
[EXPLAIN WHY SEGMENTS ARE DESCRIPTIVE, NOT CAUSAL]
```

### 2.9 Business value of information systems

**Purpose:** Connect IS investment to managerial and organisational value.

**Must discuss:** Operational efficiency; cost reduction; improved decision quality; customer understanding; marketing effectiveness; competitive advantage; data-driven culture; risks and governance.

**Evidence required:** IS/business-value sources; explicit separation of expected benefits from measured results.

**Placeholders:**

```text
[EXPLAIN THE VALUE MECHANISM, NOT JUST A LIST OF BENEFITS]
[IDENTIFY WHICH BENEFITS ARE MEASURABLE WITH AVAILABLE DATA]
[IDENTIFY WHICH REMAIN EXPECTED/UNVERIFIED]
```

### 2.10 Related studies and existing systems

**Purpose:** Position the project against prior work and identify its contribution.

**Must include at least 3–5 studies or credible systems.** For each: author/year, objective, dataset, method, findings, limitations, relevance.

**Suggested table:**

| Study | Objective | Dataset/context | Method | Main findings | Limitations | Relevance to this project |
|---|---|---|---|---|---|---|
| [AUTHOR, YEAR] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |
| [AUTHOR, YEAR] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |
| [AUTHOR, YEAR] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |
| [AUTHOR, YEAR] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |
| [AUTHOR, YEAR] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |

**Verified starting point:** Moro, Cortez, and Rita (2014) introduced a data-driven approach to bank telemarketing using a Portuguese bank dataset. Read the paper and record its exact dataset, methods, metrics, and limitations; do not rely on this outline as a summary of its findings.

**Research directions for additional studies:** bank telemarketing prediction, class imbalance in financial marketing, uplift modelling, customer segmentation in retail banking, DSS for campaign management, explainable AI in banking, and CRISP-DM applications.

**Placeholders:** `[ADD ACADEMIC REFERENCE HERE]` for every claim.

### 2.11 Conceptual framework

**Purpose:** Present the project's logic in one diagram and explain each link.

**Suggested chain:**

```text
Bank customer data
  → Data preparation and feature engineering
  → Data mining / machine learning
      → Classification (subscription probability)
      → Clustering (customer segments)
  → Evaluation and threshold selection
  → BI dashboard and DSS interface
  → Managerial interpretation and campaign decision
  → Potential business value
```

**Must explain:** Feedback loops (monitoring, retraining, user feedback); human oversight; the difference between prediction and decision; where business value is realised.

**Evidence required:** A diagram created by the group, not copied without attribution; a short explanation of every arrow.

**Suggested figure caption:** “Figure 2.1: Conceptual framework linking bank customer data, data mining, BI presentation, and managerial decision support.”

**Placeholders:**

```text
[INSERT CONCEPTUAL FRAMEWORK DIAGRAM]
[EXPLAIN EACH COMPONENT]
[EXPLAIN EACH RELATIONSHIP AND FEEDBACK LOOP]
```

---

## Chapter 3 — System Analysis and Requirements

**Chapter objective:** Define the business/system problem, proposed solution, stakeholders, requirements, architecture, and feasibility before implementation.

**Approximate allocation:** 6–7 pages.

**Required evidence checklist:** Current-process description or validated assumption; stakeholder list; functional/non-functional requirements; use-case diagram; IPO model; feasibility discussion; requirements traceability.

**Expected outcome:** The reader can see that the implemented application responds to explicit requirements, not arbitrary features.

### 3.1 Overview of the existing business problem

**Purpose:** Summarise the organisational context and decision gap.

**Must explain:** Who makes campaign decisions; what information they need; what is difficult today; why a DSS is appropriate. Mark any process description that is assumed rather than observed.

**Evidence required:** Project brief; interview notes if available; clear “assumption” labels otherwise.

**Placeholders:**

```text
[DESCRIBE THE DECISION CONTEXT]
[DESCRIBE THE CURRENT INFORMATION GAP]
[STATE WHICH PARTS ARE EVIDENCED VS ASSUMED]
```

### 3.2 Existing process and its limitations

**Purpose:** Analyse the current workflow and justify change.

**Must explain:** Data sources, manual steps, spreadsheet analysis, reporting delays, inconsistent targeting, inability to rank customers, lack of segment view, limited reproducibility.

**Questions to answer:** What happens today, step by step? Where is time lost? Where do errors occur? Which limitations were confirmed by a stakeholder?

**Evidence required:** Process description; ideally an interview or observation note; otherwise label as a reasoned assumption from the project brief.

**Suggested process table:**

| Step | Current activity | Input | Output | Limitation |
|---|---|---|---|---|
| 1 | [FILL] | [FILL] | [FILL] | [FILL] |
| 2 | [FILL] | [FILL] | [FILL] | [FILL] |

### 3.3 Proposed system

**Purpose:** Describe the solution at a business level before technical detail.

**Must explain:** What the system does; six pages; how it supports decisions; what remains manual; local deployment boundary.

**Placeholders:**

```text
The proposed system is [NAME], a local Streamlit-based DSS that [PURPOSE].
It provides [FIVE CAPABILITIES].
It supports but does not automate [DECISIONS].
```

### 3.4 System objectives and expected benefits

**Purpose:** Translate project objectives into system-level goals.

**Must include:** A traceable table linking business need → system objective → feature → evidence.

**Suggested table:**

| Business need | System objective | Feature | Evidence |
|---|---|---|---|
| Prioritise likely subscribers | Provide probability ranking | Individual/Batch Prediction | [SCREENSHOT / TEST] |
| Understand customer groups | Present segments | Customer Segmentation | [SCREENSHOT] |
| Monitor campaign patterns | Provide filtered analytics | Dashboard/Analytics | [SCREENSHOT] |

### 3.5 Stakeholder identification

**Purpose:** Identify users and their needs.

**Must include:**

- **Bank marketing manager:** campaign planning, prioritisation, budget/capacity decisions, interpretation.
- **Marketing analyst:** data exploration, scoring, segment analysis, exporting results.
- **System administrator (operational role only):** artifact/environment maintenance; no implemented login or role control.
- **Data owner/governance (supporting stakeholder):** data quality, privacy, responsible use.
- **Customer (indirect stakeholder):** receives more relevant or less irrelevant contact; rights and fairness.

**Evidence required:** Stakeholder table; interview notes if available; otherwise role-based assumptions clearly labelled.

**Suggested table:**

| Stakeholder | Role | Needs | System interaction | Evidence source |
|---|---|---|---|---|
| Marketing manager | Decision-maker | Ranking, insight, confidence | Dashboard, prediction, analytics | [INTERVIEW/ASSUMPTION] |
| Marketing analyst | Operational user | Data exploration, batch scoring | Filters, batch upload, download | [INTERVIEW/ASSUMPTION] |

### 3.6 Functional requirements

**Purpose:** Specify what the system must do.

**Suggested requirement groups and IDs:**

- **FR-01 Data analysis:** load the real dataset and display summary/distribution information.
- **FR-02 Dashboard filtering:** filter by job, education, marital status, contact, and age; update KPIs/charts.
- **FR-03 Individual prediction:** accept 15 pre-call fields; return probability, threshold decision, and interpretation.
- **FR-04 Batch prediction:** validate CSV, score rows, show summary, export results.
- **FR-05 Input validation:** reject missing columns, invalid types, invalid binary values, and out-of-range values with clear messages.
- **FR-06 Segmentation:** display real K-Means cluster assignments, profiles, sizes, and observed rates.
- **FR-07 Marketing analytics:** compare observed rates by customer/campaign dimensions with minimum group size.
- **FR-08 Reporting:** provide downloadable batch output and segment profile output where implemented.
- **FR-09 Provenance:** display model, threshold, dataset, and duration-exclusion information.

**Evidence required:** A traceability matrix from requirement to implementation and test. Do not list features that do not exist.

**Suggested table:**

| ID | Requirement | Priority | Implementation | Test evidence | Status |
|---|---|---|---|---|---|
| FR-01 | [FILL] | Must | [PAGE/MODULE] | [TEST ID] | Implemented |

### 3.7 Non-functional requirements

**Purpose:** Define quality attributes and constraints.

**Must cover:** Usability; reliability; performance; security; maintainability; scalability; data quality; accessibility; portability; auditability.

**Important:** Do not invent response-time targets or security certifications. State realistic local-system expectations and note what was not tested.

**Suggested table:**

| ID | Quality attribute | Requirement | How addressed | Evidence / limitation |
|---|---|---|---|---|
| NFR-01 | Usability | Clear navigation and labels | Six-page sidebar, responsive layout | UI checks |
| NFR-02 | Reliability | Fail clearly on missing artifacts | `check_required_artifacts()` | Tests |
| NFR-03 | Security | No secrets; CSV only; 50 MB limit | Config and security tests | [EVIDENCE] |
| NFR-04 | Performance | Interactive local use | Cached data, saved artifacts | No formal load test |
| NFR-05 | Maintainability | Centralized components and tests | Theme/charts/filters modules | [EVIDENCE] |

### 3.8 System architecture

**Purpose:** Explain the logical and physical structure.

**Must explain:** Presentation layer (Streamlit pages), component layer (theme/charts/filters), application/service layer (`src/app_utils.py`), artifact/data layer (CSV/joblib), model layer (preprocessing, Random Forest, K-Means). No database and no external API.

**Suggested diagram description:** A layered diagram with arrows from raw CSV and saved models into validation/preprocessing, then prediction/segmentation, then Streamlit UI, then user decisions.

**Evidence required:** `reports/phase6/system_architecture.md`; a redrawn diagram with your own labels.

**Placeholders:** `[INSERT SYSTEM ARCHITECTURE DIAGRAM]` and `[EXPLAIN EACH LAYER AND INTERFACE]`.

### 3.9 Use case diagram

**Purpose:** Show actors and system interactions.

**Suggested actors:** Marketing Manager, Marketing Analyst, System Administrator (operational), Data/Governance Officer (supporting).

**Suggested use cases:** View dashboard; filter customer view; score individual customer; upload and score batch; download predictions; view segments; view marketing analytics; inspect model/provenance; maintain artifacts (admin, outside UI).

**Relationships:** Manager includes prediction and analytics; Analyst includes dashboard, batch, segmentation, export; Admin maintains model/data artifacts; all users rely on validation and provenance.

**Important:** The application has no authentication or role enforcement. Present roles as user categories, not implemented access-control roles.

**Placeholders:** `[INSERT USE CASE DIAGRAM]`; `[EXPLAIN EACH ACTOR AND USE CASE]`.

### 3.10 Input–Process–Output (IPO) model

**Purpose:** Summarise the system transformation clearly.

**Suggested table:**

| Component | Content |
|---|---|
| Inputs | Raw customer record or CSV; saved preprocessing pipeline; Random Forest; K-Means; threshold; filters |
| Processes | Validation; feature engineering; transformation; probability scoring; threshold decision; cluster assignment; aggregation |
| Outputs | Probability; Yes/No decision; batch CSV; KPIs; charts; segment profiles; warnings/errors |

**Evidence required:** Data-flow description consistent with Chapter 6.

### 3.11 Feasibility analysis

**Purpose:** Assess whether the project is viable.

**Must discuss:**

- **Technical:** Python/scikit-learn/Streamlit available; local execution; saved artifacts; no GPU requirement; limitations in concurrency and production security.
- **Economic:** open-source libraries; no paid API; no licence fee for the dataset (CC BY 4.0); development effort is student time. Do not invent currency costs or ROI.
- **Operational:** intended users can use a browser-based app; training and trust required; human oversight; local deployment limits; data governance required for real use.

**Evidence required:** Dependency list, licence, deployment notes; cost data only if provided by a real stakeholder.

**Placeholders:**

```text
Technical feasibility: [EVIDENCE]
Economic feasibility: [EVIDENCE; NO INVENTED COSTS]
Operational feasibility: [EVIDENCE]
Overall recommendation: [CONDITIONAL GO / PILOT]
```

---

## Chapter 4 — Dataset Understanding and Preprocessing

**Chapter objective:** Document the real dataset, evidence of quality, preprocessing decisions, feature engineering, split, and leakage controls.

**Approximate allocation:** 7–8 pages.

**Required evidence checklist:** Dataset source and licence; data dictionary; EDA figures/tables; quality checks; preprocessing summary; feature dictionary; split evidence; duration-exclusion explanation.

**Expected outcome:** The reader can reproduce the data preparation logic and understands why each decision was made.

### 4.1 Dataset introduction

**Purpose:** Introduce the dataset and its role in the project.

**Must explain:** UCI Bank Marketing dataset; direct phone campaigns; term-deposit target; 45,211 records and 17 attributes; one Portuguese bank; 2008–2010 context.

**Placeholders:** `[INTRODUCE DATASET WITH CITATION]`

### 4.2 Dataset source and description

**Purpose:** Provide provenance and usage conditions.

**Must include:** UCI URL; citation; CC BY 4.0 licence; file name; semicolon delimiter; 45,211 × 17; 4,610,348 bytes; target definition; checksum; note that other datasets in `data/raw/` are not the computational source.

**Verified citation:** Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

**Placeholders:**

```text
Source URL: [VERIFY]
Licence: [VERIFY AT SUBMISSION]
File: data/raw/bank-full.csv
Dimensions: [VERIFY]
SHA-256: [VERIFY]
```

### 4.3 Data dictionary

**Purpose:** Define every attribute and its business meaning.

**Must include:** Attribute, type, description, example, business meaning, modelling role. Include `duration` as excluded and explain why.

**Suggested table:**

| Attribute | Type | Description | Example | Business meaning | Role |
|---|---|---|---|---|---|
| age | integer | Client age in years | 42 | [FILL] | Model input |
| job | categorical | Occupation | management | [FILL] | Model input |
| marital | categorical | Marital status | married | [FILL] | Model input |
| education | categorical | Education level | tertiary | [FILL] | Model input |
| default | binary | Credit default | no | [FILL] | Model input |
| balance | integer | Average yearly balance (EUR) | 1,234 | [FILL] | Model input |
| housing | binary | Housing loan | yes | [FILL] | Model input |
| loan | binary | Personal loan | no | [FILL] | Model input |
| contact | categorical | Contact channel | cellular | [FILL] | Model input |
| day | integer | Last contact day of month | 15 | [FILL] | Model input |
| month | categorical | Last contact month | may | [FILL] | Model input |
| duration | integer | Last call duration (seconds) | 180 | Post-call information | **Excluded** |
| campaign | integer | Contacts in current campaign | 2 | [FILL] | Model input |
| pdays | integer | Days since previous contact; −1 = never | −1 | [FILL] | Transformed |
| previous | integer | Contacts before this campaign | 0 | [FILL] | Model input |
| poutcome | categorical | Previous campaign outcome | unknown | [FILL] | Model input |
| y | binary target | Term-deposit subscription | no | Business outcome | Target |

**Evidence required:** `data/raw/bank-names.txt`; `feature_dictionary.csv`; actual file.

### 4.4 Exploratory data analysis

**Purpose:** Describe the data and identify patterns relevant to modelling.

**Must include:** Structure; numerical statistics; categorical distributions; target imbalance; demographic analysis; campaign characteristics; correlation cautions.

**Actual verified evidence to insert:** 45,211 rows; 7 numeric and 9 categorical variables; 0 missing; 0 duplicates; 52,124 unknown cells; 5,289 positives; 39,922 negatives; 7.55:1 imbalance; majority baseline 88.30%; `pdays=-1` for 36,954 records (81.74%).

**Suggested tables/figures:**

- Table 4.x: dataset summary.
- Table 4.x: numerical descriptive statistics.
- Figure 4.x: target distribution.
- Figure 4.x: age distribution.
- Figure 4.x: subscription rate by job, age group, education, contact, previous outcome.
- Figure 4.x: correlation heatmap with caution.

**Placeholders:** `[INSERT ACTUAL EDA TABLE/FIGURE]`; `[EXPLAIN THE BUSINESS MEANING, NOT ONLY THE NUMBER]`.

### 4.5 Data quality assessment

**Purpose:** Demonstrate that data limitations were investigated rather than ignored.

**Must explain:** Missing values; `unknown` categories; duplicate rows; `pdays=-1` sentinel; outliers; inconsistent values; class imbalance.

**Actual evidence:** 0 missing cells; 0 duplicates; 52,124 unknown values, mostly `poutcome` 36,959 and `contact` 13,020; 36,954 `pdays=-1`; negative balances 3,766 (8.33%); outliers retained.

**Important:** Explain that `unknown` is treated as a category, not silently imputed, because deletion would remove large non-random groups.

**Placeholders:** `[EXPLAIN EACH QUALITY ISSUE AND DECISION]`

### 4.6 Data preprocessing

**Purpose:** Document the actual transformations.

**Must explain:** No row deletion; categorical unknowns retained; binary mapping; `pdays` transformation; numeric scaling; one-hot encoding; `handle_unknown='ignore'`; fit on training data only; 59 output columns.

**Actual evidence:** 19 engineered inputs → 6 scaled numeric + 5 binary + 48 one-hot = 59; `StandardScaler`; `OneHotEncoder`; no missing/non-finite values after transformation.

**Placeholders:** `[DESCRIBE EACH PREPROCESSING STEP]`; `[INSERT PIPELINE DIAGRAM OR TABLE]`.

### 4.7 Feature engineering

**Purpose:** Explain created features and their business rationale.

**Must include:**

- `age_group`: captures non-linear age effects.
- `has_previous_contact`: removes `pdays=-1` ambiguity.
- `pdays_since_previous_contact`: recency without sentinel.
- `previous_campaign_success`: warm-lead flag from prior success.
- `contact_frequency_group`: groups campaign intensity.
- Binary mapping for `default`, `housing`, `loan`.

**Evidence required:** `feature_dictionary.csv`; Phase 2 summary; examples.

**Placeholders:** `[EXPLAIN EACH FEATURE AND WHY IT MAY MATTER]`.

### 4.8 Training and testing split

**Purpose:** Document the evaluation split and preserve reproducibility.

**Must include:** 80/20 stratified split; `random_state=42`; 36,168 train / 9,043 test; train positives 4,231 (11.70%); test positives 1,058 (11.70%); test set untouched during tuning.

**Placeholders:** `[INSERT SPLIT TABLE]`; `[EXPLAIN WHY STRATIFICATION MATTERS]`.

### 4.9 Data leakage prevention

**Purpose:** Prove that the model is genuinely pre-call and that evaluation is honest.

**Must explain:** `duration` is recorded after the call; it is excluded from the 19 inputs and 59 model features; it is absent from the app form and batch requirements; it is dropped if supplied; K-Means also excludes `duration` and `y`. Distinguish any exploratory mention of duration from deployed prediction.

**Important:** Do not claim the project uses duration in prediction. Do not claim the test set was used for tuning.

**Placeholders:**

```text
[EXPLAIN POST-CALL LEAKAGE]
[SHOW WHERE duration IS EXCLUDED: PREPROCESSING, MODEL, APP, BATCH]
[EXPLAIN HOW THE TEST SET WAS PROTECTED]
```

### 4.10 Chapter summary

**Purpose:** Summarise the data foundation and transition to modelling.

**Suggested content:** 45,211 customers; 11.70% positive; 19 inputs → 59 features; no leakage; 80/20 split; key business signals; limitations carried forward.

**Placeholders:** `[WRITE 1 PARAGRAPH]`

---

## Chapter 5 — Data-Mining Methodology and Model Development

**Chapter objective:** Explain how the classifiers and clustering model were built, evaluated, optimized, and selected using actual evidence.

**Approximate allocation:** 9–10 pages.

**Required evidence checklist:** Algorithm configurations; training procedure; baseline and optimized metrics; confusion matrices; ROC/PR curves; threshold analysis; K-Means selection and profiles; limitations.

**Expected outcome:** The reader can judge the modelling choices and understand why Random Forest with threshold 0.20 was selected.

### 5.1 Overall data-mining workflow

**Purpose:** Show the modelling pipeline from processed data to selected artifacts.

**Must explain:** Input matrices; training-only tuning; cross-validation; threshold selection; untouched test evaluation; artifact saving; K-Means as a separate unsupervised workflow.

**Placeholders:** `[INSERT MODELLING WORKFLOW FIGURE]`

### 5.2 Classification problem definition

**Purpose:** Define the supervised learning task precisely.

**Must explain:** Binary target; positive class `yes`; 59 features; pre-call setting; probability output; threshold decision; business meaning of FP/FN.

**Placeholders:** `[DEFINE X, y, positive class, and decision rule]`

### 5.3 Decision Tree implementation

**Purpose:** Document the interpretable baseline and optimized tree.

**Must explain:** Recursive partitioning; Gini; depth/leaf controls; class weighting; baseline configuration; optimized configuration; strengths/limitations.

**Actual configurations to verify:** Phase 3 baseline `max_depth=8`, `min_samples_leaf=25`, `min_samples_split=2`, class-weighted. Phase 4 optimized `criterion=gini`, `max_depth=10`, `min_samples_leaf=50`, `min_samples_split=2`, `class_weight=balanced`; 80 randomized candidates; 5-fold CV; average precision.

**Evidence required:** `reports/phase3/decision_tree_report.txt`; `reports/phase3/decision_rules.csv`; Phase 4 optimized results; confusion matrix.

**Placeholders:** `[EXPLAIN CONFIGURATION AND WHY]`; `[INSERT ACTUAL TREE/REPORT EVIDENCE]`.

### 5.4 Random Forest implementation

**Purpose:** Document the selected ensemble model.

**Must explain:** Bagging, random feature subsets, majority/averaged probability, variance reduction, feature importance, cost, interpretability limits.

**Actual configuration to verify:** Phase 3 baseline `n_estimators=200`, `min_samples_leaf=5`, `max_depth=None`, class-weighted; Phase 4 optimized `n_estimators=400`, `max_depth=18`, `min_samples_split=5`, `min_samples_leaf=10`, `max_features=0.3`, `class_weight=None`; 36 candidates; 5-fold CV; average precision; search time about 255.3 s in the recorded run.

**Evidence required:** `reports/phase3/random_forest_report.txt`; `feature_importance.csv`; metadata; confusion matrix.

**Placeholders:** `[EXPLAIN CONFIGURATION AND WHY]`; `[INSERT FEATURE IMPORTANCE FIGURE]`.

### 5.5 Model evaluation and comparison

**Purpose:** Compare baseline and optimized models with imbalance-aware evidence.

**Must include:** Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices, ROC/PR curves. Explain why accuracy is not the selection criterion.

**Verified seed values (confirm by rerun):**

| Stage | Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 3 baseline | Decision Tree | 0.50 | 0.8284 | 0.3566 | 0.5803 | 0.4417 | 0.7787 | 0.3880 |
| Phase 3 baseline | Random Forest | 0.50 | 0.8703 | 0.4531 | 0.5246 | 0.4862 | 0.8031 | 0.4484 |
| Phase 4 optimized | Decision Tree | 0.73 | 0.8756 | 0.4704 | 0.5028 | 0.4861 | 0.7795 | 0.4178 |
| Phase 4 optimized | Random Forest | 0.20 | 0.8705 | 0.4544 | 0.5321 | 0.4902 | 0.8046 | 0.4557 |

**Random Forest test confusion matrix:** TN 7,309; FP 676; FN 495; TP 563; predicted positives 1,239.

**Decision Tree optimized confusion matrix:** TN 7,386; FP 599; FN 526; TP 532; predicted positives 1,131.

**Evidence required:** `classification_comparison.csv`; `optimized_model_results.csv`; confusion matrix figures; ROC and PR figures.

**Placeholders:** `[INSERT TABLE AND FIGURES]`; `[INTERPRET EACH METRIC FOR A MANAGER]`.

### 5.6 Hyperparameter optimization

**Purpose:** Explain how parameters were selected without test leakage.

**Must explain:** RandomizedSearchCV; search spaces; 5-fold stratified CV; `average_precision` scoring; training-only data; candidate counts; selected parameters; computational cost.

**Placeholders:**

```text
Search method: [VERIFY]
CV: [VERIFY]
Scoring: [VERIFY]
Search space: [INSERT TABLE]
Selected parameters: [INSERT TABLE]
```

### 5.7 Threshold selection

**Purpose:** Explain why 0.20 was chosen and how it changes marketing decisions.

**Must explain:** OOF predictions; maximum F1; tie-break toward recall; test set not used; lower threshold increases recall and contact volume; threshold is model-specific and not a universal business rule; no cost data means 0.20 is F1-oriented, not profit-optimal.

**Verified OOF point:** threshold 0.20; precision 0.4435; recall 0.5282; F1 0.4821; predicted positives 5,040.

**Placeholders:** `[INSERT THRESHOLD TABLE/FIGURE]`; `[EXPLAIN THE BUSINESS TRADE-OFF]`.

### 5.8 Final classification model selection

**Purpose:** Justify the selected model.

**Must explain:** Random Forest had strongest OOF F1 and average precision; test performance confirmed without being used for selection; Decision Tree remains more interpretable; Random Forest offers better ranking and PR-AUC; trade-offs.

**Placeholders:** `[WRITE SELECTION ARGUMENT WITH ACTUAL EVIDENCE]`.

### 5.9 K-Means customer segmentation

**Purpose:** Document the unsupervised methodology and business interpretation.

**Must explain:** Concept; 12 input features; scaling/encoding; k search 2–10; elbow; silhouette; minimum 2% cluster share; selected k=4; cluster profiles; PCA only for display; no target/duration in clustering.

**Verified results:**

| Cluster | Customers | Share | Mean age | Median balance | Top job | Previous contact | Observed rate |
|---|---:|---:|---:|---:|---|---:|---:|
| 0 | 11,833 | 32.72% | 52.37 | €529 | blue-collar | 5.97% | 10.39% |
| 1 | 890 | 2.46% | 43.03 | €12,054.50 | management | 18.65% | 14.49% |
| 2 | 5,696 | 15.75% | 38.32 | €538 | management | 100.00% | 21.01% |
| 3 | 17,749 | 49.07% | 33.96 | €341 | blue-collar | 0.08% | 9.44% |

**Cluster quality:** inertia 150,512.02; training silhouette 0.1674; held-out silhouette 0.1697 (descriptive check).

**Evidence required:** `cluster_profiles.csv`; `clustering_metrics.csv`; `elbow_method.png`; `silhouette_scores.png`; `customer_clusters.png`.

**Placeholders:** `[INSERT FIGURES/TABLES]`; `[INTERPRET EACH SEGMENT]`.

### 5.10 Model limitations

**Purpose:** State technical and methodological constraints honestly.

**Must discuss:** Class imbalance; modest Random Forest gain; threshold not profit-optimal; preprocessing fitted before CV; OOF threshold is not a fully independent holdout; feature importance is not causal; K-Means assumes spherical clusters and modest silhouette; historical data; no cost data; no calibration.

**Placeholders:** `[EXPLAIN EACH LIMITATION AND ITS CONSEQUENCE]`.

### 5.11 Chapter summary

**Purpose:** Summarise modelling evidence and transition to system design.

**Placeholders:** `[WRITE 1–2 PARAGRAPHS]`.

---

## Chapter 6 — System Design and Implementation

**Chapter objective:** Explain how the DSS was designed, built, integrated, and presented to users.

**Approximate allocation:** 8–9 pages.

**Required evidence checklist:** Architecture diagram; technology stack; module table; page screenshots; data/model flow; storage design; integration checks; UI/UX evidence.

**Expected outcome:** The reader can see how the saved models and data become a usable decision-support application.

### 6.1 System overview

**Purpose:** Describe the application at a high level.

**Must explain:** Local Streamlit DSS; six pages; real artifacts; no retraining at startup; users; scope.

**Placeholders:** `[WRITE SYSTEM OVERVIEW]`.

### 6.2 System architecture diagram

**Purpose:** Visualise components and interfaces.

**Must explain:** Presentation, components, application utilities, artifacts, models, data. Use your own diagram; cite the architecture report if adapted.

**Placeholders:** `[INSERT DIAGRAM]`; `[EXPLAIN EACH COMPONENT]`.

### 6.3 Technology stack

**Purpose:** List and justify technologies.

**Suggested table:**

| Layer | Technology | Version | Purpose | Justification |
|---|---|---|---|---|
| Language | Python | 3.14.6 in recorded environment | Analysis and app | [FILL] |
| Data | pandas, NumPy | 2.3.3 / 2.3.3 | Data handling | [FILL] |
| ML | scikit-learn | 1.7.2 | Models and preprocessing | [FILL] |
| App | Streamlit | 1.62.0 | Web UI | [FILL] |
| Charts | Plotly | 6.9.0 | Interactive visuals | [FILL] |
| Persistence | joblib | 1.5.2 | Model artifacts | [FILL] |
| Testing | pytest | 9.1.1 | Automated tests | [FILL] |

**Important:** Versions must match the final environment; verify with `pip freeze` or package queries.

### 6.4 Application structure and modules

**Purpose:** Explain code organization and separation of concerns.

**Suggested table:**

| Path/module | Responsibility |
|---|---|
| `app/Home.py` | Landing, artifact status, model summary |
| `app/pages/1_Executive_Dashboard.py` | Filtered KPIs and campaign charts |
| `app/pages/2_Customer_Prediction.py` | Individual form and result |
| `app/pages/3_Batch_Prediction.py` | Upload, validation, scoring, download |
| `app/pages/4_Customer_Segmentation.py` | K-Means views and profiles |
| `app/pages/5_Marketing_Analytics.py` | Tabs and observed rates |
| `app/components/theme.py` | Design tokens/components |
| `app/components/charts.py` | Plotly builders |
| `app/components/filters.py` | Sidebar filters |
| `src/app_utils.py` | Data/model logic and validation |

**Placeholders:** `[EXPLAIN MODULE BOUNDARIES AND WHY THEY MATTER]`.

### 6.5 Executive Dashboard implementation

**Purpose:** Explain the dashboard's decision support role.

**Must explain:** Filters; KPIs; subscription distribution; age/job/education; campaign performance; non-causal caveats; empty states.

**Evidence required:** Dashboard screenshot; filter screenshot; chart list; test evidence.

**Placeholders:** `[INSERT SCREENSHOT]`; `[EXPLAIN USER TASK AND OUTPUT]`.

### 6.6 Individual Customer Prediction implementation

**Purpose:** Explain the pre-call scoring workflow.

**Must explain:** 15 fields; validation; feature engineering; saved pipeline; probability; threshold 0.20; result interpretation; duration absent.

**Evidence required:** Form screenshot; result screenshot; test evidence.

**Placeholders:** `[INSERT FORM SCREENSHOT]`; `[INSERT RESULT SCREENSHOT]`; `[EXPLAIN WORKFLOW]`.

### 6.7 Batch Prediction implementation

**Purpose:** Explain operational batch scoring.

**Must explain:** Required columns; optional `duration`/`y`; validation errors; unseen-category warnings; output columns; download; session-only storage; 50 MB limit.

**Evidence required:** Empty upload; validation success; results; download; invalid-CSV error screenshots.

**Placeholders:** `[INSERT SCREENSHOTS]`; `[EXPLAIN OUTPUT SCHEMA]`.

### 6.8 Customer Segmentation implementation

**Purpose:** Explain how real clusters are reproduced and presented.

**Must explain:** Training-split reproduction; saved K-Means; cluster assignment; profile statistics; PCA display only; no target in clustering; observed rates post-hoc.

**Evidence required:** Segmentation overview; PCA; profile cards; profile table download if present.

**Placeholders:** `[INSERT SCREENSHOTS]`; `[EXPLAIN EACH VIEW]`.

### 6.9 Marketing Analytics implementation

**Purpose:** Explain the exploratory BI views.

**Must explain:** Tabs; observed rates; minimum group size; group summary; non-causal caveats; no automated recommendation.

**Evidence required:** Screenshots of each tab; chart legends; sample-size treatment.

**Placeholders:** `[INSERT SCREENSHOTS]`; `[EXPLAIN EACH TAB]`.

### 6.10 Database or data storage design

**Purpose:** State the actual storage architecture accurately.

**Must explain:** **No SQLite or DBMS is implemented.** Data are stored as CSV (`bank-full.csv`, processed matrices) and joblib artifacts (preprocessing pipeline, Random Forest bundle, K-Means). Uploaded batch files are session-held and not persisted. The raw dataset is read-only. If the group later implements SQLite, this section must be rewritten with schema, keys, and integration evidence; otherwise explicitly state “not applicable”.

**Evidence required:** Repository inspection; `.streamlit/config.toml`; app documentation.

**Placeholders:**

```text
Database implemented: NO / [YES ONLY IF ACTUALLY IMPLEMENTED]
Storage design: [DESCRIBE CSV + JOBLIB]
Why no database: [SCOPE / LOCAL PROTOTYPE / NO CONCURRENT MULTI-USER NEED]
Limitations: [NO QUERY LAYER, NO TRANSACTION MANAGEMENT, NO PERSISTENT UPLOAD HISTORY]
```

### 6.11 User interface design

**Purpose:** Explain the design choices and their usability rationale.

**Must explain:** Enterprise fintech style; navy/teal/amber palette; IBM Plex Sans/Mono; hierarchy; KPI cards; readable charts; responsive behaviour; accessibility; error states.

**Evidence required:** UI/UX design system and testing report; screenshots at 1440, 1024, 768, and 375 px.

**Placeholders:** `[DESCRIBE DESIGN SYSTEM]`; `[INSERT RESPONSIVE EVIDENCE]`.

### 6.12 Screenshots of the actual application

**Purpose:** Provide visual evidence of implemented functionality.

**For each screenshot, include:** Figure number, title, route/page, what is shown, user interaction, why it matters, and whether it is desktop or mobile.

**Suggested screenshot list:** See `evidence_checklist.md`, Section E. At minimum: Home; Dashboard; Prediction form; Prediction result; Batch empty; Batch validation error; Batch results; Batch download; Segmentation overview; Segment profiles; Analytics profile tab; Analytics campaign tab; Analytics caveats tab.

**Placeholders:** `[INSERT SCREENSHOT HERE]` with a complete caption.

### 6.13 System integration

**Purpose:** Prove that data, preprocessing, models, and UI connect correctly.

**Must explain:** Artifact contract; 59-column check; feature-name check; pipeline parity; saved model reload; K-Means counts; duration absent; app does not retrain.

**Evidence required:** Phase 6 integration checks; pytest results; Phase 5 smoke checks.

**Placeholders:** `[INSERT INTEGRATION TABLE]`; `[EXPLAIN FAILURE HANDLING]`.

### 6.14 Chapter summary

**Purpose:** Summarise implementation and transition to testing.

**Placeholders:** `[WRITE 1 PARAGRAPH]`.

---

## Chapter 7 — System Testing and Results

**Chapter objective:** Present actual testing evidence and actual model/system results without invention.

**Approximate allocation:** 6–7 pages.

**Required evidence checklist:** Test strategy; environment; functional test table; model metrics; prediction tests; batch tests; segmentation results; dashboard tests; edge cases; performance/reliability; test summary.

**Expected outcome:** The reader can see what was tested, what passed, what failed, and what remains untested.

### 7.1 Testing strategy

**Purpose:** Explain the testing levels and rationale.

**Must explain:** Unit/utility tests; artifact/integration tests; page rendering tests; form interaction tests; batch upload/download tests; model metric reproduction; manual UI checks; security checks. Distinguish automated and manual.

**Placeholders:** `[DESCRIBE TEST PYRAMID / LEVELS]`.

### 7.2 Environment and test setup

**Purpose:** Make results reproducible.

**Must include:** OS, Python, package versions, dataset checksum, commands, test date, machine constraints if relevant. Do not invent hardware specifications if unknown.

**Verified versions:** Python 3.14.6, Streamlit 1.62.0, pandas 2.3.3, NumPy 2.3.3, scikit-learn 1.7.2, Plotly 6.9.0, joblib 1.5.2, pytest 9.1.1.

**Placeholders:** `[INSERT ENVIRONMENT TABLE]`; `[INSERT COMMANDS]`.

### 7.3 Functional testing

**Purpose:** Show requirement coverage.

**Must include a test-case table:**

| Test ID | Feature | Test input | Expected result | Actual result | Status |
|---|---|---|---|---|---|
| TC-01 | [FILL] | [FILL] | [FILL] | [FILL] | Pass/Fail |

**Suggested test IDs:** TC-01 to TC-15 covering dataset load, dashboard filters, individual form, valid prediction, missing field, invalid value, batch valid, batch missing columns, batch invalid type, download, segmentation, analytics tabs, artifact failure, empty filter, unknown category.

**Verified test evidence:** The pytest suite contains 57 tests across six files; Phase 5 checks passed all listed checks; all six pages rendered. Do not claim every possible case is covered.

**Placeholders:** `[ADD ACTUAL TEST OUTPUT]`.

### 7.4 Model performance results

**Purpose:** Report actual model metrics and interpretation.

**Must include:** The verified comparison table from 5.5; confusion matrices; ROC/PR curves; predicted positives; threshold context; no fabricated numbers.

**Important:** State the evaluation protocol: untouched test set, threshold selected from OOF training predictions. Do not imply the test set selected the model.

**Placeholders:** `[INSERT ACTUAL METRICS TABLE]`; `[INSERT FIGURES]`; `[INTERPRET]`.

### 7.5 Individual prediction testing

**Purpose:** Verify the end-to-end pre-call workflow.

**Must include:** Form fields; no duration; valid submission; probability range; threshold decision; result text; error handling.

**Actual recorded UI check:** Default profile produced 36.2% probability and “Likely to subscribe” at threshold 0.20 in the UI interaction test. Treat this as a test observation, not a universal result; record the exact input if reproducing.

**Placeholders:** `[INSERT ACTUAL TEST INPUT/RESULT]`; `[INSERT SCREENSHOT]`.

### 7.6 Batch prediction testing

**Purpose:** Verify batch validation, scoring, and export.

**Must include:** Valid CSV; row count; output columns; download; invalid columns; invalid type; empty file; unknown categories.

**Actual recorded UI check:** A 12-row raw-data subset was scored; a 12 × 22 downloaded CSV included appended probability/label/threshold/model columns. Re-run and record your own file details.

**Placeholders:** `[INSERT TEST FILE DETAILS]`; `[INSERT SCREENSHOTS]`; `[VERIFY DOWNLOAD CONTENTS]`.

### 7.7 Customer segmentation results

**Purpose:** Report actual cluster findings and quality.

**Must include:** k selection; silhouette/inertia; cluster sizes; profiles; observed rates; PCA caveat.

**Verified values:** See 5.9. Silhouette is modest; segments are descriptive.

**Placeholders:** `[INSERT TABLES/FIGURES]`; `[INTERPRET]`.

### 7.8 Dashboard testing

**Purpose:** Verify filtering, aggregation, and chart behaviour.

**Must include:** Filter combinations; empty result; KPI updates; chart updates; no page-level overflow; responsive checks.

**Actual recorded UI check:** Selecting `management` changed “Customers in view” from 45,211 to 9,458. Re-run and record the exact filter state.

**Placeholders:** `[INSERT FILTER TEST]`; `[INSERT SCREENSHOTS]`.

### 7.9 Error handling and edge cases

**Purpose:** Show robustness and honest failure behaviour.

**Must include:** Missing artifacts; missing columns; non-numeric values; invalid binary values; blank categories; out-of-range values; unseen categories; empty filters; empty upload; malformed CSV.

**Evidence required:** pytest edge-case list; UI error screenshots; exact messages.

**Placeholders:** `[INSERT ERROR TABLE]`; `[EXPLAIN USER IMPACT]`.

### 7.10 System performance and reliability

**Purpose:** Report what was and was not measured.

**Must discuss:** Local startup, health endpoint, test runtime, model inference speed if measured, no formal load/concurrency test, no production SLA, session-only uploads, no persistence.

**Important:** Do not invent response times. Use a stopwatch or logs if the group wants to report performance, and state the environment.

**Placeholders:** `[INSERT MEASURED STARTUP/INFERENCE TIME IF COLLECTED]`; `[STATE UNTESTED AREAS]`.

### 7.11 Overall testing summary

**Purpose:** Summarise pass/fail status and residual risk.

**Suggested table:**

| Area | Tests | Passed | Failed | Coverage note |
|---|---:|---:|---:|---|
| Data and features | [FILL] | [FILL] | [FILL] | [FILL] |
| Models and artifacts | [FILL] | [FILL] | [FILL] | [FILL] |
| Pages and interactions | [FILL] | [FILL] | [FILL] | [FILL] |
| Security/integrity | [FILL] | [FILL] | [FILL] | [FILL] |

**Placeholders:** `[INSERT FINAL PYTEST OUTPUT]`; `[INSERT RESIDUAL RISKS]`.

---

## Chapter 8 — Business Analysis and Discussion

**Chapter objective:** Interpret technical results for bank marketing decisions and connect them explicitly to ISM.

**Approximate allocation:** 7–8 pages.

**Required evidence checklist:** Actual model metrics; cluster profiles; dashboard observations; ISM/DSS/BI references; business-value reasoning; limitations and risks.

**Expected outcome:** A management reader understands what the results mean, what they do not mean, and how the system should be used responsibly.

### 8.1 Interpretation of classification results

**Purpose:** Translate precision, recall, F1, ROC-AUC, PR-AUC, and threshold into managerial meaning.

**Must explain:** At threshold 0.20, the model predicts 1,239 positives on 9,043 test customers; 563 are true positives, 676 false positives, 495 false negatives. Precision 45.4% vs base rate 11.7% implies enrichment, but not certainty. Recall 53.2% means nearly half of subscribers are missed. F1 0.4902 balances these errors. The model ranks; it does not guarantee.

**Questions to answer:** What does a false positive cost? What does a false negative cost? What happens if the bank raises/lowers the threshold? Why is 0.20 not profit-optimal?

**Evidence required:** Actual metrics; threshold table; no cost data disclaimer.

**Placeholders:** `[INTERPRET ACTUAL METRICS FOR MANAGERS]`; `[DISCUSS CAPACITY SCENARIOS QUALITATIVELY]`.

### 8.2 Interpretation of customer segments

**Purpose:** Explain each actual cluster and its possible marketing relevance.

**Must include for each cluster:** Characteristics; size; observed behaviour; marketing relevance; recommended approach; caveat that the rate is post-hoc and non-causal.

**Verified seed interpretation:**

- **Cluster 0 (11,833; 32.7%):** older, mid-balance, blue-collar-heavy; 10.39% observed; near-average; volume campaigns.
- **Cluster 1 (890; 2.5%):** older, high-balance, management/tertiary; 14.49%; small, higher-value; targeted offer with careful cost control.
- **Cluster 2 (5,696; 15.7%):** younger/mid-age, management, 100% prior contact, 21.01%; strongest observed rate; prioritise warm re-contact.
- **Cluster 3 (17,749; 49.1%):** younger, low-balance, blue-collar, almost no prior contact; 9.44%; lower-cost channels and different proposition.

**Placeholders:** `[EXPAND EACH SEGMENT WITH ACTUAL PROFILE EVIDENCE]`; `[DO NOT CLAIM CAUSATION]`.

### 8.3 Marketing decision support

**Purpose:** Explain how managers use the outputs in a campaign workflow.

**Must explain:** Ranking customers; capacity-based cut-off; combining probability with segment context; batch scoring; human review; campaign evaluation; feedback loop; no automated contact.

**Suggested workflow:** Define campaign objective → filter/segment → score → rank → select within capacity → human review → contact → measure outcome → update evidence.

**Placeholders:** `[DESCRIBE A REALISTIC WORKFLOW]`; `[IDENTIFY DECISIONS THAT REMAIN HUMAN]`.

### 8.4 Business value

**Purpose:** Analyse potential value without inventing ROI.

**Must discuss:** Marketing cost reduction (fewer wasted contacts); better targeting; analyst productivity; faster analysis; improved management visibility; customer experience; competitive advantage.

**Important:** Separate **expected** value from **measured** value. The project has no campaign cost/revenue data, so it cannot prove savings or ROI. State what data would be required.

**Placeholders:**

```text
Expected benefit: [BENEFIT] because [MECHANISM].
Evidence available: [SYSTEM FUNCTION / METRIC].
Not yet measured: [COST/REVENUE/OUTCOME DATA].
```

### 8.5 Relationship to Information Systems Management

**Purpose:** Make the ISM contribution explicit.

**Must connect findings to:** DSS (semi-structured decision support); BI (dashboards, reporting, analytics); data mining (classification/clustering); five IS components; business process improvement; business value; competitive advantage; governance and human oversight.

**Suggested table:**

| ISM concept | How the project demonstrates it | Evidence |
|---|---|---|
| DSS | Probability ranking and scenario analysis | Prediction pages |
| BI | KPIs, filters, charts | Dashboard/analytics |
| Data mining | RF/DT/K-Means | Chapter 5 |
| People | Managers/analysts interpret outputs | Stakeholder section |
| Process | Campaign prioritisation workflow | Chapter 8.3 |
| Data | Dataset, quality, leakage control | Chapter 4 |
| Technology | Python/Streamlit/Plotly | Chapter 6 |
| Business value | Better targeting, faster analysis | Chapter 8.4 |

**Placeholders:** `[EXPLAIN EACH ROW, NOT JUST THE TABLE]`.

### 8.6 Limitations and risks

**Purpose:** Demonstrate responsible analysis.

**Must discuss:** Class imbalance; model generalisation; dataset age/representativeness; privacy; responsible data use; bias/fairness; incorrect predictions; over-reliance; threshold/capacity mismatch; no cost data; K-Means instability; no production security; human oversight.

**Evidence required:** Phase 6 limitations; data licence; privacy discussion; fairness caveats.

**Placeholders:** `[EXPLAIN EACH RISK AND MITIGATION]`.

### 8.7 Discussion

**Purpose:** Evaluate whether the objectives were achieved using actual evidence.

**Must include:** Objective-by-objective assessment; what worked; what was weaker; unexpected findings; comparison with literature; implications.

**Suggested table:**

| Objective | Evidence of achievement | Remaining gap |
|---|---|---|
| [OBJECTIVE] | [ARTIFACT/TEST] | [GAP] |

**Placeholders:** `[WRITE CRITICAL DISCUSSION]`.

### 8.8 Chapter summary

**Purpose:** Summarise business and ISM implications.

**Placeholders:** `[WRITE 1–2 PARAGRAPHS]`.

---

## Chapter 9 — Conclusion and Future Development

**Chapter objective:** Close the report with a concise summary, contributions, limitations, and realistic next steps.

**Approximate allocation:** 3–4 pages.

### 9.1 Project summary

**Purpose:** Recap the problem, method, system, and results.

**Placeholders:** `[WRITE 2–3 PARAGRAPHS]`.

### 9.2 Achievement of project objectives

**Purpose:** State which objectives were met and which were partially met.

**Evidence required:** Objective–evidence table from 8.7.

**Placeholders:** `[SUMMARISE ACHIEVEMENT HONESTLY]`.

### 9.3 Key findings

**Purpose:** Present the most important actual findings.

**Suggested findings to verify and explain:** Class imbalance makes accuracy misleading; Random Forest achieved the strongest OOF/test F1 and PR-AUC; threshold 0.20 favours recall; previous campaign success and contact history are strong descriptive signals; K-Means found four interpretable but modest-separation segments; the DSS makes evidence accessible but requires human oversight.

**Placeholders:** `[WRITE 4–6 FINDINGS WITH EVIDENCE]`.

### 9.4 Contributions to Information Systems Management

**Purpose:** Articulate the academic/practical contribution.

**Must discuss:** Integration of data mining into a DSS/BI workflow; artifact-based reproducibility; decision-support design; evidence-based marketing; responsible AI caveats; reusable component architecture.

**Placeholders:** `[WRITE CONTRIBUTION STATEMENT]`.

### 9.5 Project limitations

**Purpose:** Consolidate limitations without repeating Chapter 8 excessively.

**Must include:** Data, modelling, system, evaluation, and organisational limitations.

**Placeholders:** `[SUMMARISE KEY LIMITATIONS]`.

### 9.6 Future improvements

**Purpose:** Propose realistic next steps.

**Suggested items:**

- Newer/larger/multi-bank datasets; temporal validation.
- Additional algorithms (gradient boosting, regularized logistic regression) and calibration.
- Explainability (SHAP/LIME) and fairness audit.
- Cost-sensitive threshold and campaign-capacity optimization.
- Improved segmentation (hierarchical, DBSCAN, mixed-data methods) and stability analysis.
- Authentication, role-based access, HTTPS, audit logging, persistent storage.
- User acceptance testing, field pilot, monitoring, retraining, drift detection.
- Database implementation if multi-user persistence is required.
- Production deployment and privacy impact assessment.

**Placeholders:** `[PRIORITISE 5–8 IMPROVEMENTS WITH RATIONALE]`.

### 9.7 Final conclusion

**Purpose:** End with a clear, defensible answer to the project question.

**Placeholders:** `[WRITE A STRONG BUT CALIBRATED CLOSING PARAGRAPH]`.

---

## References

Use APA 7th edition unless the university requires another style. Include only sources actually read and cited. Verify every DOI, page range, edition, and URL before submission.

### Verified or high-confidence core sources to verify

- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Chen, H., Chiang, R. H. L., & Storey, V. C. (2012). Business intelligence and analytics: From big data to big impact. *MIS Quarterly, 36*(4), 1165–1188. https://doi.org/10.2307/41703503
- Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010
- Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001
- Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning, 1*(1), 81–106. https://doi.org/10.1007/BF00116251
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

### Foundational books and classic sources to verify

- Davenport, T. H., & Harris, J. G. (2007). *Competing on analytics: The new science of winning*. Harvard Business School Press.
- Laudon, K. C., & Laudon, J. P. (2022). *Management information systems: Managing the digital firm* (17th ed.). Pearson.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1*, 281–297.
- Power, D. J. (2002). *Decision support systems: Concepts and resources for managers*. Quorum Books.
- Sharda, R., Delen, D., & Turban, E. (2020). *Analytics, data science, and artificial intelligence: Systems for decision support* (11th ed.). Pearson.
- Simon, H. A. (1960). *The new science of management decision*. Harper & Brothers.
- Wirth, R., & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data mining. *Proceedings of the 4th International Conference on the Practical Application of Knowledge Discovery and Data Mining*, 29–39. [VERIFY PAGE RANGE]

### Still to research

- At least 3–5 peer-reviewed bank-marketing/data-mining studies beyond the dataset paper.
- At least 2 recent sources on DSS/BI in banking.
- At least 1 source on class imbalance and threshold selection in financial marketing.
- At least 1 source on fairness/privacy in banking analytics.
- Software citations for Python, pandas, scikit-learn, Streamlit, and Plotly if required by the lecturer.

**Rule:** Do not insert a citation you have not read. Mark uncertain items as `[CITATION TO VERIFY]`.

---

## Appendices

### Appendix A — Dataset attribute dictionary

Full 17-attribute dictionary with types, categories, examples, business meaning, and modelling role. Include `duration` exclusion note.

### Appendix B — Additional EDA charts and tables

All Phase 1 charts not used in the main body; numerical summaries; unknown-value investigation; outlier investigation; full segment-rate tables.

### Appendix C — Model configuration

Decision Tree and Random Forest search spaces, selected parameters, CV setup, threshold grid, artifact metadata, environment versions.

### Appendix D — Additional evaluation results

Full classification reports; confusion matrices; ROC/PR curves; threshold table; cross-validation results; feature importance; K-Means metrics for k=2–10.

### Appendix E — System screenshots

All application screenshots with figure IDs, routes, viewport sizes, and explanations. Include error states and mobile views.

### Appendix F — Test cases and logs

Full functional test table; pytest output; Phase 5 smoke-check output; live health-check evidence; edge-case results.

### Appendix G — Relevant source code

Selected, not entire repository: validation, feature engineering, prediction, segmentation, page entry points, tests. Use syntax-highlighted listings and explain why each excerpt is included.

### Appendix H — User manual

Adapt `reports/phase6/user_manual.md`; include setup, navigation, prediction, batch upload, download, segmentation, analytics, troubleshooting, and limitations.

### Appendix I — Group contribution and work distribution

Signed contribution matrix, meeting log, task evidence, and declaration that all members contributed to report and presentation.

---

## 10. Missing Information the Group Must Collect

| Missing item | Why it matters | Owner | Suggested source |
|---|---|---|---|
| University/faculty/lecturer/group details | Cover page and declaration | Member 4 | Course documents |
| Approved title | Consistency | Member 4 | Lecturer |
| 3–5 related studies | Literature review | All; Member 4 integrates | Library databases |
| Stakeholder interview/requirements evidence | ISM analysis credibility | Member 4 | Lecturer/industry contact |
| Persistent screenshots | Chapter 6 and appendix | Member 3 | Running app |
| Actual test log and date | Chapter 7 | Member 3/4 | pytest output |
| Cost/revenue/capacity data | Business value | Member 4 | Bank partner; otherwise state unavailable |
| User acceptance feedback | Operational feasibility | Member 3/4 | Pilot users |
| Privacy/fairness review | Responsible use | Member 4 | Policy/literature |
| Final references | Academic quality | All | Library |
| Presentation and contribution records | Assessment | All | Group log |

---

## 11. Recommended Filling Order

1. **Freeze the fact sheet:** verify metrics, dataset dimensions, model artifacts, and test status.
2. **Write Chapter 4:** data and preprocessing are the foundation and easiest to evidence.
3. **Write Chapter 5:** use actual reports and tables; do not paraphrase numbers from memory.
4. **Write Chapter 6:** capture real screenshots and explain each page.
5. **Write Chapter 7:** run tests, save logs, and fill the test tables with actual results.
6. **Write Chapter 3:** requirements and architecture can now reflect the implemented system.
7. **Write Chapter 2:** theory and literature, using the verified method and evaluation choices.
8. **Write Chapter 8:** interpret results and connect to ISM; this is the highest-value chapter.
9. **Write Chapters 1 and 9:** frame and close the report after the evidence is stable.
10. **Write front matter and abstract last:** summarise what is actually in the report.
11. **Build references and appendices:** verify every citation and figure.
12. **Cross-review, format, check plagiarism, and rehearse the presentation.**

---

## 12. Claims That Must Not Appear Without Evidence

- “The model is 87% accurate, therefore it is reliable for decisions.” Accuracy is not the selection criterion; positives are rare.
- “The system increases revenue by X%.” No cost/revenue data exist.
- “The model causes customers to subscribe.” The model predicts association, not causation.
- “The bank currently uses this process.” Only claim if documented or interviewed.
- “The system uses a database/SQLite.” No DBMS is implemented.
- “The system is production-ready.” It is a local prototype with no authentication/TLS/monitoring.
- “The model uses duration.” It does not; duration is excluded to prevent leakage.
- “The clusters are definitive customer types.” They are descriptive, modest-silhouette segments.
- “The test set was used to tune the model.” It was not.
- “All accessibility/security/performance requirements are met.” Only the tested scope is evidenced.
