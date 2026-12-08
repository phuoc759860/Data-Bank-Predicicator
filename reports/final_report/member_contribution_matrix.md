# Four-Member Responsibility Matrix

**Project:** Bank Marketing Success Prediction and Customer Segmentation Using Data Mining  
**Group:** [GROUP NUMBER]  
**Document purpose:** Define ownership, cross-review, evidence, and deliverables so that all four members contribute substantially to the technical work, report, and presentation.

> **Principle:** Every chapter has one primary author, one secondary contributor, and one independent reviewer. No member owns a chapter without review. No member is credited only for “helping”; each contribution must be traceable to a file, figure, table, test, or written section.

---

## 1. Role Summary

| Member | Role | Core responsibility | Primary report ownership | Technical ownership | Presentation focus |
|---|---|---|---|---|---|
| Member 1 | Data Analyst | Data understanding, quality, preprocessing, feature engineering | Chapter IV.1–IV.2; Appendix A/B | Phase 1–2 data work; data dictionary; EDA; quality checks | Data story and key customer patterns |
| Member 2 | Machine Learning Engineer | Classification, clustering, evaluation, optimization, model selection | Chapter IV.3–IV.4; Appendix C/D | Phase 3–4 models; metrics; threshold; K-Means profiles | Model comparison, threshold trade-off, segments |
| Member 3 | Application Developer | Streamlit application, dashboard, prediction interfaces, visualisation | Chapter IV.5–IV.7; Appendix E/G/H | App pages, components, charts, filters, UI; screenshot evidence | Live demo and implementation walkthrough |
| Member 4 | Project and Integration Lead | Coordination, requirements, architecture, integration, testing, business analysis, report integration | Front matter; Chapters I, III, V; integration of all chapters; Appendix F/I | Requirements; architecture; integration checks; test coordination; business value | Project framing, ISM contribution, testing, conclusions |

**Workload target:** approximately 25% each. Adjust only with documented agreement and evidence. The lead coordinates but does not absorb another member's technical chapter.

---

## 2. Main Responsibility Matrix

| Member | Role | Chapters/sections owned | Technical tasks | Required evidence | Final deliverables |
|---|---|---|---|---|---|
| Member 1 | Data Analyst | IV.1–IV.2; contributes II.8; Appendix A/B; supports I.1/I.2 | Load and inspect dataset; EDA; missing/unknown/duplicate checks; sentinel and outlier analysis; feature engineering; split verification; data dictionary | Dataset summary; EDA figures; quality tables; feature dictionary; split table; preprocessing evidence | Chapter IV.1–IV.2 draft; Appendix A/B; data fact sheet; figure captions; peer review of model assumptions |
| Member 2 | Machine Learning Engineer | IV.3–IV.4; contributes II.5–II.7; Appendix C/D; supports IV.6/IV.7 and V.1/V.2 | Train/evaluate Decision Tree and Random Forest; tune hyperparameters; threshold analysis; select final model; fit/evaluate K-Means; produce metrics and profiles | Model configs; comparison table; confusion matrices; ROC/PR curves; threshold table; cluster metrics/profiles; model metadata | Chapter IV.3–IV.4 draft; Appendix C/D; model result tables; peer review of feature logic |
| Member 3 | Application Developer | IV.5; contributes III.7–III.9; Appendix E/G/H; supports IV.6–IV.7 | Build Streamlit pages/components; integrate artifacts; implement validation, batch upload/download, segmentation views, analytics; capture screenshots | Architecture/UI screenshots; page walkthrough; error-state screenshots; module table; user manual; integration evidence | Chapter IV.5 draft; Appendix E/G/H; screenshot pack; demo script; peer review of test coverage |
| Member 4 | Project and Integration Lead | Front matter; I.1–I.7; II.1–II.4, II.9–II.11; III.1–III.11; IV.6; V.1–V.11; references; integration | Coordinate requirements/architecture; integrate artifacts; run/review tests; analyse business value; consolidate report; prepare presentation | Requirements table; architecture/use-case diagrams; test logs; ISM mapping; final integrated PDF; contribution log | Final integrated report; test evidence; business analysis; presentation deck; submission package |

---

## 3. Section-Level Ownership

Legend: **P** = primary author; **S** = substantive contributor; **R** = independent reviewer; **—** = not assigned.

| Section | Topic | M1 Data | M2 ML | M3 App | M4 Lead |
|---|---|---|---|---|---|
| Front matter | Cover, declaration, abstract, TOC | S | S | S | P/R |
| 1.1–1.2 | Background, problem | S | S | S | P |
| 1.3–1.5 | Objectives, RQs, scope | S | S | S | P |
| 1.6–1.8 | Significance, methodology, organisation | S | S | S | P |
| 2.1–2.2 | ISM, banking IS | S | — | — | P |
| 2.3–2.4 | DSS, BI | S | S | S | P |
| 2.5–2.7 | Data mining, algorithms, evaluation | S | P | — | R |
| 2.8 | Customer segmentation | P | S | — | R |
| 2.9 | Business value | S | S | S | P |
| 2.10 | Related studies | S | S | S | P |
| 2.11 | Conceptual framework | S | S | S | P |
| 3.1–3.4 | Problem, process, proposed system, objectives | S | S | S | P |
| 3.5–3.7 | Stakeholders, functional/non-functional requirements | S | S | P | R |
| 3.8–3.11 | Architecture, use case, IPO, feasibility | S | S | S | P |
| 4.1–4.4 | Dataset, source, dictionary, EDA | P | S | — | R |
| 4.5–4.7 | Quality, preprocessing, features | P | S | — | R |
| 4.8–4.9 | Split, leakage prevention | P | S | S | R |
| 4.10 | Chapter summary | P | S | — | R |
| 5.1–5.2 | Workflow, problem definition | S | P | — | R |
| 5.3–5.4 | Decision Tree, Random Forest | — | P | — | R |
| 5.5–5.6 | Evaluation, optimization | — | P | — | R |
| 5.7–5.8 | Threshold, selection | — | P | — | R |
| 5.9 | K-Means segmentation | S | P | S | R |
| 5.10–5.11 | Limitations, summary | S | P | — | R |
| 6.1–6.4 | Overview, architecture, stack, modules | — | S | P | R |
| 6.5–6.9 | Five application pages | — | S | P | R |
| 6.10 | Storage design | — | — | P | R |
| 6.11–6.12 | UI design, screenshots | — | — | P | R |
| 6.13–6.14 | Integration, summary | S | S | P | R |
| 7.1–7.3 | Strategy, environment, functional tests | S | S | P | R |
| 7.4 | Model performance results | — | P | — | R |
| 7.5–7.6 | Individual/batch testing | — | S | P | R |
| 7.7 | Segmentation results | S | P | S | R |
| 7.8–7.10 | Dashboard, edge cases, performance | — | S | P | R |
| 7.11 | Testing summary | S | S | S | P |
| 8.1 | Classification interpretation | — | S | — | P |
| 8.2 | Segment interpretation | S | P | — | R |
| 8.3–8.4 | Decision support, business value | S | S | S | P |
| 8.5 | ISM relationship | S | S | S | P |
| 8.6 | Limitations and risks | S | S | S | P |
| 8.7–8.8 | Discussion, summary | S | S | S | P |
| 9.1–9.7 | Conclusion, contributions, future work | S | S | S | P |
| References | Academic sources | S | S | S | P |
| Appendix A–B | Data dictionary, EDA | P | — | — | R |
| Appendix C–D | Model config, evaluation | — | P | — | R |
| Appendix E/G/H | Screenshots, code, manual | — | — | P | R |
| Appendix F | Test cases/logs | S | S | S | P |
| Appendix I | Contribution record | S | S | S | P |

**Balance check:** Member 1 owns Chapter IV.1–IV.2 and data appendices; Member 2 owns Chapter IV.3–IV.4 and model appendices; Member 3 owns Chapter IV.5 and application appendices; Member 4 owns the framing, requirements, integration, testing, business analysis, and assessment. All members contribute to Chapters II, IV.6, V, and the presentation.

---

## 4. RACI for Major Deliverables

R = Responsible, A = Accountable, C = Consulted, I = Informed.

| Deliverable | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| Data fact sheet and EDA | R | C | I | A |
| Preprocessing and feature dictionary | R | C | I | A |
| Model development and evaluation | C | R | I | A |
| K-Means profiles and interpretation | C | R | C | A |
| Application implementation | I | C | R | A |
| Requirements and architecture | C | C | C | R/A |
| Test plan and test log | C | C | R | A |
| Business/ISM analysis | C | C | C | R/A |
| Final report integration | C | C | C | R/A |
| Presentation | C | C | C | R/A |
| Submission package | C | C | C | R/A |

---

## 5. Evidence Requirements by Member

### Member 1 — Data Analyst

Must submit:
- Dataset summary table and data dictionary.
- EDA figures and tables with captions.
- Missing/unknown/duplicate/sentinel/outlier evidence.
- Feature-engineering explanation and examples.
- Split verification and leakage-control evidence.
- A short “data limitations” memo for Chapter V.6.

### Member 2 — Machine Learning Engineer

Must submit:
- Algorithm configuration tables for Decision Tree, Random Forest, K-Means.
- Baseline and optimized metric tables.
- Confusion matrices, ROC/PR curves, threshold analysis.
- Cluster metrics and profile table.
- A short “model limitations” memo for Chapter V.6.
- Reproduction command and verification date.

### Member 3 — Application Developer

Must submit:
- Architecture/component table.
- Screenshot pack for all six pages and key error states.
- Batch upload/download evidence.
- Responsive/mobile evidence.
- User manual contribution.
- A short “implementation limitations” memo for Chapter V.6.

### Member 4 — Project and Integration Lead

Must submit:
- Requirements and stakeholder tables.
- Architecture/use-case/IPO diagrams.
- Test plan and consolidated test log.
- ISM/business-value analysis.
- Final integrated report and presentation.
- Signed contribution record.

---

## 6. Cross-Review Pairings

| Draft | Primary author | Secondary contributor | Independent reviewer | Review focus |
|---|---|---|---|---|
| Chapter IV.1–IV.2 | M1 | M2 | M3 | Data claims, feature logic, reproducibility |
| Chapter IV.3–IV.4 | M2 | M1 | M4 | Metric accuracy, leakage, business interpretation |
| Chapter IV.5 | M3 | M4 | M2 | Artifact integration, screenshots, error paths |
| Chapter IV.6–IV.7 | M3/M4 | M2 | M1 | Test coverage, actual outputs, no invented results |
| Chapter V.1–V.6, V.10 | M4 | M1/M2/M3 | All | Evidence-claim alignment, ISM depth, limitations |
| Chapter II | M4 | All | M2 | Citation quality, technical accuracy |
| Chapters I/III/V.11 | M4 | M3 | M1/M2 | Scope, requirements traceability, conclusion discipline |

**Review rule:** The reviewer must leave written comments and sign off in the version history. “Looks fine” is not a review.

---

## 7. Presentation Allocation

Assume a 15–20 minute presentation plus Q&A. Adjust to the course requirement.

| Segment | Minutes | Speaker | Content | Visuals |
|---|---:|---|---|---|
| Opening and business problem | 2 | M4 | Context, problem, objectives | Title slide, problem diagram |
| Data and EDA | 3 | M1 | Dataset, quality, key patterns | EDA charts, data-quality table |
| Modelling | 4 | M2 | DT/RF comparison, threshold, K-Means | Metrics table, ROC/PR, cluster chart |
| Application demo | 4 | M3 | Dashboard, prediction, batch, segmentation, analytics | Live demo or screenshots |
| Testing and business value | 3 | M4 | Test evidence, ISM value, limitations | Test summary, ISM mapping |
| Conclusion and Q&A | 3 | All | Contributions, future work, questions | Closing slide |

**Demo backup:** Record a short screen capture or prepare screenshots in case the live application fails. Do not rely on internet access.

**Q&A ownership:** Each member answers questions in their area; the lead coordinates and redirects appropriately.

---

## 8. Meeting and Contribution Log

### 8.1 Meeting log template

| Date | Attendees | Agenda | Decisions | Actions | Owner | Due |
|---|---|---|---|---|---|---|
| [DATE] | [NAMES] | [TOPIC] | [DECISION] | [ACTION] | [NAME] | [DATE] |

### 8.2 Task log template

| Task ID | Task | Owner | Start | Due | Status | Evidence/link |
|---|---|---|---|---|---|---|
| T-01 | [TASK] | [MEMBER] | [DATE] | [DATE] | [STATUS] | [FILE/COMMIT] |

### 8.3 Contribution statement template

```text
We confirm that the following contributions are accurate:

Member 1 — [NAME / ID]: [SUMMARY OF DATA, EDA, WRITING, REVIEW, PRESENTATION].
Member 2 — [NAME / ID]: [SUMMARY OF MODELLING, EVALUATION, WRITING, REVIEW, PRESENTATION].
Member 3 — [NAME / ID]: [SUMMARY OF APPLICATION, SCREENSHOTS, WRITING, REVIEW, PRESENTATION].
Member 4 — [NAME / ID]: [SUMMARY OF LEADERSHIP, REQUIREMENTS, INTEGRATION, TESTING, WRITING, PRESENTATION].

Signed: [FOUR NAMES]    Date: [DATE]
```

---

## 9. Workload Balance and Escalation

### 9.1 Balance rules

- No member should write more than one technical chapter alone without a reviewer.
- No member should be the only person able to run the application or reproduce the metrics.
- At least two members must be able to explain the model results and the system demo.
- The lead must not silently rewrite another member's chapter; changes go through the author and reviewer.
- If a member is unavailable, the group records the gap and redistributes tasks formally.

### 9.2 Escalation

1. Raise the issue at the next group meeting.
2. Record it in the task log with a proposed solution.
3. If unresolved within 48 hours, the lead assigns a temporary owner and informs the member.
4. If the issue affects submission, consult the lecturer early and keep written evidence.

### 9.3 Final responsibility

The group is collectively responsible for the submitted report. Individual signatures confirm specific contributions, not sole ownership of the entire work.
