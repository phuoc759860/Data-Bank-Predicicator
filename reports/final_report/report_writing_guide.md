# Report Writing Guide

**Project:** Bank Marketing Success Prediction and Customer Segmentation Using Data Mining  
**Audience:** Four group members writing and reviewing the final academic report.  
**Purpose:** Keep the report academically consistent, evidence-based, and recognisably an Information Systems Management project.

---

## 1. The Central Argument

The report must make one coherent argument:

> A bank can improve marketing decisions by converting historical customer data into a pre-call subscription ranking, descriptive customer segments, and accessible BI views, embedded in a decision-support system that keeps humans in control.

Every chapter should support some part of that argument:

- **Chapter I:** Why the decision problem matters.
- **Chapter II:** What theory and prior work say about DSS, BI, data mining, and evaluation.
- **Chapter III:** What the system must do and for whom.
- **Chapter IV.1–IV.2:** Whether the data are suitable and how they were prepared.
- **Chapter IV.3–IV.4:** Whether the models are credible and why the final one was selected.
- **Chapter IV.5:** How the analysis becomes a usable system.
- **Chapter IV.6–IV.7:** Whether the system works, what the actual results are, and what was delivered.
- **Chapter V.1–V.6, V.10:** What the results mean for managers and for ISM, and what remains limited.
- **Chapter V.11:** What was achieved and what comes next.

If a paragraph does not support this argument, cut it or move it to an appendix.

---

## 2. Academic Voice and Style

### 2.1 Use formal, precise English

- Write in complete sentences and coherent paragraphs.
- Prefer “the model estimates”, “the results indicate”, “the system displays”.
- Avoid “we think”, “obviously”, “very”, “a lot”, “things”, “etc.” in formal prose.
- Define acronyms at first use.
- Use past tense for work performed, present tense for what the system does or what the report demonstrates.

### 2.2 Distinguish four kinds of statement

| Type | Example | Required support |
|---|---|---|
| **Fact from the project** | “The test set contains 1,058 subscribers.” | Dataset/report evidence |
| **Measured result** | “The Random Forest achieved F1 0.4902.” | Model metadata/test output |
| **Interpretation** | “This suggests the model enriches the contact list.” | Reasoning linked to metrics |
| **Expected benefit** | “The system could reduce wasted calls.” | Mechanism + explicit “expected”; no invented ROI |

Never blend these categories. A common academic weakness is writing an expected benefit as if it were measured.

### 2.3 Terminology consistency

Use the same term throughout. Recommended choices:

| Use | Avoid / clarify |
|---|---|
| term-deposit subscription | “purchase”, “buy”, “success” without definition |
| customer / client | mixing both without reason |
| observed subscription rate | “conversion rate” unless defined |
| predicted probability | “score”, “confidence”, “likelihood” used interchangeably |
| decision threshold | “cut-off”, “cutoff” (choose one spelling) |
| customer segment | “cluster” when describing business meaning; use “cluster” for the algorithm output |
| pre-call model | “prediction model” without stating the timing |
| post-call information | “leakage variable” without explanation |
| information system | “IT system” when discussing ISM theory |
| decision support system (DSS) | “expert system”, “automated decision system” |
| business intelligence (BI) | “data mining” when describing dashboards |
| model estimate | “guarantee”, “certainty”, “probability of truth” |

### 2.4 Avoid these unsupported claims

- “The model is accurate, so it can be trusted for decisions.”
- “The bank will save X%.”
- “Customers in this segment will subscribe.”
- “The system proves causality.”
- “The bank currently does X” without evidence.
- “The system is production-ready.”
- “The database stores...” (no database is implemented).
- “The model uses duration.” (It does not.)
- “All users found it easy to use.” (No formal UAT unless conducted.)

---

## 3. How to Write Each Chapter

### 3.1 Front matter

**Write the abstract last.** Use only results that appear in the final report. Keep it self-contained: problem, objective, data/methods, system, actual findings, significance, limitation. Do not cite references in the abstract.

**Table of contents and lists:** Generate after the final edit. Check that every figure/table in the list exists and that page numbers are correct.

**Declaration and acknowledgement:** Use the university's exact wording. Do not claim industry endorsement you do not have.

### 3.2 Chapter I — Introduction

**Goal:** Make a busy reader care and understand the boundaries.

- Start with the business problem, not the algorithm.
- Cite credible sources for the banking/marketing context.
- State the problem precisely; avoid a vague “banks have lots of data”.
- Make objectives measurable and map them to evidence.
- Include a scope table: in scope, out of scope, users, data limits.
- Introduce the methodology at a high level; details belong in later chapters.
- Do not present results here.

**Common mistake:** Writing a mini literature review or a technical abstract instead of a business-facing introduction.

### 3.3 Chapter II — Literature review and theoretical foundation

**Goal:** Show that the project is grounded in ISM and that the methods are understood.

- Use the theory to explain the project, not as a standalone textbook summary.
- For every theory section, end with “In this project, this means...”.
- Distinguish DSS, BI, and data mining explicitly.
- Explain the five IS components with project examples.
- Explain evaluation metrics before presenting results.
- The related-studies table must compare objectives, datasets, methods, findings, limitations, and relevance.
- The conceptual framework must be explained arrow by arrow.

**Common mistake:** A long encyclopaedic chapter with no connection to the project, or a literature review with fabricated findings.

### 3.4 Chapter III — Planning and system analysis

**Goal:** Demonstrate requirements thinking.

- Separate the current process from the proposed system.
- Label assumptions; do not invent a bank's internal process.
- Write functional requirements as testable statements.
- Write non-functional requirements as quality attributes, not vague wishes.
- Include the architecture and use-case diagrams before implementation details.
- The IPO model should match the actual data flow.
- Feasibility must be honest: technical, economic, operational; no invented costs.

**Common mistake:** Listing features without tracing them to stakeholder needs or tests.

### 3.5 Chapter IV.1–IV.2 — Dataset and preprocessing

**Goal:** Make the data work reproducible and justify every decision.

- Describe the dataset before analysing it.
- Report actual dimensions and class distribution.
- Treat `unknown` as a category and explain why deletion would bias results.
- Explain `pdays = -1` as a sentinel.
- Report outliers but explain why they were retained.
- Explain the split before preprocessing results are discussed.
- Show the 19 → 59 transformation clearly.
- Explain `duration` exclusion in detail; this is a key methodological strength.
- Do not include modelling results in this chapter.

**Common mistake:** Presenting EDA as a gallery of charts without business interpretation, or claiming preprocessing “cleaned” data by deleting inconvenient rows.

### 3.6 Chapter IV.3–IV.4 — Data-mining methodology and model development

**Goal:** Let a knowledgeable reader judge the modelling.

- Define the classification task and positive class.
- Explain each algorithm's principle before its configuration.
- Report the actual search method, folds, scoring, and parameters.
- Explain why accuracy is not the selection metric.
- Present baseline and optimized results separately.
- Explain the confusion matrix in business terms.
- Explain threshold selection as a training-only decision.
- Justify the final model with evidence, including trade-offs.
- Treat K-Means as a separate unsupervised task and explain k selection.
- State limitations of the models and the evaluation.

**Common mistake:** Presenting only the best numbers, hiding baseline comparison, or implying the test set selected the model.

### 3.7 Chapter IV.5 — System design and implementation

**Goal:** Show how artifacts become a usable DSS.

- Start with the architecture and module responsibilities.
- Explain each page in terms of the user's task, not just the widgets.
- Explain validation and error states.
- Show the data/model flow from raw input to output.
- Explain the artifact contract and integration checks.
- State clearly that no database is implemented and that storage is CSV/joblib.
- Use real screenshots with captions and interaction explanations.
- Explain the design system briefly; do not let UI detail overshadow functionality.
- Include responsive evidence but do not claim pixel-perfect quality without measurement.

**Common mistake:** A screenshot gallery with no explanation, or claiming features that were not implemented.

### 3.8 Chapter IV.6–IV.7 — Testing, results, and achievements

**Goal:** Provide verifiable evidence.

- Explain the test strategy and environment first.
- Use test IDs and a traceability table.
- Report actual commands and outputs.
- Separate model results from UI/functional tests.
- Include edge cases and error handling.
- State what was not tested.
- Do not invent execution times; if not measured, say so.
- Explain what each test proves and what it does not prove.

**Common mistake:** Reporting only “all tests passed” without test cases, inputs, or evidence.

### 3.9 Chapter V.1–V.6, V.10 — Business analysis and assessment

**Goal:** This is the ISM heart of the report.

- Interpret metrics in managerial language.
- Explain the cost of false positives and false negatives without inventing amounts.
- Discuss each segment's characteristics, observed behaviour, and possible marketing approach.
- Explain how a manager would use the system in a campaign workflow.
- Separate measured results from expected business value.
- Map the project explicitly to DSS, BI, data mining, IS components, process improvement, and competitive advantage.
- Discuss risks: bias, privacy, over-reliance, generalisation, dataset age.
- Evaluate whether objectives were achieved; be critical, not promotional.

**Common mistake:** Repeating the classification metrics without managerial interpretation, or claiming ROI without cost data.

### 3.10 Chapter V.11 — Overall assessment

**Goal:** Close with a clear, calibrated answer.

- Summarise the problem, method, system, and findings.
- State which objectives were achieved, partially achieved, or not achieved.
- Highlight 4–6 key findings with evidence.
- Explain the contribution to ISM.
- Consolidate limitations without introducing new ones.
- Propose realistic, prioritised future work.
- End with a defensible conclusion, not a slogan.

**Common mistake:** Introducing new results or overclaiming impact in the final paragraph.

---

## 4. Handling Evidence and Uncertainty

### 4.1 The evidence rule

Every factual sentence must be traceable to one of:

- A repository file or artifact.
- A test output.
- A cited academic or credible source.
- A documented stakeholder statement.
- A clearly labelled assumption.

If you cannot trace it, remove it or mark it as an assumption.

### 4.2 Verified project numbers

Use the fact sheet in `fillable_report_template.md`. The most important values:

- 45,211 customers; 17 attributes; 5,289 subscribers (11.70%).
- 36,168 training / 9,043 test; 1,058 test subscribers.
- Random Forest, threshold 0.20.
- F1 0.4902; recall 0.5321; precision 0.4544; ROC-AUC 0.8046; PR-AUC 0.4557.
- TN 7,309; FP 676; FN 495; TP 563; 1,239 predicted positives.
- K-Means k=4; sizes 11,833 / 890 / 5,696 / 17,749; observed rates 10.39% / 14.49% / 21.01% / 9.44%.
- 57 automated tests passed in recorded runs.

**Always verify against the current repository before submission.** If a number changes, update every occurrence.

### 4.3 Describing limitations

Use this three-part pattern:

1. **What the limitation is.**
2. **Why it matters.**
3. **How it affects interpretation or what would fix it.**

Example:

> The Phase 2 preprocessing pipeline was fitted before Phase 4 cross-validation. This may make the cross-validation estimates slightly optimistic for the preprocessing step, although the test set remained untouched. A production retraining pipeline should fit preprocessing inside each fold.

### 4.4 Describing unimplemented features

Use explicit language:

> A database was not implemented in this version. The system uses CSV files and joblib artifacts, which is sufficient for a local single-user prototype but does not provide transactional integrity, concurrent access, or persistent upload history.

Do not write “the system uses a database” or imply SQLite exists.

---

## 5. Figures and Tables

### 5.1 Figure rules

- Number by chapter: Figure 4.1, Figure 5.2.
- Caption below the figure.
- Explain the figure in the text before or after it.
- Include a source note: “Source: author's analysis” or the citation.
- Use readable resolution; do not stretch screenshots.
- Crop only irrelevant browser chrome, not labels or legends.
- For screenshots, state route, viewport, and user action in the caption or surrounding text.
- Do not use a mock-up unless clearly labelled and necessary.

**Suggested caption pattern:**

> Figure 6.6: Individual prediction result for a sample pre-call profile. The result shows a 36.2% estimated probability, the 0.20 decision threshold, and the “Likely to subscribe” cue. Source: author's screenshot of the running application, [date].

### 5.2 Table rules

- Number by chapter: Table 5.2.
- Caption above the table.
- Keep columns meaningful; avoid 20-column tables in the main body.
- Define abbreviations in a note.
- Align decimals consistently.
- Put full raw outputs in appendices.
- Every table must be referenced in the text.

### 5.3 Chart integrity

- Do not truncate axes to exaggerate differences.
- Label units (%, EUR, customers).
- Show sample sizes where rates are compared.
- Distinguish observed rates from model probabilities.
- Do not use causal language for bar charts of historical rates.
- Keep chart colours consistent with the design system if reusing app screenshots.

---

## 6. Citations and References (APA 7)

### 6.1 In-text citations

- Paraphrase: (Moro et al., 2014).
- Narrative: Moro et al. (2014) found...
- Direct quote: include page number.
- Dataset: cite both the dataset and the introductory paper where appropriate.
- Software: cite if required by the lecturer; otherwise mention version in text.

### 6.2 Reference list

- Alphabetical by author surname.
- Hanging indent.
- Consistent DOI/URL format.
- Verify every entry; do not trust automatically generated citations.
- Do not include sources you did not read.
- Do not include Wikipedia or random blogs for academic claims.
- Mark uncertain entries `[VERIFY]` until checked.

### 6.3 Suggested source map

| Topic | Source type | Example starting point |
|---|---|---|
| Dataset | UCI repository + paper | Moro, Rita, & Cortez (2014); Moro, Cortez, & Rita (2014) |
| DSS | Textbook/peer-reviewed | Power (2002); Sharda et al. (2020) |
| BI | Peer-reviewed | Chen et al. (2012) |
| ISM | Textbook | Laudon & Laudon (2022) |
| Decision Tree | Peer-reviewed | Quinlan (1986) |
| Random Forest | Peer-reviewed | Breiman (2001) |
| K-Means | Classic proceedings | MacQueen (1967) |
| Silhouette | Peer-reviewed | Rousseeuw (1987) |
| ROC | Peer-reviewed | Fawcett (2006) |
| PR/imbalance | Peer-reviewed | Saito & Rehmsmeier (2015) |
| CRISP-DM | Proceedings | Wirth & Hipp (2000) |

**Still required:** 3–5 related bank-marketing/data-mining studies beyond the dataset paper, plus recent DSS/BI-in-banking and responsible-AI sources.

---

## 7. Integrating Four Writers

### 7.1 Draft workflow

1. Each member writes in the shared template, using their assigned sections.
2. The primary author completes a full draft before the reviewer edits.
3. The reviewer comments on evidence, logic, and consistency; the author resolves comments.
4. The lead integrates, not rewrites, and checks cross-chapter consistency.
5. A second reader checks the whole document for flow and repeated content.

### 7.2 Consistency checks after integration

- Project title identical everywhere.
- Terminology table followed.
- Metric values identical across the abstract, Chapters IV and V.
- Figure/table numbers sequential and referenced.
- No duplicated paragraphs from different members.
- Same threshold (0.20) and model name everywhere.
- Same dataset dimensions everywhere.
- `duration` exclusion stated consistently.
- “No database” and “local prototype” claims consistent.
- Limitations not contradicted by conclusions.

### 7.3 Version control

Use clear filenames:

```text
report_v0.1_YYYY-MM-DD_M1_ch4.docx
report_v0.2_YYYY-MM-DD_M4_integrated.docx
report_v1.0_YYYY-MM-DD_final_review.docx
```

Keep a version log with author, date, changes, and reviewer. Never email multiple conflicting “final” files.

---

## 8. Writing About Results Without Overclaiming

### 8.1 Model results

Use this pattern:

> At the selected threshold of 0.20, the Random Forest identified 1,239 test customers as likely subscribers. Of these, 563 actually subscribed, while 676 did not. The model also missed 495 actual subscribers. This illustrates the precision–recall trade-off: the operating point favours finding more subscribers at the cost of additional false positives.

Then explain the managerial implication and the missing cost data.

### 8.2 Segment results

Use this pattern:

> Cluster 2 contains 5,696 customers (15.7% of the training set), with a mean age of 38.3 years, a median balance of €538, and prior contact for every customer. Its observed subscription rate is 21.01%, compared with 11.70% overall. Because the rate is calculated after clustering and the silhouette is modest, the segment should be treated as a descriptive targeting aid, not a causal explanation.

### 8.3 Business value

Use this pattern:

> The system is expected to reduce wasted contact effort by ranking customers before a campaign. This benefit is plausible because the model enriches the contact list relative to the base rate, but it has not been measured in monetary terms because the dataset contains no campaign cost or revenue data.

---

## 9. Recommended Writing Schedule

Assume three weeks. Adjust to the real deadline.

### Week 1 — Evidence and technical chapters

- Day 1: Freeze fact sheet; verify metrics; assign sections.
- Day 2–3: Member 1 completes Chapter IV.1–IV.2; Member 2 completes Chapter IV.3–IV.4 tables/figures.
- Day 4–5: Member 3 captures screenshots and drafts Chapter IV.5.
- Day 6: Member 4 drafts requirements/architecture (Chapter III) and test plan.
- Day 7: Group review of technical chapters; resolve missing evidence.

### Week 2 — Analysis and integration

- Day 8–9: Member 2 and Member 4 write model/business interpretation (V.1–V.2).
- Day 10: Member 4 writes ISM/business value/limitations (V.4–V.6, V.10).
- Day 11: All write theory/literature sections; Member 4 integrates Chapter II.
- Day 12: Member 4 drafts Chapters I and V.11.
- Day 13: Full-group cross-review; fix inconsistencies.
- Day 14: Run final tests; update Chapter IV.6 with actual output.

### Week 3 — Polish and submission

- Day 15: Write abstract and front matter.
- Day 16: Verify references, figures, and tables.
- Day 17: Formatting, plagiarism check, word count.
- Day 18: Final proofread by all four members.
- Day 19: Build final PDF/DOCX; check submission system.
- Day 20: Presentation rehearsal and Q&A practice.

---

## 10. Final Quality Checklist

### Argument and content

- [ ] The report explains why this is an ISM/DSS project, not only an ML exercise.
- [ ] The business problem is clear and evidence-based.
- [ ] Objectives are measurable and mapped to evidence.
- [ ] Theory is applied, not just summarised.
- [ ] Requirements trace to features and tests.
- [ ] Data decisions are justified.
- [ ] Model choices are justified with actual metrics.
- [ ] The system is explained as a user-facing DSS.
- [ ] Business interpretation is distinct from technical results.
- [ ] Limitations are honest and specific.
- [ ] The conclusion answers the research questions.

### Evidence

- [ ] Every number is traceable.
- [ ] Every figure/table is referenced and captioned.
- [ ] Screenshots are from the final app.
- [ ] Test logs are dated and real.
- [ ] References are verified and consistent.
- [ ] No fabricated findings, costs, or stakeholder claims.
- [ ] No claim of a database or production deployment.
- [ ] `duration` exclusion is consistent.

### Writing

- [ ] Formal academic English.
- [ ] Consistent terminology.
- [ ] No repeated sections.
- [ ] Paragraphs have one main idea.
- [ ] Transitions connect chapters.
- [ ] Acronyms defined at first use.
- [ ] Spelling and grammar checked.
- [ ] Word count within limit.

### Formatting

- [ ] University template followed.
- [ ] Margins, font, spacing, and page numbers correct.
- [ ] Cover page complete.
- [ ] Table of contents updated.
- [ ] Lists of figures/tables updated.
- [ ] References formatted consistently.
- [ ] Appendices labelled and referenced.
- [ ] PDF/DOCX filenames follow instructions.
- [ ] Contribution matrix signed.
- [ ] Plagiarism/AI-use declaration completed if required.

---

## 11. Presentation Guidance

- Tell the business story first; do not open with a library list.
- Show one clear metric table and one clear cluster visual, not every chart.
- Demonstrate the system live if possible; have screenshots as backup.
- Explain one prediction result and one batch workflow end to end.
- State limitations before the audience asks.
- Give each member a substantial speaking role.
- Rehearse timing and transitions.
- Prepare answers for likely questions: Why Random Forest? Why 0.20? Why not accuracy? Why no database? Is this causal? How would a bank deploy it? What about privacy? Why is the silhouette low?
- End with a clear conclusion and future work, not a thank-you slide alone.
