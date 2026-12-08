# Final Report Working Documents

This folder contains the fillable academic report framework for the ISM project
**Bank Marketing Success Prediction and Customer Segmentation Using Data Mining**.

## Word deliverables

| File | Use |
|---|---|
| `fillable_report_template.docx` | The report to fill in. 45 pages, 36 tables, cover page, front matter, chapters I–V, appendix, references. |
| `report_outline.docx` | Detailed chapter-by-chapter plan with evidence requirements. |
| `member_contribution_matrix.docx` | Four-member ownership, RACI, and cross-review plan. |
| `evidence_checklist.docx` | Register of every figure, table, test, reference, and missing item. |
| `report_writing_guide.docx` | Academic writing rules, chapter guidance, and quality checklist. |

The Markdown `.md` files with the same names are the editable sources.
The Word files are generated from them.

The main report follows the format of the reference internship report:
US Letter, 1.5-inch left margin, Times New Roman 12 pt, double-spaced
justified body text, Roman-numeral chapters, captioned tables and figures,
centered page numbers, and a cover/acknowledgments/TOC/lists front matter.

## Regenerate the main report

```powershell
python reports\final_report\tools\build_formatted_report.py --out "$env:TEMP\opencode\pass1.docx"
# open pass1.docx in Word, save as PDF, then build the page map:
python reports\final_report\tools\make_pagemap.py "$env:TEMP\opencode\pass1.pdf" `
  --source reports\final_report\fillable_report_template.md `
  --out "$env:TEMP\opencode\pagination.json"
python reports\final_report\tools\build_formatted_report.py `
  --pagemap "$env:TEMP\opencode\pagination.json" `
  --out reports\final_report\fillable_report_template.docx
```

The page map fills the real page numbers in the table of contents and the
lists of figures and tables. Rerun the two-pass build after large edits.

## Regenerate the supporting Word files

```powershell
python reports\final_report\tools\md_to_docx.py
```

Requirements: `python-docx` (already installed). The supporting documents keep
their own simpler styling; only the main report uses the reference format.

## Order of use

1. `report_outline` — understand the structure and evidence needs.
2. `member_contribution_matrix` — assign sections and reviewers.
3. `fillable_report_template` — write the report.
4. `evidence_checklist` — collect and verify every asset.
5. `report_writing_guide` — keep the four writers consistent.

## Non-negotiable accuracy rules

- Verify every metric against `models/best_model_metadata.json` and the phase reports.
- Do not claim a SQLite/database implementation; none exists.
- Do not claim production deployment, authentication, or measured ROI.
- Do not use `duration` in prediction; it is excluded to prevent leakage.
- Do not present K-Means segments as causal or definitive.
- Mark unavailable evidence as unavailable; never invent results, costs, or stakeholders.
