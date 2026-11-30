# Revision package — Precision Prompting (revised submission)

## Contents
- `REVISED_MANUSCRIPT.docx` — revised manuscript (changed passages highlighted); `REVISED_MANUSCRIPT_marked.txt` is the same text with `[new]…[/new]` tags for diffing.
- `RESPONSE_TO_REVIEWERS.txt` — point-by-point responses; `COVER_LETTER.txt` — editor cover letter summarizing the major changes.
- `SUPPLEMENTARY_MATERIAL.docx` — appendix, including Supplementary Note 4 (control-arm two-phase sampling design and open-release contents).
- `figures/` — Figures 3a/3b and 4a/4b regenerated from the released result files (300 dpi PNG).
- `results/` — per-item score matrices: `{ICD|MBT}_{Model}_FULL_scoretable.csv` (baseline vs frozen personalized protocol, complete re-runs, one attempt per item) and `{ICD|MBT}_{Model}_G_arm.csv` (generic structured control under the two-phase design), plus `FULL_summary.csv`, `G_arm_summary.csv` and `DESIGN_G_ARM.md`.
- `responses/` — the actual model response text behind every scored item: `{bench}_{Model}_{qid}.txt` for the personalized arm and `..._G.txt` for control-arm override items.

## Reproducing the manuscript numbers
Every table, figure and statistic in the revised manuscript is computed directly from `results/` by the analysis code in the repository (Precision-Prompting, `results/revalidated` + `revised_submission`). Headline: mean net gain +5.4 pp (ICD-Bench held-out) and +6.6 pp (MedThink-Bench); generic control +1.4 pp; personalized increment over the generic prompt +4.6 pp.
