---
title: SECOM Failure Screening
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
---
# Manufacturing Failure Prediction Under False-Alarm Constraints

Can we identify failed line tests while limiting extra inspections of passing units? This retrospective study uses anonymous production records. It cannot establish measurement availability before testing, a physical root cause, or actual factory savings.

## Reproduce
- Colab: upload SECOM.ipynb alone. Use CPU. Uncomment and run the installation line in a fresh runtime, then restart if prompted. Run all remaining analysis cells. If UCI is unavailable, upload the supplied archive to data/secom.zip. Download the executed notebook and run.zip before disconnecting. The optional last cell launches a temporary demo. The notebook writes study.py and app.py during export; use a fresh directory if editing scripts.
- Local (Python 3.12): in an isolated environment run `python -m pip install -r requirements.txt`, then `python study.py`, then `python app.py`. Open the local URL. For notebook editing install Jupyter separately. Only load trusted model files.
- GitHub: extract this folder into your course repository under a project subfolder. Review and adapt the work, save your executed notebook with outputs, document contributions/assistance according to course rules, and commit meaningful changes as you make them. Push the folder contents, not just the ZIP. Put the demo URL here after deployment.
- Persistent demo: create a Gradio Hugging Face Space. Copy README.md (including YAML), requirements.txt, app.py, models.joblib and results/ into its root. Preserve paths. If the web uploader rejects model binaries, use the Hugging Face upload client with large-file support. Check build logs and test the link signed out if public. Keep a local backup.

## Evidence
Read results/splits.csv, validation.csv, test.csv, average_precision.csv, time.csv, masking.csv and impact_per_1000.csv. Rates are fractions. Blank precision means no flags. A cutoff above 1 implements the flag-nobody rule. See predictions.csv for row-level audit and the PNGs for slides. The 40-feature names are positional, one-based. Input count measures dimensionality, not tree size or installed sensor cost.

Both models use balanced class weights. The training median and zero-variance filter leave 468 inputs. The reduced pipeline ranks training columns by univariate ANOVA F score. It does not guarantee independence. Regularized logistic regression uses standardized inputs and C=0.1; the forest uses 300 trees and minimum leaf size 2. Thresholds maximize validation recall within each target, breaking ties by fewer false positives then higher cutoff. No refitting after threshold selection. No test tuning. Rates may vary with package versions. Random masking repeats ten times per nonzero level. Prevalence scenarios assume conditional error rates stay fixed.

## Data credit
Michael McCann and Adrian Johnston, SECOM (2008), UCI Machine Learning Repository, https://doi.org/10.24432/C54305. Original archive included unmodified under https://creativecommons.org/licenses/by/4.0/ . Derived files rename columns, sort, recode labels, subset rows or add predictions. The raw matrix has 590 columns despite UCI's 591 listing. Test records are historical examples, not fresh evidence after model revisions.
