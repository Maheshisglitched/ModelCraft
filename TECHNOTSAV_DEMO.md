# TECHNOTSAV MechNova — 6–7 minute demonstration

## Project title
**ModelCraft 3.1: An Explainable, Beginner-Friendly No-Code Machine Learning Learning & Deployment Platform**

## Problem statement
Many first-time learners can run a model but struggle to choose features, understand data leakage, interpret validation and explain test results. ModelCraft integrates short learning explanations with a guided, runnable ML workflow, while allowing advanced controls in the same app.

## Suggested live demo: Iris Flowers
Use **Iris Flowers** for a smooth and fast classification demo with a small, widely known sample. For the practical relevance discussion, show the separate **Customer Churn (synthetic)** sample but explicitly label it synthetic. Avoid presenting sample predictions as real-world performance.

### 0:00–0:45 — Introduce the problem
- Define what no-code ML means.
- Point out the **Beginner / Advanced** switch and **Light / Dark** control.
- Explain that changing these controls does not replace the underlying ML engine.

### 0:45–1:30 — Upload and explore
- Choose **Build Model** → Step 1 → **Iris Flowers** → Load sample.
- Show preview, class distribution, columns, and missing values.
- Define **feature** vs. **target** in one sentence.

### 1:30–2:20 — Dataset Doctor and preprocessing
- Visit Data Quality; explain the transparent, heuristic health score.
- In Prepare, select `species` as target and keep four numeric measurements as features.
- Point out training-only imputation and scaling within `Pipeline`.

### 2:20–3:40 — Training and validation
- In Beginner Mode choose **Logistic Regression**; train.
- Explain classification and why cross-validation is performed on development data.
- Optionally switch to Advanced Mode and add a Decision Tree for CV comparison.
- The CV leaderboard uses mean validation score, **not** test results.

### 3:40–4:40 — Evaluation
- Show Accuracy, Precision, Recall, Macro F1 and the confusion matrix.
- Explain which classes were confused, and why test results don't guarantee future performance.

### 4:40–5:30 — Prediction
- Enter one flower's measurements and predict a species.
- Show probability scores as estimates (not necessarily calibrated).
- Download a blank CSV template for batch inference.

### 5:30–6:30 — Deployment export
- Click **Export** to download the standalone Streamlit prediction app ZIP.
- Mention it includes the fitted preprocessing pipeline, metadata and README.
- Explain that deployment to GitHub/Streamlit Community Cloud requires a **separate, user-controlled step**.

## Judges' likely questions

**Q: What's your technical innovation?**  
A: Rather than only automating model fitting, the application combines a learning hub, a guided model-building sequence, transparent data diagnosis, validation-based comparison, model explanations and deployment export, all using one underlying ML engine.

**Q: How do you avoid leakage?**  
A: The train/test split happens before fitting preprocessing statistics. Pipelines are refitted within CV folds. Model selection uses development-data validation rather than test scores. We explicitly warn about suspicious columns and cannot automatically detect all possible leakage.

**Q: Is the dataset quality score scientifically validated?**  
A: No. It's an explainable heuristic based on missing values, duplicates, identifiers and related signals. The score prompts human review.

**Q: Do you use a paid LLM to teach ML?**  
A: No. Lessons and rule-based recommendations are local and deterministic. That helps with transparency, offline content and cost.

**Q: Why two modes?**  
A: Beginners need conceptual guidance and safe defaults. Advanced learners want model comparisons and tuning. The fitted-engine implementation is shared so the basic path isn't an inaccurate toy model.

**Q: Can this deploy directly from the app?**  
A: It exports a separate inference app; it does not automatically deploy or create cloud accounts. Users deploy manually after validating inputs and security.

**Q: Is this ready for clinical, financial or business decisions?**  
A: No. Real deployment would need domain-specific data quality, permission, monitoring, bias checks, drift checks and security controls. It's an educational prototype and demonstration tool.

## Pre-demo checklist

- Use a clean Python 3.13 virtual environment and install requirements ahead of time.
- Open the app locally and confirm sidebar, theme switch and navigation in a real browser.
- Complete the full Iris workflow once and verify one single and batch prediction.
- Check that `my_ml_prediction_app.zip` contains all five files and runs locally.
- Keep offline presentation screenshots as a fallback for weak Wi-Fi.
- Avoid showing private or personally identifiable training data on stage.
