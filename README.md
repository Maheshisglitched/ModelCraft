# ModelCraft 3.2 — Studio Minimal (logo & theme fixes)

**Learn → Build → Evaluate → Deploy**  
A beginner-friendly machine-learning teaching and experimentation application, with advanced controls for model comparison. Built with **Streamlit, Python, pandas, scikit-learn, and Plotly**.

**Design:** Studio Minimal: warm off-white and sage in Light Mode; charcoal and muted emerald in Dark Mode. Both share the same navigation and ML engine.

## Quick start on Windows (recommended Python 3.13)

1. **Extract the ZIP first.** Open the **ModelCraft-3.2-Contrast-Fixed** folder; `app.py` and `requirements.txt` should be visible in that same directory.
2. Double-click **`start_windows.bat`**. It prefers Python 3.13, creates an isolated `.venv`, installs only the app dependencies, then launches Streamlit.
3. Open the URL printed in the terminal (usually **http://localhost:8501**).

### Manual startup using VS Code PowerShell

Open a terminal **in the folder containing `app.py`** and run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --prefer-binary --timeout 120 --retries 5 -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The commands **do not need PowerShell activation**, so they avoid the `Activate.ps1` execution-policy problem. If `py -3.13` is unavailable, install/use a compatible Python version and replace it with `python`.

### Quick troubleshooting

- **`No such file or directory: requirements.txt`**: run `pwd` and `dir`; `cd` into the extracted project folder.
- **`No module named streamlit`**: check the interpreter; install requirements with the **same** Python/venv you use to run the app.
- **Interrupted pip download / Pygments errors**: retry the command using a stable connection and the included `--timeout/--retries` options. Do not run two pip installations into the same environment simultaneously.
- **Port 8501 in use**: start with `python -m streamlit run app.py --server.port 8502`, then open http://localhost:8502.
- **Don't click VS Code's “Run Python File” button**: use `python -m streamlit run app.py`.
- **No sidebar**: open the menu/sidebar toggle in the top left; widen the browser window. Navigation is always rendered as a standalone sidebar component.

## Using the application

The permanent sidebar contains **Home, Build Model, Learning Hub, Concept Playground, Experiments, Export & Deploy, and Settings**. It also has **Beginner / Advanced** and **Light / Dark** controls.

### Eight-step Build Model workflow

1. **Upload** a CSV/TSV/TXT/XLSX file (up to 20 MB), or choose one of five teaching samples.
2. **Explore** rows, columns, missing values, and distributions.
3. **Data Quality**: inspect the heuristic score, missing values, duplicates, possible identifiers, and warnings.
4. **Prepare**: choose a target and input features. Preprocessing occurs within the ML pipeline, fitted on development data only.
5. **Train**: train a model, view development-only CV scores and choose a final model. Advanced Mode supports multiple estimators and small parameter searches.
6. **Evaluate**: interpret held-out test metrics, error analysis and feature importance.
7. **Predict**: generate a single prediction, or upload a CSV for batch predictions.
8. **Export**: download the fitted pipeline, a report, or an independent Streamlit prediction-app ZIP.

A step is accessible only when its prerequisites are complete. Use the stage controls or Previous/Continue buttons to move through the process. **Changing data or preprocessing invalidates the active trained models.** Theme and experience-mode changes do **not**.

### Beginner versus Advanced

| Beginner | Advanced |
| --- | --- |
| One algorithm, recommended defaults | Multiple models and advanced preprocessing |
| Plain-language explanations at each stage | Comparison and controlled hyperparameter searches |
| Guided process with safe next steps | More chart detail and CV information |
| Same fitted ML engine | Same fitted ML engine |

### Learning features

- **Learning Hub:** eight short, offline lessons, an ML glossary and quizzes; results stored only in session state.
- **Concept Playground:** KNN, decision tree, train-test split and linear-regression interactive examples with synthetic data.
- **Dataset Doctor and Recommendations:** transparent rules and explanatory suggestions, **not** claims of scientific validation.

## Technical structure

```text
app.py                       Streamlit entry point
core/navigation.py           Permanent routes and stage prerequisite rules
core/state.py                Session state; page state is never a widget key
core/theme.py                Two visual palettes and Plotly compatibility
core/training.py             Verified ML engine facade and CV ranking
core/data.py                 Validated upload facade
core/deployment.py           App-export facade
screens/                     Home, builder, learning, playground, experiments, deploy, settings
components/                  Sidebar, workflow stepper, chart helpers
mlstudio/                    Preserved and refined original scikit-learn engine
content/lessons.json         Eight offline educational modules
 data/samples/               Five built-in teaching datasets
tests/                       ML, navigation, dark/light, export and UI mock smoke tests
.streamlit/config.toml       Upload limit and default startup theme
requirements.txt             Runtime dependencies only
requirements-dev.txt         pytest and developer dependencies
start_windows.bat            Windows environment and startup helper
```

## How the ML evaluation works

Input features/targets are validated before training. Numeric/categorical preprocessing is bundled in a scikit-learn `Pipeline` and `ColumnTransformer`. The engine makes one stratified train-test split for suitable classification data, then uses cross-validation on **development rows** to compare candidates. The builder intentionally hides test metrics until the final evaluation page, and never sorts the leaderboard using test metrics. Small-class validation and oversized datasets receive limitations or warnings.

**Caveat:** The underlying training engine computes held-out test results for each candidate during fitting. The UI and model choice do not use those scores before evaluation, but this is not a full experiment registry with a separately enforced test-evaluation lock. Avoid repeatedly changing choices after looking at test metrics.

The **Dataset Health Score** is a teaching heuristic, not a certified quality metric. Feature importance shows model associations, **not** causation. Predictions are estimates, not guaranteed outcomes.

## Deployment export

The exported prediction ZIP has its own `app.py`, `model.joblib`, `metadata.json`, `requirements.txt`, and `README.md`. It loads **only the bundled model** you trained in your session. No new training dataset is included. You must test it and publish it manually through your own GitHub repository and Streamlit Community Cloud. See the exported README for exact steps.

`joblib` uses pickle-based serialization and can run code when loading. Do not accept untrusted `.joblib` uploads, and don't publish confidential datasets or models.

## Data privacy & limits

- No logins, paid APIs, external AI inference, permanent databases, or automatic cloud model deployment.
- Uploaded files, active model objects and experiment history reside in the current Streamlit session. Session expiry or server restart can remove them; download reports when needed.
- Training is capped at 50,000 rows by the app wrapper, and training-fold cross-validation may be skipped beyond 12,000 rows to reduce cloud resource use. Browser performance depends on the dataset and hosting limits.
- Synthetic customer-churn and house-price samples are educational. They are **not** evidence about actual customers or housing markets. The breast-cancer sample is for ML education only and must **not** be used for diagnosis.

## Testing

For developers, install the extras in a separate development environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The included tests cover training/evaluation, recommendations/quality diagnostics, stage rules, export parity, lesson quizzes, training tuning, and a **Streamlit mock** execution of screens. A mock UI test is not a real browser test; verify actual light/dark interactions and deploying on your machine before a competition demo.

See **TECHNOTSAV_DEMO.md** for the exhibition script and **VERIFICATION_REPORT.md** for checks and limitations.


## ModelCraft 3.2: Dark Mode message contrast
The v3.2 release switches the app's status, warning, information and error panels to explicit theme-aware components. Earlier versions displayed pale Streamlit notices with nearly invisible pale text in Dark Mode. All main-app notices now render with the same readable foreground/background palette, independent of Streamlit's alert markup.

For a clean verification alongside an older running version, run `python -m streamlit run app.py --server.port 8504` and open `http://localhost:8504/`.

Test **Light and Dark** after training Iris Flowers or Breast Cancer (Wisconsin), then open **Export & Deploy**. The `Model ready` and `This does not automatically publish anything` notices must be readable without selecting the text.

## 3.3 — Algorithm choice explanations & Help / Feedback

Step **5 · Train** now contains a beginner-friendly explanation of **every supported algorithm**, including why each is considered, why it is not the initial recommendation, and where it may struggle. The recommended first algorithm is a heuristic baseline, **not a claim that it will be most accurate**. Classification and regression use separate algorithm families.

The new **Help & Feedback** sidebar page includes common questions, a feature-suggestion / problem-report form and an email-draft link. It does not send mail itself; the learner opens their own email application and chooses to send. There is no external API, paid dependency, storage of learner messages on a server, or automatic collection of datasets.

### Set up your support address before making ModelCraft public

The support address is deliberately **not hardcoded**. Choose one of:

1. Create `.streamlit/secrets.toml` on your computer, containing `MODELCRAFT_SUPPORT_EMAIL = "YOUR_ACTUAL_EMAIL@example.com"` (replace with an email you control). You can copy `.streamlit/secrets.toml.example`. The real secrets file is excluded by `.gitignore`.
2. Set the environment variable `MODELCRAFT_SUPPORT_EMAIL` on your host / in your Streamlit Community Cloud app secrets.

Restart the Streamlit app. Open **Help & Feedback**, prepare a message, and verify that it opens a draft addressed to you. **A mail client must be configured on the learner's device** to use the mailto link. Until you configure your email, visitors can still prepare and copy feedback, but cannot send it through the app.

**Privacy:** Advise users not to put sensitive personal records, datasets or credentials in feature requests. This basic email support is not a helpdesk, ticket database or automated mail service.
