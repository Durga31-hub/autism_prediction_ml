# Autism Spectrum Disorder Prediction System

A web-based ASD screening support system that collects behavioral observations and selected history information, sends the input to a Flask API, and returns a machine-learning prediction, probability, and top SHAP-based contributing factors.

This project is intended for educational and research use. It provides a screening-oriented prediction and does not diagnose autism.

## Project Overview

The application helps users enter ten behavioral observations and selected demographic/history fields through a browser interface. A Flask backend prepares the input, loads a trained Gradient Boosting model, and returns:

- A `YES` or `NO` prediction label.
- The model's probability for the `YES` class.
- The five feature contributions with the largest absolute SHAP impact.

Early ASD screening and awareness can help families and caregivers recognize when a professional evaluation may be appropriate. The project uses machine learning to identify patterns in the provided screening data, but a model result cannot replace a clinical assessment.

The project is suitable for:

- Students and developers learning an end-to-end ML application workflow.
- Recruiters and technical interviewers reviewing a Flask, ML, and browser-based project.
- Educational demonstrations of screening data preprocessing, model inference, and explainability.

## Key Features

- Browser-based screening form for ten behavioral questions (`A1`-`A10`), with empty disabled placeholders requiring intentional answers before submission.
- Demographic/history fields for sex, jaundice history, and family history of ASD (`sex` is used only for report display and is not passed to the model).
- Flask JSON API with a `POST /predict` endpoint and strict input validation (JSON object check, 12 required features, binary integer `0`/`1` validation for `a1`-`a10`, case-insensitive category validation against saved encoders for `jaundice`/`family_asd`).
- Distinct HTTP `400` validation errors and generic HTTP `500` responses with server-side exception logging.
- Gradient Boosting classification using a serialized `joblib` model.
- Probability output for the positive (`YES`) class on the main UI, and predicted-class `Model Confidence` in the generated PDF report.
- Label encoding of categorical input values without silent fallbacks to zero.
- SHAP-based top-five signed feature explanations (log-odds relative to `YES`) for each prediction.
- Runtime horizontal diverging bar chart generated with Chart.js (red = towards ASD, green = away from ASD).
- Browser-generated PDF report using html2pdf.js with safe DOM text insertion for SHAP factors.
- Separated frontend error handling for network errors, invalid/non-JSON/HTTP error responses, and UI rendering errors.
- Health check endpoint at `GET /health`.
- CORS enabled for the Flask application.
- Explicit static routes (`/`, `/style.css`, `/script.js`) so project files, datasets, and model artifacts are not exposed by a catch-all static route.

The repository does not implement authentication, persistent user accounts, database storage, committed automated test suites, or a separate frontend build process.

## Technology Stack

### Programming Languages

- Python
- JavaScript
- HTML
- CSS

### Frontend

- HTML5 and CSS3
- Vanilla JavaScript
- Chart.js for the runtime explanation chart
- html2pdf.js for PDF report generation
- Google Fonts for `Inter` and `Outfit`

### Backend

- Flask
- Flask-CORS
- Gunicorn in the Heroku-style `Procfile`

### Machine Learning and Data Science

- pandas
- NumPy
- scikit-learn
- imbalanced-learn (`SMOTE`)
- joblib
- SHAP

### Database

- No database is implemented or used by the application.

### Deployment and Hosting

- Single-service Render deployment configuration via `.python-version`, minimal UTF-8 `requirements.txt`, and Gunicorn `Procfile`.
- Unused legacy Vercel configuration remains in `vercel.json` (ignored by Render).
- Local verification is complete, but no live Render deployment URL exists yet.

### Development Tools

- Python virtual environments
- `pip` and `requirements.txt`
- Git

## Project Architecture

```mermaid
flowchart LR
    U[User] --> F[Browser UI<br/>index.html, script.js, style.css]
    F -->|POST /predict JSON| A[Flask app.py]
    A -->|Serve static UI| F
    A -->|Load serialized artifacts| M[Gradient Boosting model]
    A -->|Load feature order| N[feature_names.joblib]
    A -->|Load category encoders| E[encoders.joblib]
    N --> D[Build ordered pandas DataFrame]
    E --> D
    D -->|Encoded 12-feature input| M
    M --> P[Prediction and YES probability]
    M --> S[SHAP TreeExplainer]
    S --> X[Top five absolute impacts]
    P --> J[JSON response]
    X --> J
    J --> F
    F --> C[Chart.js explanation chart]
    F --> R[html2pdf.js PDF report]
```

The browser UI is served by Flask from the repository root. The form submits JSON to `/predict`; the backend selects the exact feature order stored in `feature_names.joblib`, applies the saved encoders, and invokes the serialized model. SHAP explanations are generated in the request path and returned with the prediction.

## Dataset Description

The repository includes `Autism_Screening_Data_Combined.csv`.

| Property | Verified value |
|---|---:|
| Records | 6,075 |
| Columns | 15 |
| Target | `Class` |
| Positive class (`YES`) | 1,804 |
| Negative class (`NO`) | 4,271 |
| Missing values | 0 |

The dataset source and original collection/citation are not documented in the repository. The source should therefore be treated as unspecified.

### Input Features

The raw CSV contains:

| Feature | Raw type | Model use |
|---|---|---|
| `A1`-`A10` | Integer (`0` or `1`) | Included |
| `Age` | Integer | Excluded |
| `Sex` | Object/string | Excluded |
| `Jauundice` | Object/string | Renamed to `jaundice`, included |
| `Family_ASD` | Object/string | Included |
| `Class` | Object/string | Target |

The final model uses these 12 features:

- `a1` through `a10`
- `jaundice`
- `family_asd`

The frontend collects `sex`, but `model.py` removes `sex` before training and `app.py` selects the saved 12-feature order before inference. Therefore, sex is not used by the deployed model.

The target values are `NO` and `YES`. The saved target encoder maps `no` to class `0` and `yes` to class `1`.

### Dataset Limitations

- The original dataset source is unspecified.
- The repository does not document collection dates, geography, age range, or clinical validation.
- The class distribution is imbalanced: 70.3% `NO` and 29.7% `YES`.
- The project does not include external validation or a second dataset.
- The dataset is used for a single train/test split; the repository does not show cross-validation.
- `age` and `sex` are excluded from the deployed model.

## Data Preprocessing

The actual preprocessing in `model.py` is:

1. **Load and normalize columns**
   - Read `Autism_Screening_Data_Combined.csv`.
   - Strip whitespace from column names.
   - Convert names to lowercase.
   - Rename the raw `jauundice` typo to `jaundice`.

2. **Remove missing rows**
   - `df.dropna()` removes any row with a missing value.
   - No imputation method is implemented.

3. **Encode categorical values**
   - `LabelEncoder` is applied to object columns.
   - Values are converted to strings and lowercased before fitting.
   - A separate encoder is saved for every categorical column in `models/encoders.joblib`.
   - The saved target encoder converts the model's `0`/`1` prediction back to `no`/`yes`.

4. **Select features**
   - `class`, `age`, and `sex` are removed from the feature matrix.
   - The remaining 12 columns are saved in `models/feature_names.joblib`.

5. **Split the data**
   - 80% training and 20% test data.
   - `random_state=42`.
   - Stratification preserves the class distribution in both subsets.

6. **Handle class imbalance**
   - The code calculates the minority-to-majority ratio in the training target.
   - SMOTE is applied when the ratio is below `0.7`.
   - Current training ratio: approximately `0.4223`, so SMOTE is applied.
   - SMOTE uses `k_neighbors=3` and `random_state=42`.

7. **Train without scaling**
   - Gradient Boosting receives the encoded, SMOTE-resampled training data without a `StandardScaler`.

The separate `train_model.py` comparison script also creates a `StandardScaler` for Logistic Regression and KNN. It does not save that scaler and does not use it in the Flask application.

## Machine Learning Models

### Final Deployed Model: Gradient Boosting

`model.py` creates and saves a `GradientBoostingClassifier`:

- `n_estimators=300`
- `learning_rate=0.05`
- `max_depth=3`
- `subsample=0.8`
- `random_state=42`

Gradient Boosting builds a sequence of decision trees, where each new tree reduces the errors made by the preceding ensemble. It is suitable here because the input consists of a small set of encoded binary/categorical features and the repository reports strong held-out accuracy.

The final model is the one loaded by `app.py` from `models/autism_model.joblib`. The repository does not contain an automated model-selection function or a recorded selection rationale. The current held-out accuracy of `0.9259` is higher than the three comparison-script accuracies, but the code does not perform a single combined comparison and selection run.

### Comparison Models in `train_model.py`

`train_model.py` trains and evaluates these additional models:

| Model | Working principle | Project configuration |
|---|---|---|
| Logistic Regression | Linear decision boundary over encoded features | `max_iter=1000`; scaled input |
| Random Forest | Ensemble of independently trained decision trees | `n_estimators=300`, `max_depth=10`, `class_weight="balanced"` |
| K-Nearest Neighbors | Classifies by nearby training examples | `n_neighbors=7`; scaled input |

The comparison script prints accuracy, classification reports, confusion matrices, and feature importance for Random Forest and Logistic Regression. It does not save these comparison models or a scaler.

## Model Evaluation

The evaluation values below are from the repository's train/test split (`test_size=0.2`, `random_state=42`, stratified).

### Model Comparison

| Model | Accuracy | Precision (`YES`) | Recall (`YES`) | F1 (`YES`) | Confusion Matrix |
|---|---:|---:|---:|---:|---|
| Gradient Boosting | 0.9259 | 0.8073 | 0.9861 | 0.8878 | `[[769, 85], [5, 356]]` |
| Logistic Regression | 0.9202 | 0.80 | 0.97 | 0.88 | `[[767, 87], [10, 351]]` |
| Random Forest | 0.9193 | 0.81 | 0.96 | 0.88 | `[[772, 82], [16, 345]]` |
| KNN | 0.8848 | 0.74 | 0.93 | 0.83 | `[[738, 116], [24, 337]]` |

The confusion matrix order is `[[true NO, false YES], [false NO, true YES]]`.

### Gradient Boosting Class Metrics

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `NO` (`0`) | 0.9935 | 0.9005 | 0.9447 | 854 |
| `YES` (`1`) | 0.8073 | 0.9861 | 0.8878 | 361 |

The repository does not calculate ROC-AUC, precision-recall curves, or cross-validation scores.

## Model Explainability

The Flask API uses SHAP's `TreeExplainer` with the serialized Gradient Boosting model:

1. Compute SHAP values for the current input row (a 2D array of shape `(1, 12)` in log-odds space).
2. Select the signed SHAP vector for the submitted sample.
3. Sort by absolute impact to select the top five contributing factors, keeping each factor's original sign.

For this binary `GradientBoostingClassifier`, SHAP values are always **relative to the `YES` (`ASD`) class**:

- **Positive (`> 0`)**: pushes the prediction **towards ASD (`YES`)** — displayed in **red**.
- **Negative (`< 0`)**: pushes the prediction **away from ASD (`NO`)** — displayed in **green**.
- **Zero (`0`)**: neutral — displayed in **slate**.

The frontend plots these signed values on a **horizontal diverging bar chart centered at `0`** with a direction legend, axis label (`← Away from ASD | SHAP Impact (log-odds) | Towards ASD →`), and signed tooltips. The PDF report lists the signed value alongside its direction (e.g., `Understanding Others: -1.2608 (Away from ASD)`) using safe DOM text nodes (`textContent`) rather than `innerHTML`.

The repository contains no static SHAP image or saved explanation visualization. The explanation chart is generated at runtime in the browser.

## Application Workflow

1. The user opens `/`, which Flask serves via an explicit route from `index.html` (only `/`, `/style.css`, and `/script.js` are served as static files).
2. All screening dropdowns (`A1`-`A10`, `sex`, `jaundice`, `family_asd`) start on an empty disabled placeholder so users must intentionally select every answer.
3. `script.js` checks form validity, converts `A1`-`A10` to integers (`parseInt(value, 10)`), and sends a JSON request to `POST /predict`.
4. `app.py` validates that the request body is a JSON object and that all 12 model features are present.
5. Binary features (`a1`-`a10`) are validated strictly as integer `0` or `1`, and categorical features (`jaundice`, `family_asd`) are validated case-insensitively against their saved `LabelEncoder` categories (`no`, `yes`). Invalid input returns HTTP `400`; unexpected errors are logged server-side and return a generic HTTP `500`.
6. The serialized Gradient Boosting model generates a class prediction and a `YES` probability (`probability = predict_proba(...)[0][1]`).
7. The target encoder converts class `1` back to `yes` and class `0` back to `no`.
8. SHAP computes signed log-odds feature impacts and the API returns the top five by absolute magnitude.
9. The frontend handles network errors, non-JSON/malformed JSON/HTTP status errors, and UI rendering errors separately. On success, it displays the prediction, `ASD Probability` (`P(YES)`), and the signed diverging SHAP chart.
10. The user can generate a PDF report through html2pdf.js. In the PDF, **Model Confidence** displays the probability of the **predicted class**:
    - `YES` prediction: `probability × 100`
    - `NO` prediction: `(1 - probability) × 100`

The frontend also sends `sex` and extra `_str` fields for report display. The backend selects only the 12 saved model features, so `sex` and the `_str` fields do not enter the model.

## Installation and Setup

### Prerequisites

- Python `3.13.7` (specified by `.python-version`)
- `pip`
- A Windows PowerShell or compatible terminal
- Git

The repository's `requirements.txt` contains the 9 pinned runtime dependencies in UTF-8 format (no BOM, LF line endings). Run commands from the repository root because `app.py` loads model files using relative paths.

### 1. Clone the Repository

```powershell
git clone https://github.com/Durga31-hub/autism_prediction_ml.git
cd autism_prediction_ml
```

### 2. Create and Activate a Virtual Environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install Runtime Dependencies

```powershell
python -m pip install -r requirements.txt
```

*(Note: `model.py` and `train_model.py` additionally import `imbalanced-learn`, which is not included in the minimal runtime `requirements.txt`.)*

### 4. Run the Application

```powershell
python app.py
```

Open `http://127.0.0.1:5000`.

The application has no required environment variables. `app.py` runs Flask in debug mode on port `5000`.

### 5. Train the Final Model

To retrain and overwrite the serialized final model artifacts:

```powershell
python model.py
```

This writes:

- `models/autism_model.joblib`
- `models/encoders.joblib`
- `models/feature_names.joblib`

To run the comparison models without saving them:

```powershell
python train_model.py
```

## Project Structure

```text
autism_prediction_ml/
├── .gitignore
├── .python-version
├── Autism_Screening_Data_Combined.csv
├── Procfile
├── README.md
├── app.py
├── index.html
├── model.py
├── requirements.txt
├── script.js
├── style.css
├── train_model.py
├── vercel.json
└── models/
    ├── autism_model.joblib
    ├── encoders.joblib
    └── feature_names.joblib
```

### Important Files

- `app.py`: Flask server, `/predict` with strict input validation and generic HTTP `500` error handling, `/health`, explicit static routes (`/`, `/style.css`, `/script.js`), model loading, and signed SHAP explanations.
- `model.py`: Final Gradient Boosting training script and artifact writer.
- `train_model.py`: Comparison script for Logistic Regression, Random Forest, and KNN.
- `index.html`: Screening form with required unanswered placeholders, result panel, SHAP direction legend, report template, and CDN script references.
- `script.js`: Form validity check, separated API error handling, result rendering, signed diverging Chart.js chart, predicted-class PDF confidence, and safe DOM PDF factor rendering.
- `style.css`: Responsive glass-card interface and result styling.
- `Autism_Screening_Data_Combined.csv`: Training and evaluation dataset.
- `models/autism_model.joblib`: Serialized final Gradient Boosting model.
- `models/encoders.joblib`: Saved categorical and target encoders.
- `models/feature_names.joblib`: Exact model input column order.
- `requirements.txt`: Minimal UTF-8 pinned runtime Python dependencies (9 packages).
- `.python-version`: Python version specification (`3.13.7`).
- `.gitignore`: Excludes Python bytecode caches, virtual environments, secret env files, and IDE/OS files.
- `Procfile`: Gunicorn production start command for single-service Render deployment.
- `vercel.json`: Unused legacy Vercel configuration (ignored by Render).

## Deployment

### Render (Single-Service Web Service)

This repository is configured for single-service Render deployment serving both the Flask API and static frontend from one Gunicorn process.

| Setting | Value |
|---|---|
| **Environment** | Python `3.13.7` (read from `.python-version`) |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120` |
| **Health Check Path** | `/health` |

`Procfile` matches the Render Start Command:

```text
web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120
```

- `--workers 1` avoids duplicating the ML/SHAP memory footprint across workers on memory-constrained plans.
- `--timeout 120` accommodates cold startup / first-request `shap` and `numba` initialization.
- No custom environment variables are required beyond Render's injected `$PORT`.

**Deployment status:** Local verification only (including clean Python `3.13.7` virtual environment installation, dependency import checks, model loading, and Flask `test_client()` checks). **The application has not yet been deployed to Render**, and no live URL is available yet.

### Legacy Vercel Configuration

`vercel.json` remains in the repository as an unused legacy configuration declaring `@vercel/python` for `app.py`. Render ignores it.

### Local Execution

Local execution is separate from production deployment:

```powershell
python app.py
```

The application listens on port `5000` in local Flask development mode (`debug=True`).

## Screenshots

No screenshots or application images are currently stored in the repository. The README therefore does not include placeholder or broken image links.

To document the UI in a future update, add runtime screenshots for:

- The main screening form.
- A positive prediction result.
- A negative prediction result.
- The SHAP-factor chart.
- The generated PDF report.

## Limitations and Future Improvements

### Existing Limitations

- Dataset source and provenance are not documented.
- No external validation or clinical validation is present.
- Evaluation uses one fixed train/test split.
- The dataset is imbalanced and no cross-validation is shown.
- The deployed model uses only 12 features; age and sex are excluded.
- The application has no database, authentication, or persistent result history.
- The UI depends on external CDN resources for fonts, Chart.js, and html2pdf.js.
- No automated tests or CI configuration are present.
- The repository has no static SHAP visualization or saved explanation artifact.

### Proposed Future Improvements

- Document and cite the original dataset source.
- Evaluate on larger, geographically diverse, and externally collected datasets.
- Add cross-validation and external validation.
- Assess clinical usefulness with qualified professionals.
- Compare additional models using one reproducible model-selection pipeline.
- Add a saved scaler if scaled models are added to the application.
- Evaluate whether age and sex should be included after fairness and performance review.
- Add summary-level/global SHAP visualizations.
- Add automated tests for preprocessing, API behavior, and model loading.
- Add accessibility, responsive UX, and better input guidance.
- Add optional authenticated storage only if privacy and consent requirements are addressed.

These improvements are proposed enhancements, not implemented features.

## Disclaimer

This project is intended for educational and research purposes only. It is a screening-support model and is not a substitute for professional medical diagnosis, clinical assessment, or advice from a qualified healthcare professional.

## Author

**Durga31-hub**

- GitHub: [https://github.com/Durga31-hub](https://github.com/Durga31-hub)
