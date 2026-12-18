# Airline Passenger Satisfaction — End-to-End ML & React App

## Project Overview
This project builds and deploys an end-to-end machine learning pipeline on the Kaggle **Airline Passenger Satisfaction** dataset (`129,880` rows, `24` columns) to predict whether a passenger is **Satisfied** or **Neutral or Dissatisfied**. It trains and compares four classifiers (`Logistic Regression`, `Decision Tree`, `Random Forest`, and `XGBoost`), persists the winning model and preprocessing pipeline with `joblib`, serves predictions through a local **FastAPI** backend, and provides an interactive **React (Vite)** web application.

---

## Project Structure
```text
airline-satisfaction-project/
├── data/
│   └── airline_passenger_satisfaction.csv
├── notebooks/
│   └── ml_pipeline.py             # Steps 1–11 in Jupyter-style (# %%) sections
├── eda_charts/
│   ├── 01_target_distribution.png
│   ├── 02_satisfaction_by_categoricals.png
│   ├── 03_age_and_distance_distributions.png
│   ├── 04_numeric_correlation_heatmap.png
│   ├── 05_service_ratings_vs_satisfaction.png
│   ├── 06_model_comparison.png
│   ├── 07_roc_curves.png
│   └── 08_feature_importance.png
├── models/
│   ├── best_model.joblib
│   ├── scaler.joblib
│   ├── categorical_encoder.joblib
│   ├── target_mapping.joblib
│   ├── feature_columns.joblib
│   └── metadata.json
├── backend/
│   ├── main.py                    # FastAPI app (/health, /predict)
│   └── requirements.txt
├── frontend/                      # Vite + ReactJS interactive app
│   ├── src/
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── requirements.txt               # Full Python dependencies with versions
└── README.md
```

---

## Installation

### 1. Python Environment (ML Pipeline & Backend)
Use Python 3.13 (or 3.10+) and install the dependencies:
```powershell
cd airline-satisfaction-project
pip install -r requirements.txt
```

### 2. Frontend Dependencies (Node.js & npm)
```powershell
cd airline-satisfaction-project\frontend
npm install
```
*(If PowerShell blocks `npm.ps1` due to execution policy on Windows, use `npm.cmd install`.)*

---

## How to Run

### 1. Re-run the ML Pipeline (Optional — artifacts are already generated)
```powershell
python airline-satisfaction-project\notebooks\ml_pipeline.py
```

### 2. Start the FastAPI Backend (Port 8000)
```powershell
cd airline-satisfaction-project\backend
uvicorn main:app --reload --port 8000
```
*(Or `python -m uvicorn main:app --reload --port 8000` if `uvicorn` is not on `PATH`.)*

Verify health check:
- `GET http://localhost:8000/health` → `{"status": "ok", "model": "XGBoost"}`
- Interactive API docs: `http://localhost:8000/docs`

### 3. Start the React Frontend (Port 5173)
In a second terminal:
```powershell
cd airline-satisfaction-project\frontend
npm install && npm run dev
```
*(Or `npm.cmd install && npm.cmd run dev` on Windows PowerShell.)*

Open `http://localhost:5173` in your browser, adjust the sliders and dropdowns, and click **Predict**.

---

## Model Comparison Results (80/20 Stratified Split, 25,976 Test Rows)

| Model | Train Accuracy | Test Accuracy | Overfit Gap | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | **0.9695** | **0.9649** | **+0.0045** | **0.9740** | **0.9445** | **0.9590** | **0.9953** |
| Random Forest | 0.9671 | 0.9576 | +0.0095 | 0.9620 | 0.9396 | 0.9506 | 0.9929 |
| Decision Tree | 0.9608 | 0.9546 | +0.0062 | 0.9655 | 0.9288 | 0.9468 | 0.9884 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 |

- **Winner:** **XGBoost** achieved the highest Test Accuracy (**96.49%**), F1-Score (**0.9590**), and ROC-AUC (**0.9953**).
- **Overfitting/Underfitting Check:** Constraining tree depth (`DecisionTree` via `GridSearchCV` `max_depth=14, min_samples_leaf=15`; `RandomForest` `max_depth=16, min_samples_leaf=5`; `XGBoost` `max_depth=6, subsample=0.85, reg_lambda=2.0`) kept the train-vs-test accuracy gap under `1%` across all models. Logistic Regression serves as a linear baseline and underfits slightly compared to tree ensembles because service ratings like `In-flight Wifi Service == 0` (Not Applicable, `99.7%` satisfied) exhibit strong non-linear threshold effects.

---

## Top Satisfaction Drivers (Step 11)

Both the winning **XGBoost** model and **Random Forest** highlight a consistent set of top drivers:

1. **Online Boarding** (`0.3035` in XGBoost, `0.1832` in Random Forest) is by far the single strongest predictor of passenger satisfaction, showing that a smooth digital check-in and boarding pass experience sets the tone for the entire trip.
2. **Travel Context & Cabin Class** (`Class_Business` = `0.1283`, `Type of Travel_Personal` = `0.1125`, `Customer Type_Returning` = `0.0545`) heavily separate passenger expectations: Business-class travelers (`69.4%` satisfied), Business-purpose travelers (`58.4%` satisfied), and Returning flyers (`47.8%` satisfied) report substantially higher satisfaction than Economy (`18.8%`) or Personal (`10.1%`) travelers.
3. **In-flight Wifi Service** (`0.1019` in XGBoost, `0.1530` in Random Forest) is the second most influential service rating, reflecting both strong dissatisfaction when paid/expected Wi-Fi performs poorly and high satisfaction (`99.7%`) when passengers rate it `5` or mark `0` (not needed/used).
4. **In-flight Entertainment** (`0.0417`), **Check-in Service** (`0.0339`), **Seat Comfort** (`0.0276`), **Ease of Online Booking** (`0.0274`), and **Leg Room Service** (`0.0264`) round out the physical comfort and end-to-end journey factors.
5. By contrast, demographic factors such as **Gender** (`42.9%` Female vs `44.0%` Male satisfied) and small flight delays have comparatively minor standalone impact relative to digital touchpoints and cabin/travel segment.
