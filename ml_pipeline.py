# %% [markdown]
# # Airline Passenger Satisfaction — End-to-End Machine Learning Pipeline
#
# Structured as numbered notebook-style sections (`# %%`) covering Steps 1–11.

# %%
# ==============================================================================
# STEP 1: Import Libraries & Set Reproducibility Seed
# ==============================================================================
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save cleanly on Windows
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
import sklearn
import xgboost

# Fix random seed everywhere so splits and models are reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Resolve project directories relative to this file
PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
EDA_DIR = PROJECT_DIR / "eda_charts"
MODELS_DIR = PROJECT_DIR / "models"

for directory in (DATA_DIR, EDA_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

print("=== Step 1: Libraries Imported Successfully ===")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(f"pandas       = {pd.__version__}")
print(f"numpy        = {np.__version__}")
print(f"matplotlib   = {matplotlib.__version__}")
print(f"seaborn      = {sns.__version__}")
print(f"scikit-learn = {sklearn.__version__}")
print(f"xgboost      = {xgboost.__version__}")
print(f"joblib       = {joblib.__version__}")

# Detect CSV file automatically before loading
expected_csv = DATA_DIR / "airline_passenger_satisfaction.csv"
detected_csvs = sorted(
    list(DATA_DIR.glob("*.csv")) + list(WORKSPACE_DIR.glob("*.csv"))
)

print("\n=== Dataset Detection ===")
print(f"Expected path: {expected_csv}")
if detected_csvs:
    for csv_path in detected_csvs:
        size_mb = csv_path.stat().st_size / (1024 * 1024)
        print(f"Detected CSV : {csv_path} ({size_mb:.2f} MB)")
else:
    print("No CSV files detected in data/ or workspace root.")

# %%
# ==============================================================================
# STEP 2: Load Dataset
# ==============================================================================
DATA_PATH = DATA_DIR / "airline_passenger_satisfaction.csv"
df = pd.read_csv(DATA_PATH)

print("\n=== Step 2: Load Dataset ===")
print(f"Dataset path : {DATA_PATH}")
print(f"Shape        : {df.shape[0]:,} rows x {df.shape[1]} columns")
print("\nColumn dtypes:")
print(df.dtypes)
print("\nFirst 5 rows (head):")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
print(df.head())

# %%
# ==============================================================================
# STEP 3: Initial Data Exploration
# ==============================================================================
print("\n=== Step 3: Initial Data Exploration ===")
print("\n--- df.info() ---")
df.info()

print("\n--- df.describe() (numeric columns) ---")
print(df.describe().T.round(2))

TARGET_COL = "Satisfaction"
print(f"\n--- Target Value Counts ({TARGET_COL}) ---")
target_counts = df[TARGET_COL].value_counts(dropna=False)
target_pct = df[TARGET_COL].value_counts(normalize=True, dropna=False) * 100
for label in target_counts.index:
    print(f"  {label:<26}: {target_counts[label]:>7,} ({target_pct[label]:.2f}%)")

categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
print("\n--- Unique Values in Every Categorical Column ---")
for col in categorical_cols:
    uniques = df[col].dropna().unique().tolist()
    print(f"  {col} ({len(uniques)} unique): {uniques}")

print("\n--- Missing Values per Column ---")
missing = df.isna().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values.")

# %%
# ==============================================================================
# STEP 4: Data Cleaning
# ==============================================================================
print("\n=== Step 4: Data Cleaning ===")

# 4a. Drop pure identifier column ('ID') because row IDs carry no predictive signal
#     and would cause data leakage / memorization if left in features.
id_cols = [c for c in df.columns if c.lower() == "id"]
if id_cols:
    df = df.drop(columns=id_cols)
    print(f"Dropped identifier column(s): {id_cols}")

# 4b. Check and remove exact duplicate rows
dup_count = int(df.duplicated().sum())
if dup_count > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {dup_count} exact duplicate row(s).")
else:
    print("Duplicate rows found (after dropping ID): 0")

# 4c. Handle missing values in 'Arrival Delay' (and any other numeric column)
#     Why median? Flight delay distributions are heavily right-skewed with large
#     outliers (e.g., multi-hour delays). The median represents a typical flight
#     without being pulled upward by extreme delays.
for col in df.columns:
    na_count = int(df[col].isna().sum())
    if na_count > 0:
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = float(df[col].median())
            mean_val = float(df[col].mean())
            df[col] = df[col].fillna(median_val)
            print(
                f"Imputed {na_count} missing values in '{col}' with median={median_val:.2f} "
                f"(mean was {mean_val:.2f}, skewed distribution)."
            )
        else:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"Imputed {na_count} missing values in '{col}' with mode='{mode_val}'.")

# 4d. Inspect zeros in the 14 service-rating columns (0 = 'Not Applicable / Not Rated')
#     Decision: Keep 0s as-is on the 0-5 scale rather than dropping rows or replacing
#     them with a rating median. Replacing 0 with 3 would fabricate a rating where a
#     passenger did not use a service (e.g., no Wi-Fi purchased or no online booking),
#     whereas keeping 0 preserves that signal for tree models and matches the 0-5 UI sliders.
RATING_COLS = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]

print("\nZero-value audit across 14 service-rating columns (0 = Not Applicable):")
for col in RATING_COLS:
    zero_mask = df[col] == 0
    zero_cnt = int(zero_mask.sum())
    if zero_cnt > 0:
        sat_rate = (df.loc[zero_mask, TARGET_COL] == "Satisfied").mean() * 100
        print(f"  {col:<40}: {zero_cnt:>5,} zeros ({sat_rate:.1f}% Satisfied)")
    else:
        print(f"  {col:<40}:     0 zeros")

print(f"\nCleaned dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Remaining NaNs total : {int(df.isna().sum().sum())}")

# %%
# ==============================================================================
# STEP 5: Exploratory Data Analysis (EDA)
# ==============================================================================
print("\n=== Step 5: Exploratory Data Analysis ===")
sns.set_theme(style="whitegrid", palette="muted")

# Helper binary column solely for computing correlation & satisfaction rates in EDA
df["_satisfied_flag"] = (df[TARGET_COL] == "Satisfied").astype(int)

# 5.1 Count plot of target variable
fig, ax = plt.subplots(figsize=(7, 5))
order = ["Neutral or Dissatisfied", "Satisfied"]
palette = {"Neutral or Dissatisfied": "#e07a5f", "Satisfied": "#2a9d8f"}
sns.countplot(data=df, x=TARGET_COL, order=order, hue=TARGET_COL, palette=palette, legend=False, ax=ax)
total_rows = len(df)
for p in ax.patches:
    count = int(p.get_height())
    pct = 100 * count / total_rows
    ax.annotate(
        f"{count:,}\n({pct:.1f}%)",
        (p.get_x() + p.get_width() / 2.0, count),
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
ax.set_title("Passenger Satisfaction Distribution", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Satisfaction", fontsize=11)
ax.set_ylabel("Passenger Count", fontsize=11)
ax.set_ylim(0, total_rows * 0.68)
fig.tight_layout()
chart_1 = EDA_DIR / "01_target_distribution.png"
fig.savefig(chart_1, dpi=150)
plt.close(fig)

# 5.2 Satisfaction rate broken down by Class, Type of Travel, Customer Type, Gender
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, col in zip(axes.flat, cat_features):
    rates = (
        df.groupby(col)["_satisfied_flag"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    rates["pct"] = rates["mean"] * 100
    bars = ax.bar(rates.index, rates["pct"], color="#3b82f6", edgecolor="#1e40af", alpha=0.88)
    for bar, (_, row) in zip(bars, rates.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{row['pct']:.1f}%\n(n={int(row['count']):,})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 100)
fig.suptitle("Passenger Satisfaction Rate Across Categorical Segments", fontsize=15, fontweight="bold", y=0.98)
fig.tight_layout()
chart_2 = EDA_DIR / "02_satisfaction_by_categoricals.png"
fig.savefig(chart_2, dpi=150)
plt.close(fig)

# 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df,
    x="Age",
    hue=TARGET_COL,
    hue_order=order,
    palette=palette,
    kde=True,
    bins=30,
    stat="density",
    common_norm=False,
    alpha=0.45,
    ax=axes[0],
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Age (years)")

sns.histplot(
    data=df,
    x="Flight Distance",
    hue=TARGET_COL,
    hue_order=order,
    palette=palette,
    kde=True,
    bins=35,
    stat="density",
    common_norm=False,
    alpha=0.45,
    ax=axes[1],
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Flight Distance (miles)")
fig.tight_layout()
chart_3 = EDA_DIR / "03_age_and_distance_distributions.png"
fig.savefig(chart_3, dpi=150)
plt.close(fig)

# 5.4 Correlation heatmap of all numeric features (plus binary target flag)
numeric_df = df.select_dtypes(include=[np.number]).rename(
    columns={"_satisfied_flag": "Satisfied (Target)"}
)
corr = numeric_df.corr()
fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    square=True,
    linewidths=0.4,
    annot_kws={"size": 7.5},
    ax=ax,
)
ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold", pad=12)
fig.tight_layout()
chart_4 = EDA_DIR / "04_numeric_correlation_heatmap.png"
fig.savefig(chart_4, dpi=150)
plt.close(fig)

# 5.5 Bar plots showing average satisfaction rate vs each of the 0-5 service ratings
fig, axes = plt.subplots(4, 4, figsize=(18, 15))
for idx, col in enumerate(RATING_COLS):
    ax = axes.flat[idx]
    rating_stats = df.groupby(col)["_satisfied_flag"].mean() * 100
    ax.bar(rating_stats.index.astype(str), rating_stats.values, color="#0ea5e9", edgecolor="#0369a1")
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1-5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 108)
    for x_i, val in enumerate(rating_stats.values):
        ax.text(x_i, val + 2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5)

# Hide unused subplot slots (16 slots for 14 rating columns)
for empty_ax in axes.flat[len(RATING_COLS):]:
    empty_ax.axis("off")

fig.suptitle("Satisfaction Rate (%) by 0-5 Service Rating", fontsize=16, fontweight="bold", y=0.995)
fig.tight_layout()
chart_5 = EDA_DIR / "05_service_ratings_vs_satisfaction.png"
fig.savefig(chart_5, dpi=150)
plt.close(fig)

# Drop temporary EDA flag before modeling
df = df.drop(columns=["_satisfied_flag"])

print("Saved EDA charts:")
for p in sorted(EDA_DIR.glob("*.png")):
    print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")

print("\nKey EDA Summary:")
for col in cat_features:
    grp = df.assign(sat=(df[TARGET_COL] == "Satisfied").astype(int)).groupby(col)["sat"].mean() * 100
    summary = ", ".join(f"{k}: {v:.1f}%" for k, v in grp.items())
    print(f"  {col:<15}: {summary}")

# %%
# ==============================================================================
# STEP 6: Feature Engineering & Encoding
# ==============================================================================
print("\n=== Step 6: Feature Engineering & Encoding ===")

# Separate features (22 raw input columns) and target ('Satisfaction')
RAW_INPUT_COLS = [c for c in df.columns if c != TARGET_COL]
CATEGORICAL_INPUT_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMERIC_INPUT_COLS = [c for c in RAW_INPUT_COLS if c not in CATEGORICAL_INPUT_COLS]

# Encode target explicitly: "Satisfied" -> 1, "Neutral or Dissatisfied" -> 0
TARGET_MAPPING = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
y = df[TARGET_COL].map(TARGET_MAPPING).astype(int)

# Why OneHotEncoder instead of LabelEncoder for categorical inputs?
# - 'Class' has 3 tiers ('Business', 'Economy', 'Economy Plus') whose alphabetical
#   order does not match cabin hierarchy. LabelEncoder would assign arbitrary integers
#   that mislead linear models (Logistic Regression) into assuming linear spacing.
# - Using OneHotEncoder(drop='if_binary') maps each 2-class column to a single 0/1
#   column and expands 'Class' into 3 clean binary columns without false ordering.
ohe = OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore")
encoded_cat_array = ohe.fit_transform(df[CATEGORICAL_INPUT_COLS])
encoded_cat_cols = ohe.get_feature_names_out(CATEGORICAL_INPUT_COLS).tolist()

X_numeric = df[NUMERIC_INPUT_COLS].reset_index(drop=True)
X_encoded_cat = pd.DataFrame(encoded_cat_array, columns=encoded_cat_cols)
X = pd.concat([X_numeric, X_encoded_cat], axis=1)

FEATURE_COLUMNS = X.columns.tolist()

# Persist encoders & target mapping for identical reuse at API inference time
joblib.dump(ohe, MODELS_DIR / "categorical_encoder.joblib")
joblib.dump(TARGET_MAPPING, MODELS_DIR / "target_mapping.joblib")
joblib.dump(FEATURE_COLUMNS, MODELS_DIR / "feature_columns.joblib")

print("Target mapping:", TARGET_MAPPING)
print("Categorical encoder saved -> models/categorical_encoder.joblib")
print(f"Encoded categorical columns ({len(encoded_cat_cols)}): {encoded_cat_cols}")
print(f"Total model feature columns: {len(FEATURE_COLUMNS)}")

# %%
# ==============================================================================
# STEP 7: Train-Test Split (80/20 Stratified)
# ==============================================================================
print("\n=== Step 7: Train-Test Split ===")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)
print(f"X_train shape: {X_train.shape} | Positive rate: {y_train.mean()*100:.2f}%")
print(f"X_test  shape: {X_test.shape}  | Positive rate: {y_test.mean()*100:.2f}%")

# %%
# ==============================================================================
# STEP 8: Feature Scaling (Fit ONLY on Training Set)
# ==============================================================================
print("\n=== Step 8: Feature Scaling ===")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print("StandardScaler fitted on X_train only and saved -> models/scaler.joblib")
print(f"Scaled train mean (first 3 features): {np.round(X_train_scaled[:, :3].mean(axis=0), 4)}")
print(f"Scaled train std  (first 3 features): {np.round(X_train_scaled[:, :3].std(axis=0), 4)}")

# %%
# ==============================================================================
# STEP 9: Model Building (4 Classifiers on Scaled Training Data)
# ==============================================================================
print("\n=== Step 9: Model Building ===")

# 9.1 Logistic Regression (linear baseline with L2 regularization)
log_reg = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
log_reg.fit(X_train_scaled, y_train)
print("Trained: Logistic Regression")

# 9.2 Decision Tree Classifier (tuned with GridSearchCV to prevent overfitting)
#     An unconstrained DecisionTree memorizes training noise (~100% train vs ~94.5% test).
#     Constraining max_depth and min_samples_leaf keeps train/test performance closely aligned.
dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=RANDOM_STATE),
    param_grid={"max_depth": [10, 12, 14], "min_samples_leaf": [15, 30, 50]},
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
)
dt_grid.fit(X_train_scaled, y_train)
dt_clf = dt_grid.best_estimator_
print(f"Trained: Decision Tree (best params: {dt_grid.best_params_})")

# 9.3 Random Forest Classifier (regularized ensemble to minimize train-test gap)
rf_clf = RandomForestClassifier(
    n_estimators=250,
    max_depth=16,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
rf_clf.fit(X_train_scaled, y_train)
print("Trained: Random Forest (n_estimators=250, max_depth=16, min_samples_leaf=5)")

# 9.4 XGBoost Classifier (small grid search with L2 regularization & subsampling)
xgb_grid = GridSearchCV(
    XGBClassifier(
        eval_metric="logloss",
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        min_child_weight=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    param_grid={
        "n_estimators": [250, 350],
        "max_depth": [5, 6],
        "learning_rate": [0.08, 0.12],
    },
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
)
xgb_grid.fit(X_train_scaled, y_train)
xgb_clf = xgb_grid.best_estimator_
print(f"Trained: XGBoost (best params: {xgb_grid.best_params_})")

models = {
    "Logistic Regression": log_reg,
    "Decision Tree": dt_clf,
    "Random Forest": rf_clf,
    "XGBoost": xgb_clf,
}

# %%
# ==============================================================================
# STEP 10: Model Evaluation, Comparison & Overfitting/Underfitting Check
# ==============================================================================
print("\n=== Step 10: Model Evaluation & Comparison ===")

results = []
roc_data = {}

for name, model in models.items():
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    y_test_proba = model.predict_proba(X_test_scaled)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_proba)
    gap = train_acc - test_acc

    results.append(
        {
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Overfit Gap": round(gap, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
        }
    )

    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    roc_data[name] = (fpr, tpr, roc_auc)

    print(f"\n--- {name} ---")
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {gap:+.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_test_pred,
            target_names=["Neutral or Dissatisfied", "Satisfied"],
            digits=4,
        )
    )

comparison_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print("\n=== Model Comparison Table ===")
print(comparison_df.to_string(index=False))

best_row = comparison_df.iloc[0]
best_model_name = best_row["Model"]
best_model = models[best_model_name]
print(
    f"\nWINNER: {best_model_name} with highest Test Accuracy = {best_row['Test Accuracy']:.4f} "
    f"(F1 = {best_row['F1-Score']:.4f}, ROC-AUC = {best_row['ROC-AUC']:.4f}, "
    f"Train-Test Gap = {best_row['Overfit Gap']:+.4f})."
)

# 10a. Grouped bar chart of Accuracy, F1-Score, ROC-AUC
fig, ax = plt.subplots(figsize=(10, 6))
plot_df = comparison_df.set_index("Model")[["Test Accuracy", "F1-Score", "ROC-AUC"]]
plot_df.plot(kind="bar", ax=ax, width=0.72, color=["#2563eb", "#10b981", "#f59e0b"], edgecolor="#1f2937")
ax.set_title("Model Comparison: Accuracy, F1-Score & ROC-AUC (Test Set)", fontsize=14, fontweight="bold", pad=12)
ax.set_ylabel("Score", fontsize=11)
ax.set_xlabel("")
ax.set_ylim(0.80, 1.02)
ax.tick_params(axis="x", rotation=15)
ax.legend(loc="lower right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
fig.tight_layout()
fig.savefig(EDA_DIR / "06_model_comparison.png", dpi=150)
plt.close(fig)

# 10b. ROC Curves
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance")
ax.set_title("ROC Curves Across All Four Classifiers", fontsize=14, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(EDA_DIR / "07_roc_curves.png", dpi=150)
plt.close(fig)

# %%
# ==============================================================================
# STEP 11: Feature Importance & Artifact Persistence
# ==============================================================================
print("\n=== Step 11: Feature Importance & Saving Artifacts ===")

def get_importances(estimator, feature_names):
    if hasattr(estimator, "feature_importances_"):
        vals = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        vals = np.abs(estimator.coef_[0])
    else:
        raise ValueError("Estimator has neither feature_importances_ nor coef_.")
    return pd.Series(vals, index=feature_names).sort_values(ascending=False)

best_imp = get_importances(best_model, FEATURE_COLUMNS)
rf_imp = get_importances(rf_clf, FEATURE_COLUMNS)

print(f"\nTop 10 Features — Winning Model ({best_model_name}):")
print(best_imp.head(10).round(4))

print("\nTop 10 Features — Random Forest (for comparison):")
print(rf_imp.head(10).round(4))

# Side-by-side Feature Importance chart (Winning Model vs Random Forest)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
top_n = 12
best_top = best_imp.head(top_n).sort_values(ascending=True)
rf_top = rf_imp.head(top_n).sort_values(ascending=True)

axes[0].barh(best_top.index, best_top.values, color="#2563eb", edgecolor="#1e3a8a")
axes[0].set_title(f"Top {top_n} Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Importance Score")

axes[1].barh(rf_top.index, rf_top.values, color="#0d9488", edgecolor="#134e4a")
axes[1].set_title(f"Top {top_n} Features — Random Forest", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Importance Score")

fig.tight_layout()
fig.savefig(EDA_DIR / "08_feature_importance.png", dpi=150)
plt.close(fig)

# Persist best model and metadata for FastAPI inference
joblib.dump(best_model, MODELS_DIR / "best_model.joblib")

# Save dataset metadata (input columns, categories, numeric ranges, metrics)
metadata = {
    "best_model_name": best_model_name,
    "random_state": RANDOM_STATE,
    "raw_input_columns": RAW_INPUT_COLS,
    "categorical_columns": CATEGORICAL_INPUT_COLS,
    "numeric_columns": NUMERIC_INPUT_COLS,
    "rating_columns": RATING_COLS,
    "feature_columns": FEATURE_COLUMNS,
    "target_mapping": TARGET_MAPPING,
    "categorical_options": {
        col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_INPUT_COLS
    },
    "numeric_bounds": {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }
        for col in NUMERIC_INPUT_COLS
    },
    "model_comparison": results,
    "top_features_winner": best_imp.head(10).round(4).to_dict(),
    "top_features_rf": rf_imp.head(10).round(4).to_dict(),
}
with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\nPersisted artifacts in models/:")
for artifact in sorted(MODELS_DIR.iterdir()):
    print(f"  - {artifact.name} ({artifact.stat().st_size / 1024:.1f} KB)")



