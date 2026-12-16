from pathlib import Path
import calendar
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "hotel_bookings.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError("Put hotel_bookings.csv inside the data/ folder.")

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} booking records.")

# ---------------- Cancellation classification ----------------
target = "is_canceled"
excluded = {
    target, "reservation_status", "reservation_status_date",
    "arrival_date_month", "arrival_date_year", "arrival_date_day_of_month"
}
# Convert month text into a useful numeric feature.
month_map = {name: i + 1 for i, name in enumerate(calendar.month_name) if name}
if "arrival_date_month" in df.columns:
    df["arrival_month_num"] = df["arrival_date_month"].map(month_map)
    excluded.discard("arrival_date_month")

candidate_features = [c for c in df.columns if c not in excluded]
# Exclude columns that are entirely empty.
feature_cols = [c for c in candidate_features if not df[c].isna().all()]
X = df[feature_cols].copy()
y = df[target].astype(int)

numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
categorical_features = [c for c in X.columns if c not in numeric_features]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features)
])

classifier = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=250, random_state=42, class_weight="balanced",
        min_samples_leaf=2, n_jobs=-1
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
classifier.fit(X_train, y_train)
pred = classifier.predict(X_test)
prob = classifier.predict_proba(X_test)[:, 1]

print("\nCANCELLATION MODEL RESULTS")
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, prob), 4))
print(classification_report(y_test, pred))

joblib.dump(classifier, MODEL_DIR / "cancellation_model.joblib")
joblib.dump(feature_cols, MODEL_DIR / "cancellation_features.joblib")

# ---------------- Monthly demand forecasting ----------------
required = {"arrival_date_year", "arrival_date_month"}
if not required.issubset(df.columns):
    raise ValueError("Dataset is missing arrival_date_year or arrival_date_month.")

month_nums = df["arrival_date_month"].map(month_map)
dates = pd.to_datetime(
    dict(year=df["arrival_date_year"], month=month_nums, day=1),
    errors="coerce"
)
monthly = dates.dropna().value_counts().sort_index().rename("bookings").reset_index()
monthly.columns = ["period", "bookings"]
monthly = monthly.sort_values("period").reset_index(drop=True)
monthly["time_index"] = np.arange(len(monthly))
monthly["month"] = monthly["period"].dt.month
monthly["month_sin"] = np.sin(2 * np.pi * monthly["month"] / 12)
monthly["month_cos"] = np.cos(2 * np.pi * monthly["month"] / 12)

if len(monthly) < 12:
    raise ValueError("Not enough monthly history to train a meaningful baseline forecast.")

# Hold out the final 20% of months for a simple chronological evaluation.
split_at = max(1, int(len(monthly) * 0.8))
train = monthly.iloc[:split_at]
test = monthly.iloc[split_at:]
forecast_model = LinearRegression()
forecast_features = ["time_index", "month_sin", "month_cos"]
forecast_model.fit(train[forecast_features], train["bookings"])

if len(test):
    test_pred = forecast_model.predict(test[forecast_features]).clip(0)
    mae = float(np.mean(np.abs(test["bookings"].to_numpy() - test_pred)))
    print("\nDEMAND FORECAST BASELINE")
    print("Holdout MAE (average absolute monthly booking error):", round(mae, 2))

# Refit on all available months for future predictions.
forecast_model.fit(monthly[forecast_features], monthly["bookings"])
joblib.dump(forecast_model, MODEL_DIR / "demand_forecast.joblib")
joblib.dump({
    "last_period": monthly["period"].iloc[-1].strftime("%Y-%m-%d"),
    "last_index": int(monthly["time_index"].iloc[-1])
}, MODEL_DIR / "forecast_info.joblib")

print("\nSaved trained models in the models/ folder.")
