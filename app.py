from pathlib import Path
import pandas as pd
import streamlit as st
import joblib
import plotly.express as px

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "hotel_bookings.csv"
CANCELLATION_MODEL = ROOT / "models" / "cancellation_model.joblib"
FORECAST_MODEL = ROOT / "models" / "demand_forecast.joblib"
FORECAST_INFO = ROOT / "models" / "forecast_info.joblib"

st.set_page_config(page_title="Hotel Booking Intelligence", page_icon="🏨", layout="wide")
st.title("🏨 Hotel Booking Intelligence")
st.caption("A mini-project for analysing hotel booking patterns and predicting cancellations and demand.")

if not DATA_PATH.exists():
    st.warning("Dataset not found. Download hotel_bookings.csv and place it inside the data/ folder.")
    st.markdown("Dataset: [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)")
    st.code("data/hotel_bookings.csv")
    st.stop()

df = pd.read_csv(DATA_PATH)

required_date_cols = {"arrival_date_year", "arrival_date_month"}
if not required_date_cols.issubset(df.columns):
    st.error("The CSV does not look like the Hotel Booking Demand dataset. Check the column names.")
    st.stop()

month_order = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]
month_map = {name: i + 1 for i, name in enumerate(month_order)}
df["arrival_month_num"] = df["arrival_date_month"].map(month_map)
df["arrival_period"] = pd.to_datetime(
    dict(year=df["arrival_date_year"], month=df["arrival_month_num"], day=1),
    errors="coerce"
)
df = df.dropna(subset=["arrival_period"])

tab1, tab2, tab3 = st.tabs(["📊 Booking Overview", "🔮 Cancellation Prediction", "📈 Demand Forecast"])

with tab1:
    st.subheader("Booking overview")
    total = len(df)
    cancelled = int(df["is_canceled"].sum()) if "is_canceled" in df else 0
    cancellation_rate = cancelled / total * 100 if total else 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Total bookings", f"{total:,}")
    c2.metric("Cancelled bookings", f"{cancelled:,}")
    c3.metric("Cancellation rate", f"{cancellation_rate:.1f}%")

    monthly = df.groupby("arrival_period").size().reset_index(name="bookings")
    fig = px.line(monthly, x="arrival_period", y="bookings", markers=True,
                  title="Bookings by arrival month")
    st.plotly_chart(fig, use_container_width=True)

    if "hotel" in df.columns:
        hotel_counts = df["hotel"].value_counts().rename_axis("Hotel type").reset_index(name="Bookings")
        fig2 = px.bar(hotel_counts, x="Hotel type", y="Bookings", color="Hotel type",
                      title="Bookings by hotel type")
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("Predict whether a booking may be cancelled")
    if not CANCELLATION_MODEL.exists():
        st.info("Train the models first by running: python train_models.py")
    else:
        model = joblib.load(CANCELLATION_MODEL)
        feature_cols = joblib.load(ROOT / "models" / "cancellation_features.joblib")
        sample = df.iloc[0]
        inputs = {}
        left, right = st.columns(2)
        numeric_cols = [c for c in feature_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        categorical_cols = [c for c in feature_cols if c in df.columns and c not in numeric_cols]
        with left:
            for col in numeric_cols[:8]:
                val = sample[col]
                if pd.isna(val):
                    val = 0
                inputs[col] = st.number_input(col.replace("_", " ").title(),
                                              value=float(val), key=f"num_{col}")
        with right:
            for col in categorical_cols[:8]:
                options = sorted(df[col].dropna().astype(str).unique().tolist())
                if not options:
                    continue
                default = str(sample[col]) if pd.notna(sample[col]) else options[0]
                index = options.index(default) if default in options else 0
                inputs[col] = st.selectbox(col.replace("_", " ").title(), options,
                                           index=index, key=f"cat_{col}")
        if st.button("Predict cancellation", type="primary"):
            row = pd.DataFrame([{col: inputs.get(col, sample[col]) for col in feature_cols}])
            probability = float(model.predict_proba(row)[0][1])
            st.metric("Estimated cancellation probability", f"{probability * 100:.1f}%")
            st.write("Prediction:", "**Likely to cancel**" if probability >= 0.5 else "**Likely to complete booking**")
            st.caption("This is a model estimate based on historical patterns, not a guarantee.")

with tab3:
    st.subheader("Forecast monthly booking demand")
    if not FORECAST_MODEL.exists():
        st.info("Train the models first by running: python train_models.py")
    else:
        model = joblib.load(FORECAST_MODEL)
        info = joblib.load(FORECAST_INFO)
        last_period = pd.Timestamp(info["last_period"])
        periods = pd.date_range(last_period + pd.offsets.MonthBegin(1), periods=12, freq="MS")
        start_index = int(info["last_index"])
        future = pd.DataFrame({
            "time_index": range(start_index + 1, start_index + 13),
            "month": periods.month
        })
        future["month_sin"] = __import__("numpy").sin(2 * __import__("numpy").pi * future["month"] / 12)
        future["month_cos"] = __import__("numpy").cos(2 * __import__("numpy").pi * future["month"] / 12)
        predictions = model.predict(future[["time_index", "month_sin", "month_cos"]])
        forecast = pd.DataFrame({"Month": periods, "Predicted bookings": predictions.clip(0).round().astype(int)})
        st.dataframe(forecast, use_container_width=True, hide_index=True)
        fig = px.line(forecast, x="Month", y="Predicted bookings", markers=True,
                      title="Estimated bookings for the next 12 months")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Forecast is an educational baseline using a time trend and seasonal month features. It is not a guaranteed business forecast.")
