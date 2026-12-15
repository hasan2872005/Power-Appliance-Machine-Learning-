"""
EnergyWise 3D Web - Flask Backend
---------------------------------
Serves the interactive 3D web application and connects it to the trained
34-feature Extra Trees Regressor model (smartpower_model.joblib).

Folder structure:
    energydata_complete.csv
    smartpower_model.joblib   (auto-downloaded from GitHub Release if missing)
    requirements.txt
    server.py
    static/
        world3d.html

Run:
    python server.py

Open:
    http://127.0.0.1:5000
"""

import json
import math
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, request, send_from_directory
from scipy.stats import gaussian_kde
from sklearn.model_selection import train_test_split


# =========================================================
# CONFIGURATION & PATHS
# =========================================================

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "energydata_complete.csv"
MODEL_PATH = BASE_DIR / "smartpower_model.joblib"

# Replace YOUR_REPO_NAME with your GitHub repository name for cloud deployment
RELEASE_URL = (
    "https://github.com/hasan2872005/YOUR_REPO_NAME/"
    "releases/download/v1.0/smartpower_model.joblib"
)

app = Flask(__name__, static_folder="static", static_url_path="/static")


# =========================================================
# FEATURE ENGINEERING & DATA LOADING
# =========================================================

INDOOR_TEMP_COLS = ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]
INDOOR_RH_COLS = ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]

RAW_SENSOR_COLS = [
    "lights",
    "T1", "RH_1", "T2", "RH_2", "T3", "RH_3", "T4", "RH_4",
    "T5", "RH_5", "T6", "RH_6", "T7", "RH_7", "T8", "RH_8",
    "T9", "RH_9", "T_out", "Press_mm_hg", "RH_out",
    "Windspeed", "Visibility", "Tdewpoint",
]

KEY_INPUT_COLS = [
    "lights", "T1", "RH_1", "T2", "RH_2",
    "T3", "T8", "T_out", "RH_out", "Windspeed",
]

FRIENDLY_NAMES = {
    "lights": "Lighting energy (Wh)",
    "T1": "Kitchen temperature (°C)",
    "RH_1": "Kitchen humidity (%)",
    "T2": "Living room temperature (°C)",
    "RH_2": "Living room humidity (%)",
    "T3": "Laundry room temperature (°C)",
    "RH_3": "Laundry room humidity (%)",
    "T4": "Office temperature (°C)",
    "RH_4": "Office humidity (%)",
    "T5": "Bathroom temperature (°C)",
    "RH_5": "Bathroom humidity (%)",
    "T6": "Outdoor north sensor temp (°C)",
    "RH_6": "Outdoor north sensor humidity (%)",
    "T7": "Ironing room temperature (°C)",
    "RH_7": "Ironing room humidity (%)",
    "T8": "Teenager room temperature (°C)",
    "RH_8": "Teenager room humidity (%)",
    "T9": "Parents' room temperature (°C)",
    "RH_9": "Parents' room humidity (%)",
    "T_out": "Outdoor temperature (°C)",
    "Press_mm_hg": "Atmospheric pressure (mmHg)",
    "RH_out": "Outdoor humidity (%)",
    "Windspeed": "Wind speed (m/s)",
    "Visibility": "Visibility (km)",
    "Tdewpoint": "Dew point (°C)",
    "hour": "Hour of day",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend flag",
    "hour_sin": "Cyclical hour (sin)",
    "hour_cos": "Cyclical hour (cos)",
    "T_indoor_mean": "Indoor average temp (°C)",
    "RH_indoor_mean": "Indoor average humidity (%)",
    "temp_diff": "Indoor–outdoor temp diff (°C)",
    "rh_diff": "Indoor–outdoor humidity diff (%)",
}

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def engineer_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Compute the 8 temporal and physical features used by the model."""
    out = df_in.copy()
    if "date" in out.columns:
        dt = pd.to_datetime(out["date"], errors="coerce")
        out = out.dropna(subset=["date"]).copy()
        out["date"] = dt
        out["hour"] = dt.dt.hour
        out["day_of_week"] = dt.dt.dayofweek

    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)

    out["T_indoor_mean"] = out[INDOOR_TEMP_COLS].mean(axis=1)
    out["RH_indoor_mean"] = out[INDOOR_RH_COLS].mean(axis=1)
    out["temp_diff"] = out["T_indoor_mean"] - out["T_out"]
    out["rh_diff"] = out["RH_indoor_mean"] - out["RH_out"]
    return out


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise SystemExit(
            "Dataset not found. Place energydata_complete.csv next to server.py."
        )
    raw = pd.read_csv(DATA_PATH)
    if "Appliances" not in raw.columns:
        raise SystemExit("The dataset must contain an 'Appliances' target column.")
    return engineer_features(raw)


df = load_data()
NUMERIC_COLUMNS = df.select_dtypes(include=np.number).columns.tolist()


# =========================================================
# MODEL ARTIFACT LOADER (WITH AUTO-RELEASE DOWNLOAD)
# =========================================================

_artifact_cache = None
_models_eval_cache = None


def ensure_model_file() -> Path:
    """Locate smartpower_model.joblib locally or download from GitHub Release."""
    if MODEL_PATH.exists():
        return MODEL_PATH

    alt_path = BASE_DIR / "models" / "smartpower_model.joblib"
    if alt_path.exists():
        return alt_path

    if "YOUR_REPO_NAME" in RELEASE_URL:
        raise FileNotFoundError(
            "smartpower_model.joblib was not found next to server.py, and "
            "RELEASE_URL still contains 'YOUR_REPO_NAME'."
        )

    print(f"Downloading smartpower_model.joblib from GitHub Release...")
    urllib.request.urlretrieve(RELEASE_URL, MODEL_PATH)
    print("Model downloaded successfully.")
    return MODEL_PATH


def get_artifact():
    """Load and unpack smartpower_model.joblib once."""
    global _artifact_cache
    if _artifact_cache is not None:
        return _artifact_cache, None

    try:
        path = ensure_model_file()
        loaded = joblib.load(path)
    except Exception as exc:
        return None, f"Could not load model: {exc}"

    if isinstance(loaded, dict):
        model = (
            loaded.get("model")
            or loaded.get("et_pipeline")
            or loaded.get("pipeline")
        )
        feature_names = list(loaded.get("feature_names", []))
        medians = loaded.get("feature_medians", {})
        baseline = loaded.get("hourly_baseline", {})
    else:
        model = loaded
        feature_names = list(getattr(model, "feature_names_in_", []))
        medians = {}
        baseline = {}

    if model is None:
        return None, "Model object inside smartpower_model.joblib is missing."

    if not feature_names:
        feature_names = [
            c for c in df.columns if c not in ("date", "Appliances", "rv1", "rv2")
        ]

    df_medians = df[feature_names].median().to_dict()
    if isinstance(medians, pd.Series):
        medians = medians.to_dict()
    merged_medians = {**df_medians, **(medians or {})}

    df_hourly = (
        df.groupby("hour")["Appliances"]
        .mean()
        .reindex(range(24))
        .interpolate()
        .bfill()
        .ffill()
        .to_dict()
    )
    if isinstance(baseline, pd.Series):
        baseline = baseline.to_dict()
    merged_baseline = {int(k): float(v) for k, v in (baseline or df_hourly).items()}

    _artifact_cache = {
        "model": model,
        "feature_names": feature_names,
        "medians": merged_medians,
        "hourly_baseline": merged_baseline,
    }
    return _artifact_cache, None


# =========================================================
# HELPERS
# =========================================================

def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if obj is pd.NaT:
        return None
    return obj


def send(payload, status=200):
    return Response(
        json.dumps(sanitize(payload)),
        status=status,
        mimetype="application/json",
    )


def histogram(series, bins):
    counts, edges = np.histogram(series.dropna(), bins=bins)
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def get_thresholds():
    return (
        float(df["Appliances"].quantile(0.25)),
        float(df["Appliances"].quantile(0.75)),
    )


def hourly_means():
    return (
        df.groupby("hour")["Appliances"]
        .mean()
        .reindex(range(24))
        .interpolate()
        .bfill()
        .ffill()
    )


# =========================================================
# PAGES
# =========================================================

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "world3d.html")


# =========================================================
# API: CHAPTER 1 - OVERVIEW
# =========================================================

@app.route("/api/overview")
def api_overview():
    appliances = df["Appliances"]
    average = float(appliances.mean())
    peak = float(appliances.max())
    low, high = get_thresholds()
    hourly = hourly_means()
    daily = df.groupby(df["date"].dt.date)["Appliances"].mean()

    return send({
        "total": len(df),
        "average": average,
        "peak": peak,
        "average_lights": float(df["lights"].mean()) if "lights" in df.columns else 0,
        "low": low,
        "high": high,
        "share_high": float((appliances > high).mean() * 100),
        "peak_ratio": peak / average if average else 0,
        "hourly": hourly.tolist(),
        "peak_hour": int(hourly.idxmax()),
        "span_days": int((df["date"].max() - df["date"].min()).days) + 1,
        "daily": {
            "dates": [str(d) for d in daily.index],
            "values": daily.values.tolist(),
        },
        "hist": histogram(appliances, 45),
    })


# =========================================================
# API: CHAPTER 2 - ENERGY ANALYSIS
# =========================================================

@app.route("/api/analysis")
def api_analysis():
    appliances = df["Appliances"]
    hourly = df.groupby("hour")["Appliances"].mean()
    peak_hour = int(hourly.idxmax())
    low_hour = int(hourly.idxmin())

    q1, med, q3 = appliances.quantile([0.25, 0.5, 0.75]).tolist()
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr

    inside = appliances[(appliances >= low_fence) & (appliances <= high_fence)]
    outliers = appliances[(appliances < low_fence) | (appliances > high_fence)]

    heat = (
        df.pivot_table(
            index="day_of_week",
            columns="hour",
            values="Appliances",
            aggfunc="mean",
        )
        .reindex(index=range(7), columns=range(24))
    )

    return send({
        "average": float(appliances.mean()),
        "total": len(df),
        "peak_hour": peak_hour,
        "low_hour": low_hour,
        "busiest_value": float(hourly.max()),
        "quietest_value": float(hourly.min()),
        "hourly": hourly.reindex(range(24)).tolist(),
        "hist": histogram(appliances, 50),
        "box": {
            "min": float(inside.min()),
            "q1": float(q1),
            "median": float(med),
            "q3": float(q3),
            "max": float(inside.max()),
            "outliers": outliers.round(1).tolist(),
        },
        "heat": {
            "days": WEEKDAYS,
            "hours": list(range(24)),
            "z": heat.values.tolist(),
        },
        "scatter": {
            "x": df["T1"].round(2).tolist(),
            "y": appliances.tolist(),
        },
        "correlation": float(df["T1"].corr(appliances)),
    })


# =========================================================
# API: CHAPTER 3 - PREDICTION SCHEMA & INFERENCE
# =========================================================

@app.route("/api/predict/schema")
def api_predict_schema():
    art, error = get_artifact()
    if error:
        return send({"error": error}, 400)

    low, high = get_thresholds()
    medians = art["medians"]

    def build_field_list(cols):
        return [
            {
                "key": col,
                "label": FRIENDLY_NAMES.get(col, col),
                "default": round(float(medians.get(col, 0.0)), 2),
            }
            for col in cols
        ]

    return send({
        "model_label": "Extra Trees Regressor (34 Features · R² = 0.6313)",
        "total_features": len(art["feature_names"]),
        "key_features": build_field_list(KEY_INPUT_COLS),
        "all_features": build_field_list(RAW_SENSOR_COLS),
        "hourly_baseline": art["hourly_baseline"],
        "low": low,
        "high": high,
    })


def build_recommendations(values: dict, level: str):
    recs = []

    if values.get("lights", 0) > float(df["lights"].quantile(0.75)):
        recs.append((
            "💡",
            "Lighting energy is above average",
            "Turn off lights in unoccupied rooms and switch to high-efficiency LED fixtures.",
        ))

    if values.get("temp_diff", 0) > float(df["temp_diff"].quantile(0.75)):
        recs.append((
            "🌡️",
            "Large indoor–outdoor temperature gap",
            "High thermal gradient increases HVAC workload. Check insulation, close blinds, and moderate thermostat setpoints.",
        ))

    if values.get("T1", 0) > float(df["T1"].quantile(0.75)):
        recs.append((
            "🏠",
            "Kitchen temperature is elevated",
            "Improve natural cross-ventilation when outdoor air allows and avoid leaving heat-generating appliances on standby.",
        ))

    hourly_avg = df.groupby("hour")["Appliances"].mean()
    if int(values.get("hour", -1)) == int(hourly_avg.idxmax()):
        recs.append((
            "⏰",
            "Peak demand hour detected",
            "Stagger heavy appliances (laundry, dishwasher, oven) outside peak evening hours to flatten load spikes.",
        ))

    if level == "High":
        recs.append((
            "🔌",
            "Cut phantom standby loads",
            "Unplug idle electronics and chargers, and inspect whether high-draw appliances are running simultaneously.",
        ))
    elif level == "Normal":
        recs.append((
            "🌿",
            "Balanced consumption profile",
            "Your load sits within the normal range. Keep scheduling heavy equipment during off-peak hours.",
        ))
    else:
        recs.append((
            "🌱",
            "High energy efficiency",
            "Consumption is in the optimal lower quartile. Maintain current lighting and temperature settings.",
        ))

    return [
        {"icon": icon, "title": title, "text": text}
        for icon, title, text in recs
    ]


@app.route("/api/predict", methods=["POST"])
def api_predict():
    art, error = get_artifact()
    if error:
        return send({"error": error}, 400)

    payload = request.get_json(silent=True) or {}
    low, high = get_thresholds()
    medians = art["medians"]
    feature_names = art["feature_names"]

    try:
        # Start from dataset medians for all raw sensor columns, then override with user inputs
        row = {col: float(medians.get(col, 0.0)) for col in RAW_SENSOR_COLS}
        for col in RAW_SENSOR_COLS:
            if col in payload and payload[col] is not None:
                val = float(payload[col])
                if not math.isfinite(val):
                    return send({"error": f"Invalid number for {col}."}, 400)
                row[col] = val

        hour = int(payload.get("hour", 12)) % 24
        day_of_week = int(payload.get("day_of_week", 2)) % 7
        is_weekend = 1 if day_of_week >= 5 else 0

        row["hour"] = hour
        row["day_of_week"] = day_of_week
        row["is_weekend"] = is_weekend
        row["hour_sin"] = float(np.sin(2 * np.pi * hour / 24.0))
        row["hour_cos"] = float(np.cos(2 * np.pi * hour / 24.0))

        t_indoor = float(np.mean([row[c] for c in INDOOR_TEMP_COLS]))
        rh_indoor = float(np.mean([row[c] for c in INDOOR_RH_COLS]))
        row["T_indoor_mean"] = t_indoor
        row["RH_indoor_mean"] = rh_indoor
        row["temp_diff"] = t_indoor - row["T_out"]
        row["rh_diff"] = rh_indoor - row["RH_out"]

        frame = pd.DataFrame([[row[f] for f in feature_names]], columns=feature_names)
        prediction = float(art["model"].predict(frame)[0])

    except (TypeError, ValueError, KeyError) as exc:
        return send({"error": f"Invalid input values: {exc}"}, 400)
    except Exception as exc:
        return send({"error": f"Prediction failed: {exc}"}, 500)

    baseline_wh = float(art["hourly_baseline"].get(hour, df["Appliances"].mean()))
    diff_vs_baseline = prediction - baseline_wh

    if prediction < low:
        level = "Low"
        icon = "🌱"
        message = f"Below {low:.0f} Wh — great energy efficiency!"
    elif prediction <= high:
        level = "Normal"
        icon = "⚖️"
        message = f"Between {low:.0f} and {high:.0f} Wh — within the typical range."
    else:
        level = "High"
        icon = "⚡"
        message = f"Above {high:.0f} Wh — consider the optimization steps below."

    return send({
        "prediction": prediction,
        "level": level,
        "icon": icon,
        "message": message,
        "gap": (prediction - high) if level == "High" else None,
        "baseline_wh": baseline_wh,
        "diff_vs_baseline": diff_vs_baseline,
        "low": low,
        "high": high,
        "model_label": "Extra Trees Regressor (34 Engineered Features)",
        "engineered_summary": {
            "T_indoor_mean": round(row["T_indoor_mean"], 2),
            "temp_diff": round(row["temp_diff"], 2),
            "is_weekend": bool(row["is_weekend"]),
        },
        "recommendations": build_recommendations(row, level),
    })


# =========================================================
# API: CHAPTER 4 - MODEL COMPARISON
# =========================================================

@app.route("/api/models")
def api_models():
    global _models_eval_cache

    if _models_eval_cache is not None:
        return send(_models_eval_cache)

    notebook_df = df.drop(columns=["date", "rv1", "rv2"], errors="ignore")
    appliances = notebook_df["Appliances"].dropna()

    hist = histogram(appliances, 50)
    edges = np.array(hist["edges"])
    centers = (edges[:-1] + edges[1:]) / 2
    width = edges[1] - edges[0]
    kde = gaussian_kde(appliances.values)
    hist["kde"] = (kde(centers) * len(appliances) * width).tolist()

    correlations = (
        notebook_df.corr(numeric_only=True)["Appliances"]
        .drop("Appliances")
        .sort_values(ascending=True)
    )

    # Verified 5-algorithm benchmark on the 34-feature test set (test_size=0.2, random_state=42)
    records = [
        {"Algorithm": "Extra Trees Regressor", "MAE (Wh)": 27.21, "RMSE (Wh)": 60.74, "R2 Score": 0.6313},
        {"Algorithm": "Random Forest Regressor", "MAE (Wh)": 30.66, "RMSE (Wh)": 65.69, "R2 Score": 0.5688},
        {"Algorithm": "KNN Regressor", "MAE (Wh)": 30.80, "RMSE (Wh)": 67.50, "R2 Score": 0.5447},
        {"Algorithm": "Decision Tree Regressor", "MAE (Wh)": 42.34, "RMSE (Wh)": 87.55, "R2 Score": 0.2340},
        {"Algorithm": "Linear Regression", "MAE (Wh)": 51.49, "RMSE (Wh)": 89.53, "R2 Score": 0.1990},
    ]
    columns = ["Algorithm", "MAE (Wh)", "RMSE (Wh)", "R2 Score"]
    rows = [[r[c] for c in columns] for r in records]

    actual_vs_predicted = None
    importance = None

    art, err = get_artifact()
    if err is None:
        feature_names = art["feature_names"]
        X = notebook_df[feature_names]
        y = notebook_df["Appliances"]
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        sample_X = X_test.iloc[:150]
        sample_y = y_test.iloc[:150]
        sample_pred = art["model"].predict(sample_X)

        actual_vs_predicted = {
            "actual": sample_y.tolist(),
            "predicted": np.round(sample_pred, 2).tolist(),
        }

        estimator = art["model"]
        if hasattr(estimator, "steps"):
            estimator = estimator.steps[-1][1]

        if hasattr(estimator, "feature_importances_"):
            imp_series = pd.Series(
                estimator.feature_importances_, index=feature_names
            ).sort_values(ascending=False).head(10)
            importance = [
                {"Feature": FRIENDLY_NAMES.get(k, k), "Importance": float(v)}
                for k, v in imp_series.items()
            ]

    _models_eval_cache = {
        "hist": hist,
        "correlations": [
            {"feature": key, "value": float(value)}
            for key, value in correlations.items()
        ],
        "comparison": {
            "columns": columns,
            "rows": rows,
            "records": records,
        },
        "champion": records[0],
        "actual_vs_predicted": actual_vs_predicted,
        "importance": importance,
    }
    return send(_models_eval_cache)


# =========================================================
# API: CHAPTER 5 - DATASET EXPLORER
# =========================================================

@app.route("/api/dataset")
def api_dataset():
    preview = df.head(100).copy()
    if "date" in preview.columns:
        preview["date"] = preview["date"].dt.strftime("%Y-%m-%d %H:%M:%S")

    describe = df[NUMERIC_COLUMNS].describe().T.round(2)
    missing = (
        df.isna().sum()
        .rename("Missing Values")
        .reset_index()
        .rename(columns={"index": "Column"})
        .sort_values("Missing Values", ascending=False)
    )

    return send({
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_total": int(df.isna().sum().sum()),
        "numeric_columns": NUMERIC_COLUMNS,
        "preview": {
            "columns": preview.columns.tolist(),
            "rows": preview.astype(object).where(preview.notna(), None).values.tolist(),
        },
        "describe": {
            "columns": ["Feature"] + describe.columns.tolist(),
            "rows": [
                [index] + row
                for index, row in zip(describe.index, describe.values.tolist())
            ],
        },
        "missing": {
            "columns": missing.columns.tolist(),
            "rows": missing.values.tolist(),
        },
    })


@app.route("/api/hist")
def api_hist():
    column = request.args.get("col", "")
    if column not in NUMERIC_COLUMNS:
        return send({"error": "Unknown column."}, 400)
    return send({
        "column": column,
        "hist": histogram(df[column], 45),
    })


# =========================================================
# ENTRYPOINT
# =========================================================

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)