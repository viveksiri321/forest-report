from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ridge.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

ridge_model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

MODEL_FEATURES = ["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "ISI", "Classes", "Region"]

HTML_FORM = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8">
    <title>Forest Fire FWI Predictor</title>
    <style>
      :root { color-scheme: light; }
      body {
        font-family: 'Segoe UI', Arial, sans-serif;
        margin: 0;
        padding: 30px 20px;
        background: linear-gradient(135deg, #f4fff7, #eef6ff);
        color: #183a2b;
      }
      .card {
        max-width: 760px;
        margin: 0 auto;
        background: white;
        border-radius: 18px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.12);
        padding: 28px;
      }
      h2 { margin-top: 0; color: #136b3a; }
      p { color: #4f5f59; }
      form { display: grid; gap: 12px; }
      .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
      .field { display: flex; flex-direction: column; gap: 6px; }
      label { font-weight: 600; color: #244b3a; }
      input, select {
        padding: 10px 12px;
        border: 1px solid #c9d8cf;
        border-radius: 10px;
        font-size: 15px;
      }
      button {
        padding: 12px 16px;
        border: none;
        border-radius: 10px;
        background: #2fa85d;
        color: white;
        font-weight: 700;
        cursor: pointer;
        margin-top: 8px;
      }
      button:hover { background: #238b4b; }
      .result {
        margin-top: 16px;
        padding: 16px;
        background: #eefbf2;
        border: 1px solid #bfe8ca;
        border-radius: 12px;
      }
      .prediction-value {
        font-size: 34px;
        font-weight: 800;
        color: #0e6b32;
        margin-top: 6px;
      }
      .error { background: #fff3f3; border-color: #f0b8b8; color: #8c2c2c; }
      @media (max-width: 640px) {
        .row { grid-template-columns: 1fr; }
      }
    </style>
  </head>
  <body>
    <div class="card">
      <h2>Forest Fire FWI Predictor</h2>
      <p>Enter the weather and fire conditions to predict the FWI value.</p>
      <form method="post" action="/predict">
        <div class="row">
          <div class="field"><label>day</label><input type="number" name="day" value="{{ day_value }}" required></div>
          <div class="field"><label>month</label><input type="number" name="month" value="{{ month_value }}" required></div>
        </div>
        <div class="row">
          <div class="field"><label>year</label><input type="number" name="year" value="{{ year_value }}" required></div>
          <div class="field"><label>Temperature</label><input type="number" step="0.1" name="Temperature" value="{{ Temperature_value }}" required></div>
        </div>
        <div class="row">
          <div class="field"><label>RH</label><input type="number" step="0.1" name="RH" value="{{ RH_value }}" required></div>
          <div class="field"><label>Ws</label><input type="number" step="0.1" name="Ws" value="{{ Ws_value }}" required></div>
        </div>
        <div class="row">
          <div class="field"><label>Rain</label><input type="number" step="0.1" name="Rain" value="{{ Rain_value }}" required></div>
          <div class="field"><label>FFMC</label><input type="number" step="0.1" name="FFMC" value="{{ FFMC_value }}" required></div>
        </div>
        <div class="row">
          <div class="field"><label>DMC</label><input type="number" step="0.1" name="DMC" value="{{ DMC_value }}" required></div>
          <div class="field"><label>DC</label><input type="number" step="0.1" name="DC" value="{{ DC_value }}" required></div>
        </div>
        <div class="row">
          <div class="field"><label>ISI</label><input type="number" step="0.1" name="ISI" value="{{ ISI_value }}" required></div>
          <div class="field"><label>BUI</label><input type="number" step="0.1" name="BUI" value="{{ BUI_value }}" required></div>
        </div>
        <div class="row">
          <div class="field">
            <label>Classes</label>
            <select name="Classes">
              <option value="not fire" {% if Classes_value == 'not fire' %}selected{% endif %}>not fire</option>
              <option value="fire" {% if Classes_value == 'fire' %}selected{% endif %}>fire</option>
            </select>
          </div>
          <div class="field">
            <label>Region</label>
            <select name="Region">
              <option value="0" {% if Region_value == '0' %}selected{% endif %}>Bejaia</option>
              <option value="1" {% if Region_value == '1' %}selected{% endif %}>Sidi-Bel Abbes</option>
            </select>
          </div>
        </div>
        <button type="submit">Predict FWI</button>
      </form>

      {% if prediction is not none %}
      <div class="result">
        <strong>Prediction</strong>
        <div class="prediction-value">{{ prediction }}</div>
      </div>
      {% endif %}

      {% if error_message %}
      <div class="result error">{{ error_message }}</div>
      {% endif %}
    </div>
  </body>
</html>
"""


def encode_classes(value: Any) -> int:
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"fire", "1", "true", "yes"}:
            return 1
        if value in {"not fire", "not_fire", "0", "false", "no"}:
            return 0
    try:
        numeric = float(value)
        return 1 if numeric >= 0.5 else 0
    except (TypeError, ValueError):
        return 0


def render_form_page(payload=None, prediction=None, error_message=None):
    values = {
        "day_value": payload.get("day", 1) if payload else 1,
        "month_value": payload.get("month", 6) if payload else 6,
        "year_value": payload.get("year", 2012) if payload else 2012,
        "Temperature_value": payload.get("Temperature", 30) if payload else 30,
        "RH_value": payload.get("RH", 70) if payload else 70,
        "Ws_value": payload.get("Ws", 15) if payload else 15,
        "Rain_value": payload.get("Rain", 0.5) if payload else 0.5,
        "FFMC_value": payload.get("FFMC", 80) if payload else 80,
        "DMC_value": payload.get("DMC", 10) if payload else 10,
        "DC_value": payload.get("DC", 20) if payload else 20,
        "ISI_value": payload.get("ISI", 3) if payload else 3,
        "BUI_value": payload.get("BUI", 8) if payload else 8,
        "Classes_value": payload.get("Classes", "not fire") if payload else "not fire",
        "Region_value": payload.get("Region", "0") if payload else "0",
        "prediction": prediction,
        "error_message": error_message,
    }
    return render_template_string(HTML_FORM, **values)


@app.get("/")
def index():
    return render_form_page()


@app.post("/predict")
def predict():
    try:
        payload = {
            "day": int(request.form.get("day", 1)),
            "month": int(request.form.get("month", 1)),
            "year": int(request.form.get("year", 2012)),
            "Temperature": float(request.form.get("Temperature", 0)),
            "RH": float(request.form.get("RH", 0)),
            "Ws": float(request.form.get("Ws", 0)),
            "Rain": float(request.form.get("Rain", 0)),
            "FFMC": float(request.form.get("FFMC", 0)),
            "DMC": float(request.form.get("DMC", 0)),
            "DC": float(request.form.get("DC", 0)),
            "ISI": float(request.form.get("ISI", 0)),
            "BUI": float(request.form.get("BUI", 0)),
            "Classes": request.form.get("Classes", "not fire"),
            "Region": request.form.get("Region", "0"),
        }

        model_input = {
            "Temperature": payload["Temperature"],
            "RH": payload["RH"],
            "Ws": payload["Ws"],
            "Rain": payload["Rain"],
            "FFMC": payload["FFMC"],
            "DMC": payload["DMC"],
            "ISI": payload["ISI"],
            "Classes": encode_classes(payload["Classes"]),
            "Region": float(payload["Region"]),
        }

        input_df = pd.DataFrame([model_input], columns=MODEL_FEATURES)
        scaled_input = scaler.transform(input_df)
        prediction = ridge_model.predict(scaled_input)[0]
        formatted_prediction = round(float(prediction), 4)

        return render_form_page(payload=payload, prediction=formatted_prediction)
    except Exception as exc:
        return render_form_page(payload=request.form.to_dict(), error_message=str(exc))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
