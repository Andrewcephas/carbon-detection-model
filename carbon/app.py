from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
import pandas as pd
import joblib
import os
import time
from fpdf import FPDF

app = Flask(__name__, template_folder="templates")

# Load trained model
model = joblib.load("random_forest_model.pkl")

# derive FEATURES from model if possible
try:
    FEATURES = list(model.feature_names_in_)
except Exception:
    # fallback: update these to match your trained model if needed
    FEATURES = ["Clay", "Sand", "Silt", "BulkDensity", "pH",
                "Elevation", "NDVI", "Rainfall", "Temperature"]

# Recommendation logic (same banding as before)
def generate_recommendations(totc):
    rec = {}
    if totc < 10:
        rec["category"] = "VERY LOW"
        rec["category_text"] = "Very low Soil Organic Carbon"
        rec["icon"] = "⚠️"
        rec["crop"] = ["Sorghum", "Millet", "Cowpeas", "Cassava"]
        rec["actions"] = [
            "Apply large amounts of compost/manure (5–10 t/ha).",
            "Use mulching and cover crops to build organic matter.",
            "Avoid deep tillage; adopt conservation tillage.",
            "Plant legumes and green manures to fix nitrogen."
        ]
        rec["risks"] = ["High erosion risk", "Very poor water retention", "Low yields"]
        rec["fertilizer"] = "Organic inputs + small, balanced NPK."
    elif 10 <= totc < 20:
        rec["category"] = "LOW"
        rec["category_text"] = "Low Soil Organic Carbon"
        rec["icon"] = "⚠️"
        rec["crop"] = ["Maize (low density)", "Beans", "Sweet potatoes"]
        rec["actions"] = [
            "Add compost or manure regularly.",
            "Rotate with legumes and retain residues.",
            "Apply green manure during off-season."
        ]
        rec["risks"] = ["Moderate erosion", "Declining yields over time"]
        rec["fertilizer"] = "Blend organic manure + moderate NPK per soil test."
    elif 20 <= totc < 40:
        rec["category"] = "MEDIUM"
        rec["category_text"] = "Medium Soil Organic Carbon"
        rec["icon"] = "🌱"
        rec["crop"] = ["Maize", "Beans", "Irish potatoes", "Vegetables"]
        rec["actions"] = [
            "Maintain organic inputs and conservation practices.",
            "Intercrop with legumes to fix nitrogen."
        ]
        rec["risks"] = ["Low erosion", "Possible nutrient imbalance"]
        rec["fertilizer"] = "NPK as required + annual compost."
    else:
        rec["category"] = "HIGH"
        rec["category_text"] = "High Soil Organic Carbon"
        rec["icon"] = "🌾"
        rec["crop"] = ["Avocado", "Coffee", "High-value vegetables"]
        rec["actions"] = [
            "Maintain residues and minimal tillage.",
            "Promote agroforestry and biodiversity."
        ]
        rec["risks"] = ["Watch for nitrogen immobilization if residues are high"]
        rec["fertilizer"] = "Apply nutrients only as per soil test."
    return rec

@app.route("/")
def index():
    return render_template("index.html", features=FEATURES)

@app.route("/autofill", methods=["GET"])
def autofill():
    # Example demo values and 3 real field examples are provided by frontend
    demo = {}
    for i, f in enumerate(FEATURES):
        demo[f] = float(1 + i * 0.5)
    return jsonify(demo)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = []
        for f in FEATURES:
            v = request.form.get(f, "")
            values.append(float(v) if v not in ("", None) else 0.0)
        X = np.array(values).reshape(1, -1)
        pred = float(model.predict(X)[0])
        rec = generate_recommendations(pred)
        # also return class ranges for front-end chart
        ranges = {
            "very_low": 10,
            "low": 20,
            "medium": 40
        }
        return jsonify({
            "prediction": round(pred, 3),
            "recommendations": rec,
            "ranges": ranges
        })
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/export_pdf", methods=["POST"])
def export_pdf():
    try:
        data = request.json
        pred = data.get("prediction")
        rec = data.get("recommendations", {})
        lat = data.get("lat", "")
        lon = data.get("lon", "")

        # Create a simple PDF using fpdf
        ts = int(time.time())
        fname = f"recommendation_{ts}.pdf"
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "Soil Organic Carbon Recommendation", ln=True, align="C")
        pdf.ln(6)

        pdf.set_font("Arial", size=12)
        pdf.cell(0, 8, f"Predicted TOTC: {pred}", ln=True)
        pdf.cell(0, 8, f"Location (lat, lon): {lat}, {lon}", ln=True)
        pdf.ln(4)

        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Soil Category:", ln=True)
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 6, rec.get("category_text", ""))

        pdf.ln(2)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Recommended Crops:", ln=True)
        pdf.set_font("Arial", size=12)
        for c in rec.get("crop", []):
            pdf.cell(0, 6, f"- {c}", ln=True)

        pdf.ln(2)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Recommended Actions:", ln=True)
        pdf.set_font("Arial", size=12)
        for a in rec.get("actions", []):
            pdf.multi_cell(0, 6, f"- {a}")

        pdf.ln(2)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Risks:", ln=True)
        pdf.set_font("Arial", size=12)
        for r in rec.get("risks", []):
            pdf.cell(0, 6, f"- {r}", ln=True)

        pdf.ln(4)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Fertilizer Advice:", ln=True)
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 6, rec.get("fertilizer", ""))

        pdf.output(fname)

        return jsonify({"download": fname})
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/download/<path:filename>", methods=["GET"])
def download(filename):
    if os.path.exists(filename):
        return send_file(filename, as_attachment=True)
    return "File not found", 404

if __name__ == "__main__":
    app.run(debug=True)
