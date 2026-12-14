import os
import re
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__, template_folder='templates', static_folder='static')

# Izinkan halaman dari VS Code Live Server (port 5500) memanggil API ini
@app.after_request
def allow_live_server(response):
    origin = request.headers.get('Origin')
    if origin in ('http://127.0.0.1:5500', 'http://localhost:5500'):
        response.headers['Access-Control-Allow-Origin'] = origin
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return response

# Path to trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'random_forest_model.joblib')

print(f"Loading model from: {MODEL_PATH}...")
model = joblib.load(MODEL_PATH)
print("Model loaded successfully!")

# Kategori yang benar-benar dikenal model, dibaca langsung dari encoder
_prep = model.named_steps['preprocessor']
_onehot = _prep.named_transformers_['cat'].named_steps['onehot']
MODEL_CATEGORIES = {
    col: [str(v) for v in values]
    for col, values in zip(_prep.transformers_[0][2], _onehot.categories_)
}

def _key(text):
    """'Merk (Giordano)' dan 'Merk Giordano' dianggap sama"""
    return re.sub(r'[^a-z0-9]', '', text.lower())

def to_model_value(col, value):
    """Ubah nilai dari web ke penulisan di dataset. Return (nilai, dikenal)."""
    if col == 'Kondisi' and value in ('-', '.'):
        value = 'Tidak ada keterangan'
    for category in MODEL_CATEGORIES[col]:
        if _key(category) == _key(value):
            return category, True
    return value, False

# Define standard feature column names required by the pipeline
FEATURE_COLS = [
    'Ukuran',
    'Kelayakan (Grade)',
    'Kondisi',
    'Tipe Kain',
    'Tipe Baju',
    'Merk (Merk/Non-Merk',
    'Polosan/Gambar (Y/N)',
    'Gender (M/F/U)'
]

# Model benchmark metadata from Final_Project_DSML___Tanpa Survei.ipynb
MODEL_METRICS = {
    "model_name": "Random Forest Regressor (300 Estimators)",
    "mae": 12286.58,
    "rmse": 17042.22,
    "r2_score": 0.6331
}

# Categorical options extracted from the trained model
FEATURE_OPTIONS = {
    "ukuran": [
        {"value": "S", "label": "S (Small)"},
        {"value": "M", "label": "M (Medium)"},
        {"value": "L", "label": "L (Large)"},
        {"value": "XL", "label": "XL (Extra Large)"},
        {"value": "All Size", "label": "All Size (Semua Ukuran)"}
    ],
    "grade": [
        {"value": "A", "label": "Grade A (Kondisi Sangat Bagus / Like New)"},
        {"value": "B", "label": "Grade B (Kondisi Bagus / Pemakaian Wajar)"},
        {"value": "C", "label": "Grade C (Kondisi Cukup / Ada Minus)"}
    ],
    "kondisi": ["-", "Ada lubang kecil + noda", "Ada noda", "Ada noda kecil", "Bagian bawah rumbainya ada yang lepas", "Bagian leher molor", "Bagian leher molor, warna pudar", "Baju bagian bawa sudah melar", "Gambar bergaris-garis", "Gambar merk hilang", "Gambar mulai hilang", "Gambar pudar", "KANCING MOLOR", "Kancing beda 1", "Karet melar", "Kerah melar", "Kerah molor", "Kusut", "MOLOR, Sablon mengelupas", "Melar dan ada noda", "NERAWANG", "NEW", "Noda coklat sedikit", "Sablon mengelupas", "Sedikit melar", "Warna pudar", "Warna pudar, leher molor", "Warna sedikit pudar", "kain kasar", "kancing beda"],
    "tipe_kain": [
        "Katun",
        "Polyester",
        "Rayon",
        "Flanel",
        "Baby Terry",
        "Knit",
        "Linen",
        "Scuba",
        "American/Japan Drill"
    ],
    "tipe_baju": [
        {"value": "Kaos", "label": "Kaos (T-Shirt)"},
        {"value": "Kerah", "label": "Kerah / Polo / Kemeja"}
    ],
    "merk": ["Non-Merk", "Merk", "Merk (3Second)", "Merk (Adidas)", "Merk (Aerostreet)", "Merk (Avenue)", "Merk (Batik Keris)", "Merk (Champion)", "Merk (Colorbox)", "Merk (Converse)", "Merk (Dragon)", "Merk (Eiger)", "Merk (Esprit)", "Merk (Etcetera)", "Merk (G.H. Bass & co)", "Merk (Gaudi)", "Merk (Giant)", "Merk (Giordano)", "Merk (Greenlight)", "Merk (Hush Puppies)", "Merk (Levistrauss)", "Merk (Mareema)", "Merk (Moutley)", "Merk (Nevada)", "Merk (New Balance)", "Merk (Nike)", "Merk (Orvis)", "Merk (Osela)", "Merk (Oto Ono)", "Merk (Planet Surf)", "Merk (Pluma)", "Merk (Puma)", "Merk (T-Zone)", "Merk (The Excecutive)", "Merk (The Monseur)", "Merk (Uniqlo)"],
    "polosan": [
        {"value": "Polos", "label": "Polos"},
        {"value": "Gambar", "label": "Gambar / Sablon"},
        {"value": "Motif Garis-garis", "label": "Motif Garis-garis"},
        {"value": "Kotak-kotak", "label": "Kotak-kotak"},
        {"value": "Batik", "label": "Batik"},
        {"value": "Polkadot", "label": "Polkadot"},
        {"value": "Warna-warni", "label": "Warna-warni"},
        {"value": "Motif", "label": "Motif lainnya"}
    ],
    "gender": [
        {"value": "M", "label": "Pria (Men)"},
        {"value": "F", "label": "Wanita (Women)"},
        {"value": "U", "label": "Unisex"}
    ]
}

def format_rupiah(amount):
    """Format numeric value into Indonesian Rupiah format"""
    try:
        val = int(round(amount))
        return f"Rp {val:,}".replace(",", ".")
    except Exception:
        return f"Rp {amount}"

@app.route('/')
def home():
    return render_template('index.html', options=FEATURE_OPTIONS, metrics=MODEL_METRICS)

@app.route('/api/options', methods=['GET'])
def get_options():
    return jsonify({
        "status": "success",
        "options": FEATURE_OPTIONS,
        "metrics": MODEL_METRICS
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"status": "error", "message": "No input JSON data provided"}), 400

        # Extract features with sensible defaults
        ukuran = data.get('ukuran', 'M').strip()
        grade = data.get('grade', 'B').strip()
        kondisi = data.get('kondisi', '-').strip()
        tipe_kain = data.get('tipe_kain', 'Katun').strip()
        tipe_baju = data.get('tipe_baju', 'Kaos').strip()
        merk = data.get('merk', 'Non-Merk').strip()
        polosan = data.get('polosan', 'Polos').strip()
        gender = data.get('gender', 'U').strip()

        # Build DataFrame with exact matching columns
        input_dict = {
            'Ukuran': ukuran,
            'Kelayakan (Grade)': grade,
            'Kondisi': kondisi,
            'Tipe Kain': tipe_kain,
            'Tipe Baju': tipe_baju,
            'Merk (Merk/Non-Merk': merk,
            'Polosan/Gambar (Y/N)': polosan,
            'Gender (M/F/U)': gender
        }

        unknown = []
        for col, value in input_dict.items():
            input_dict[col], known = to_model_value(col, value)
            if not known:
                unknown.append(value)

        df_input = pd.DataFrame([input_dict], columns=FEATURE_COLS)

        # Run prediction through the pipeline
        pred_value = float(model.predict(df_input)[0])

        # Floor prediction to at least 0 (or reasonable minimum for thrift clothes)
        pred_value = max(0.0, pred_value)

        # Calculate estimated range based on MAE
        mae = MODEL_METRICS["mae"]
        low_range = max(5000.0, pred_value - mae)
        high_range = pred_value + mae

        return jsonify({
            "status": "success",
            "prediction": round(pred_value, 2),
            "formatted_price": format_rupiah(pred_value),
            "range": {
                "min": round(low_range, 2),
                "max": round(high_range, 2),
                "formatted_min": format_rupiah(low_range),
                "formatted_max": format_rupiah(high_range)
            },
            "input_received": input_dict,
            "unknown_values": unknown,
            "model_info": MODEL_METRICS
        })

    except Exception as e:
        import traceback
        return jsonify({
            "status": "error",
            "message": str(e),
            "traceback": traceback.format_exc()
        }), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Clothing Price Prediction Server on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)