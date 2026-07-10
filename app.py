"""
=====================================================================
API PREDIKSI HARGA SAHAM NVDA MENGGUNAKAN MODEL GRU
=====================================================================
Cara Menjalankan:
    python app.py

Server akan berjalan di: http://127.0.0.1:5000

Endpoint yang tersedia:
    GET  /health         -> Cek status API
    POST /train           -> Training model dari file CSV (upload lewat Postman)
    POST /predict          -> Prediksi harga hari berikutnya dari 60 harga terakhir
    GET  /predict-from-csv -> Prediksi otomatis pakai 60 data terakhir dari CSV yang tersimpan
=====================================================================
"""

import os
import time
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import GRU, Dense, Dropout

# ---------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "model_gru_nvda.h5")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_gru_nvda.pkl")
CSV_PATH = os.path.join(MODEL_DIR, "last_uploaded.csv")

PREDICTION_WINDOW = 60  # lookback 60 hari, sama seperti kode asli

app = Flask(__name__)
CORS(app)  # Mengizinkan dashboard.html (dibuka dari file:// atau origin lain) mengakses API ini

# Cache model & scaler di memori supaya tidak load ulang setiap request
_model_cache = None
_scaler_cache = None


def load_cached_model():
    """Load model & scaler dari disk ke memori (jika belum ada di cache)."""
    global _model_cache, _scaler_cache
    if _model_cache is None:
        if not os.path.exists(MODEL_PATH):
            return None, None
        _model_cache = load_model(MODEL_PATH)
    if _scaler_cache is None:
        if not os.path.exists(SCALER_PATH):
            return None, None
        _scaler_cache = joblib.load(SCALER_PATH)
    return _model_cache, _scaler_cache


def build_gru_model(input_shape):
    """Membangun arsitektur GRU persis seperti skrip aslinya."""
    model = Sequential([
        GRU(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        GRU(units=50, return_sequences=False),
        Dropout(0.2),
        Dense(units=25),
        Dense(units=1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


# ---------------------------------------------------------------
# ENDPOINT: HEALTH CHECK
# ---------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    model_exists = os.path.exists(MODEL_PATH)
    return jsonify({
        "status": "ok",
        "model_tersedia": model_exists,
        "message": "API prediksi saham GRU aktif."
    })


# ---------------------------------------------------------------
# ENDPOINT: TRAIN MODEL DARI FILE CSV
# ---------------------------------------------------------------
@app.route("/train", methods=["POST"])
def train():
    """
    Cara pakai di Postman:
    - Method   : POST
    - URL      : http://127.0.0.1:5000/train
    - Body     : form-data
                 key   = file   (tipe: File)
                 value = pilih file NVDA_stock_history.csv dari komputer
    - Opsional : tambahkan key 'epochs' (Text) untuk atur jumlah epoch, default 5
    """
    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file CSV yang diupload. Gunakan key 'file' di form-data."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Nama file kosong."}), 400

    epochs = int(request.form.get("epochs", 5))

    # Simpan CSV yang diupload
    file.save(CSV_PATH)

    try:
        # -------- Praproses data (sama seperti skrip asli) --------
        df = pd.read_csv(CSV_PATH)
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)

        data = df.filter(["Close"])
        dataset = data.values

        if len(dataset) <= PREDICTION_WINDOW:
            return jsonify({
                "error": f"Data terlalu sedikit. Minimal butuh lebih dari {PREDICTION_WINDOW} baris data."
            }), 400

        training_data_len = int(np.ceil(len(dataset) * 0.8))

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(dataset)

        x_train, y_train = [], []
        for i in range(PREDICTION_WINDOW, training_data_len):
            x_train.append(scaled_data[i - PREDICTION_WINDOW:i, 0])
            y_train.append(scaled_data[i, 0])

        x_train, y_train = np.array(x_train), np.array(y_train)
        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

        # -------- Bangun & latih model --------
        model = build_gru_model((x_train.shape[1], 1))

        start_time = time.time()
        history = model.fit(x_train, y_train, batch_size=32, epochs=epochs, verbose=0)
        duration = time.time() - start_time

        # -------- Evaluasi dengan data testing --------
        test_data = scaled_data[training_data_len - PREDICTION_WINDOW:, :]
        x_test = []
        y_test = dataset[training_data_len:, :]

        for i in range(PREDICTION_WINDOW, len(test_data)):
            x_test.append(test_data[i - PREDICTION_WINDOW:i, 0])

        x_test = np.array(x_test)
        rmse = None
        if len(x_test) > 0:
            x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))
            predictions = model.predict(x_test, verbose=0)
            predictions = scaler.inverse_transform(predictions)
            rmse = float(np.sqrt(np.mean((predictions - y_test) ** 2)))

        # -------- Simpan model & scaler --------
        model.save(MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)

        # Update cache
        global _model_cache, _scaler_cache
        _model_cache = model
        _scaler_cache = scaler

        return jsonify({
            "message": "Training selesai dan model berhasil disimpan.",
            "durasi_training_detik": round(duration, 2),
            "epochs": epochs,
            "jumlah_data": len(dataset),
            "jumlah_data_training": int(training_data_len),
            "rmse_data_testing": rmse,
            "model_disimpan_di": MODEL_PATH
        })

    except Exception as e:
        return jsonify({"error": f"Gagal training model: {str(e)}"}), 500


# ---------------------------------------------------------------
# ENDPOINT: SIAPKAN SCALER DARI CSV (TANPA TRAINING ULANG MODEL)
# ---------------------------------------------------------------
@app.route("/prepare-scaler", methods=["POST"])
def prepare_scaler():
    """
    Dipakai kalau kamu SUDAH PUNYA file model .h5 hasil training sendiri
    (misal dari Google Colab) dan hanya perlu membangun ulang scaler-nya,
    TANPA training ulang modelnya.

    Syarat: gunakan CSV YANG SAMA PERSIS dengan yang dipakai waktu training
    model .h5 tersebut. Scaler dibentuk dari MIN & MAX seluruh data 'Close',
    sama seperti proses scaler.fit_transform(dataset) di skrip aslinya.

    Cara pakai di Postman:
    - Method : POST
    - URL    : http://127.0.0.1:5000/prepare-scaler
    - Body   : form-data -> key 'file' (tipe File) -> pilih CSV asli
    """
    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file CSV yang diupload. Gunakan key 'file' di form-data."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Nama file kosong."}), 400

    if not os.path.exists(MODEL_PATH):
        return jsonify({
            "error": f"File model '{os.path.basename(MODEL_PATH)}' belum ditemukan di folder models/. "
                     f"Taruh dulu file .h5 kamu di sana dengan nama persis 'model_gru_nvda.h5'."
        }), 400

    file.save(CSV_PATH)

    try:
        df = pd.read_csv(CSV_PATH)
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)

        data = df.filter(["Close"])
        dataset = data.values

        if len(dataset) <= PREDICTION_WINDOW:
            return jsonify({
                "error": f"Data terlalu sedikit. Minimal butuh lebih dari {PREDICTION_WINDOW} baris data."
            }), 400

        # Fit scaler pada SELURUH dataset, sama seperti skrip training asli
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(dataset)
        joblib.dump(scaler, SCALER_PATH)

        # Update cache supaya bisa langsung dipakai tanpa restart server
        global _scaler_cache, _model_cache
        _scaler_cache = scaler
        _model_cache = load_model(MODEL_PATH)

        return jsonify({
            "message": "Scaler berhasil dibuat ulang dan model .h5 kamu sudah siap dipakai.",
            "jumlah_data": len(dataset),
            "harga_min": float(dataset.min()),
            "harga_max": float(dataset.max()),
            "scaler_disimpan_di": SCALER_PATH
        })
    except Exception as e:
        return jsonify({"error": f"Gagal menyiapkan scaler: {str(e)}"}), 500


# ---------------------------------------------------------------
# ENDPOINT: PREDIKSI DARI INPUT JSON (60 HARGA TERAKHIR)
# ---------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    """
    Cara pakai di Postman:
    - Method : POST
    - URL    : http://127.0.0.1:5000/predict
    - Body   : raw -> JSON
      {
        "close_prices": [123.4, 124.1, ... total harus 60 angka ...]
      }
    """
    model, scaler = load_cached_model()
    if model is None or scaler is None:
        return jsonify({"error": "Model belum ada. Jalankan endpoint /train terlebih dahulu."}), 400

    body = request.get_json(silent=True)
    if not body or "close_prices" not in body:
        return jsonify({"error": "Body JSON harus berisi key 'close_prices' berupa list angka."}), 400

    close_prices = body["close_prices"]

    if not isinstance(close_prices, list) or len(close_prices) != PREDICTION_WINDOW:
        return jsonify({
            "error": f"'close_prices' harus berupa list berisi tepat {PREDICTION_WINDOW} angka harga penutupan berurutan."
        }), 400

    try:
        arr = np.array(close_prices, dtype=float).reshape(-1, 1)
        scaled_input = scaler.transform(arr)
        x_input = np.reshape(scaled_input, (1, PREDICTION_WINDOW, 1))

        pred_scaled = model.predict(x_input, verbose=0)
        pred_price = scaler.inverse_transform(pred_scaled)

        return jsonify({
            "prediksi_harga_berikutnya": float(pred_price[0][0])
        })
    except Exception as e:
        return jsonify({"error": f"Gagal melakukan prediksi: {str(e)}"}), 500


# ---------------------------------------------------------------
# ENDPOINT: PREDIKSI OTOMATIS DARI CSV TERAKHIR YANG DIUPLOAD
# ---------------------------------------------------------------
@app.route("/predict-from-csv", methods=["GET"])
def predict_from_csv():
    """
    Mengambil 60 harga penutupan TERAKHIR dari CSV yang pernah diupload
    lewat /train, lalu memprediksi harga berikutnya.

    Cara pakai di Postman:
    - Method : GET
    - URL    : http://127.0.0.1:5000/predict-from-csv
    """
    model, scaler = load_cached_model()
    if model is None or scaler is None:
        return jsonify({"error": "Model belum ada. Jalankan endpoint /train terlebih dahulu."}), 400

    if not os.path.exists(CSV_PATH):
        return jsonify({"error": "Belum ada CSV yang diupload. Jalankan /train terlebih dahulu."}), 400

    try:
        df = pd.read_csv(CSV_PATH)
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)
        closes = df["Close"].values

        if len(closes) < PREDICTION_WINDOW:
            return jsonify({"error": f"Data CSV kurang dari {PREDICTION_WINDOW} baris."}), 400

        last_window = closes[-PREDICTION_WINDOW:].reshape(-1, 1)
        scaled_input = scaler.transform(last_window)
        x_input = np.reshape(scaled_input, (1, PREDICTION_WINDOW, 1))

        pred_scaled = model.predict(x_input, verbose=0)
        pred_price = scaler.inverse_transform(pred_scaled)

        harga_prediksi = float(pred_price[0][0])
        harga_terakhir = float(closes[-1])
        selisih = harga_prediksi - harga_terakhir
        arah = "naik" if selisih > 0 else ("turun" if selisih < 0 else "stabil")

        # Riwayat 60 hari terakhir untuk digambar sebagai grafik di frontend
        tanggal_riwayat = [str(d.date()) for d in df.index[-PREDICTION_WINDOW:]]
        harga_riwayat = [float(v) for v in closes[-PREDICTION_WINDOW:]]

        return jsonify({
            "tanggal_terakhir_di_data": str(df.index[-1].date()),
            "harga_terakhir": harga_terakhir,
            "prediksi_harga_berikutnya": harga_prediksi,
            "arah": arah,
            "selisih": selisih,
            "persentase_perubahan": (selisih / harga_terakhir * 100) if harga_terakhir else None,
            "riwayat_tanggal": tanggal_riwayat,
            "riwayat_harga": harga_riwayat
        })
    except Exception as e:
        return jsonify({"error": f"Gagal melakukan prediksi: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
