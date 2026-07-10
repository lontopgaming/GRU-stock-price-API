"""
=====================================================================
CLIENT UNTUK MENGIRIM DATA KE API PREDIKSI SAHAM NVDA (GRU)
=====================================================================
Script ini adalah PENGGANTI Postman -> dijalankan langsung dari terminal.

Alur yang dilakukan otomatis saat script ini dijalankan:
    1. Cek apakah API hidup (GET /health)
    2. Upload file CSV ke API untuk training (POST /train)
    3. Minta prediksi otomatis dari 60 data terakhir (GET /predict-from-csv)

Cara pakai:
    python client.py

Pastikan:
    - Server app.py sudah dijalankan duluan (python app.py)
    - File CSV (misal NVDA_stock_history.csv) ada satu folder dengan script ini,
      atau ubah CSV_FILE_PATH di bawah sesuai lokasi file kamu
=====================================================================
"""

import requests
import json
import os

# ---------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------
BASE_URL = "http://127.0.0.1:5000"
CSV_FILE_PATH = "NVDA_stock_history.csv"   # ganti sesuai lokasi file CSV kamu
EPOCHS = 5                                  # jumlah epoch training


def cek_status_api():
    """Langkah 1: Memastikan API sudah aktif sebelum mengirim data apapun."""
    print("=== 1. Mengecek Status API ===")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        response.raise_for_status()
        print(json.dumps(response.json(), indent=2))
        return True
    except requests.exceptions.ConnectionError:
        print("❌ Tidak bisa terhubung ke API. Pastikan 'python app.py' sudah dijalankan.")
        return False
    except Exception as e:
        print(f"❌ Terjadi kesalahan: {e}")
        return False


def kirim_data_training():
    """Langkah 2: Mengirim (upload) file CSV ke endpoint /train."""
    print("\n=== 2. Mengirim Data CSV untuk Training ===")

    if not os.path.exists(CSV_FILE_PATH):
        print(f"❌ File '{CSV_FILE_PATH}' tidak ditemukan. Cek kembali lokasi filenya.")
        return None

    with open(CSV_FILE_PATH, "rb") as file_csv:
        files = {"file": (os.path.basename(CSV_FILE_PATH), file_csv, "text/csv")}
        data = {"epochs": EPOCHS}

        print(f"Mengirim '{CSV_FILE_PATH}' ke API, mohon tunggu (training sedang berjalan)...")
        response = requests.post(f"{BASE_URL}/train", files=files, data=data)

    if response.status_code == 200:
        hasil = response.json()
        print("✅ Training berhasil!")
        print(json.dumps(hasil, indent=2))
        return hasil
    else:
        print(f"❌ Training gagal (status {response.status_code}):")
        print(response.text)
        return None


def minta_prediksi_dari_csv():
    """Langkah 3: Meminta prediksi otomatis memakai 60 data terakhir dari CSV."""
    print("\n=== 3. Meminta Prediksi Harga Berikutnya ===")
    response = requests.get(f"{BASE_URL}/predict-from-csv")

    if response.status_code == 200:
        hasil = response.json()
        print("✅ Prediksi berhasil!")
        print(json.dumps(hasil, indent=2))
        return hasil
    else:
        print(f"❌ Gagal mendapatkan prediksi (status {response.status_code}):")
        print(response.text)
        return None


def minta_prediksi_manual(daftar_60_harga):
    """
    Opsional: Mengirim 60 harga penutupan secara manual ke endpoint /predict.
    Berguna kalau kamu punya data harga dari sumber lain (bukan dari CSV yang diupload).
    """
    print("\n=== (Opsional) Mengirim 60 Harga Manual ke /predict ===")

    if len(daftar_60_harga) != 60:
        print(f"❌ Jumlah harga harus tepat 60, saat ini: {len(daftar_60_harga)}")
        return None

    payload = {"close_prices": daftar_60_harga}
    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code == 200:
        hasil = response.json()
        print("✅ Prediksi manual berhasil!")
        print(json.dumps(hasil, indent=2))
        return hasil
    else:
        print(f"❌ Gagal (status {response.status_code}):")
        print(response.text)
        return None


if __name__ == "__main__":
    # 1. Pastikan API hidup dulu
    if not cek_status_api():
        exit()

    # 2. Kirim CSV untuk training model
    hasil_training = kirim_data_training()

    # 3. Kalau training berhasil, langsung minta prediksi
    if hasil_training:
        minta_prediksi_dari_csv()

    # Contoh pemakaian /predict manual (aktifkan kalau perlu):
    # contoh_harga = [120.5] * 60  # ganti dengan data harga asli kamu
    # minta_prediksi_manual(contoh_harga)
