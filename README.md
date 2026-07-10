# API Prediksi Harga Saham NVDA (Model GRU)

API Flask lokal yang membungkus model GRU kamu supaya bisa diakses lewat Postman.

## 1. Struktur Folder

```
gru_stock_api/
├── app.py
├── requirements.txt
├── README.md
└── models/              <- otomatis dibuat, isinya model_gru_nvda.h5 & scaler
```

## 2. Instalasi (sekali saja)

Buka terminal di VS Code, di dalam folder `gru_stock_api`, lalu jalankan:

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# atau
source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

> Catatan: TensorFlow butuh Python versi 3.9–3.11. Kalau instalasi gagal karena versi Python, cek versi Python kamu dengan `python --version`.

## 3. Menjalankan Server

```bash
python app.py
```

Kalau berhasil, akan muncul log seperti:
```
 * Running on http://127.0.0.1:5000
```

Biarkan terminal ini tetap terbuka selama API dipakai.

## 4. Testing Lewat Postman

### a) Cek status API
- Method: `GET`
- URL: `http://127.0.0.1:5000/health`

### b) Training model dari file CSV
- Method: `POST`
- URL: `http://127.0.0.1:5000/train`
- Body → pilih tab **form-data**:
  | Key    | Type | Value                              |
  |--------|------|-------------------------------------|
  | file   | File | pilih `NVDA_stock_history.csv`      |
  | epochs | Text | `5` (opsional, boleh dikosongkan)   |

Proses ini akan memakan waktu (tergantung jumlah epoch & ukuran data). Setelah selesai, kamu akan menerima response JSON berisi RMSE dan info training. Model otomatis tersimpan di folder `models/`.

### c) Prediksi manual (kirim 60 harga terakhir sendiri)
- Method: `POST`
- URL: `http://127.0.0.1:5000/predict`
- Body → tab **raw**, pilih format **JSON**:
```json
{
  "close_prices": [120.1, 121.4, 119.8, "... total harus tepat 60 angka ..."]
}
```
- Response:
```json
{
  "prediksi_harga_berikutnya": 128.53
}
```

### d) Prediksi otomatis dari CSV yang sudah diupload
- Method: `GET`
- URL: `http://127.0.0.1:5000/predict-from-csv`

Endpoint ini otomatis mengambil 60 baris harga penutupan **terakhir** dari CSV yang kamu upload waktu `/train`, jadi kamu tidak perlu ketik manual 60 angka.

## 5. Kalau Kamu Sudah Punya File Model `.h5` (Tidak Perlu Training Ulang)

Kalau kamu sudah training model sebelumnya (misal di Google Colab) dan sudah punya file `.h5`, kamu **tidak perlu training ulang** lewat `/train`. Langkahnya:

1. Copy file `.h5` kamu ke folder `models/`
2. **Ganti nama file** menjadi persis: `model_gru_nvda.h5`
3. Jalankan server: `python app.py`
4. Panggil endpoint berikut untuk membangun ulang scaler-nya (tanpa training ulang model):
   - Method: `POST`
   - URL: `http://127.0.0.1:5000/prepare-scaler`
   - Body → form-data → key `file` (tipe File) → upload **CSV yang SAMA PERSIS** dengan yang dipakai saat training model `.h5` tersebut
5. Setelah sukses, model kamu langsung siap dipakai lewat `/predict` atau `/predict-from-csv`

> ⚠️ Kenapa perlu CSV lagi walau modelnya sudah jadi? Karena scaler (MinMaxScaler) yang mengubah harga ke skala 0–1 saat training **tidak ikut tersimpan di dalam file `.h5`**. Scaler dibentuk dari nilai minimum & maksimum harga di data training — dengan CSV yang sama, scaler yang terbentuk ulang akan identik dengan yang dipakai waktu training, jadi hasil prediksi tetap akurat.

## 6. Alur Kerja yang Disarankan

1. Jalankan `python app.py`
2. Panggil `POST /train` sekali (upload CSV) untuk melatih & menyimpan model
3. Setelah itu, cukup panggil `GET /predict-from-csv` kapan pun untuk prediksi cepat, atau `POST /predict` kalau mau kirim data custom
4. Model tersimpan permanen di `models/model_gru_nvda.h5`, jadi kalau server di-restart, kamu **tidak perlu training ulang** — model otomatis ke-load lagi saat endpoint `/predict` dipanggil pertama kali.

## 7. Perbedaan dari Skrip Colab Asli

- `google.colab.files.download()` dihapus (tidak relevan untuk lokal)
- Model & scaler disimpan otomatis ke folder `models/` lokal
- Scaler (MinMaxScaler) ikut disimpan pakai `joblib`, supaya proses denormalisasi saat prediksi konsisten dengan waktu training
- Grafik `matplotlib` dihilangkan dari API (karena API tidak menampilkan GUI); kalau mau tetap lihat grafik, kamu bisa jalankan skrip asli secara terpisah untuk analisis visual
