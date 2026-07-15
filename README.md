# Backend DR-Scan (Flask + EfficientNetB0 + Grad-CAM)

Backend ini menjalankan inferensi model klasifikasi retinopati diabetik dan
menghitung Grad-CAM asli (bukan simulasi) untuk dipanggil dari `index.html`.

## 1. Install dependency

```bash
cd backend
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Letakkan model hasil training

Setelah kamu selesai training EfficientNetB0 (di Google Colab atau lokal) dan
menyimpannya dengan `model.save(...)`, letakkan filenya di:

```
backend/model/efficientnetb0_dr.h5
```

Nama file dan path ini harus persis sama dengan `MODEL_PATH` di `app.py`.
Kalau file belum ada, backend tetap bisa jalan (untuk keperluan tes koneksi),
tapi prediksinya memakai bobot ImageNet + head yang belum dilatih — jadi
hasilnya belum bermakna secara medis. Ini akan terlihat di response API lewat
field `"model_trained": false`.

## 3. Jalankan server

```bash
python app.py
```

Server berjalan di `http://localhost:5000`. Cek dengan membuka
`http://localhost:5000/health` di browser — harus muncul JSON status `ok`.

## 4. Buka index.html

Buka `index.html` (di folder utama, satu tingkat di atas `backend/`) langsung
di browser. Selama server Flask ini aktif, tombol upload akan otomatis
memanggil `http://localhost:5000/predict` dan menampilkan hasil beneran dari
model + heatmap Grad-CAM asli. Kalau server ini mati, web akan otomatis
jatuh ke mode simulasi (heuristik piksel) supaya tetap bisa didemokan.

## Catatan tentang arsitektur model

`build_untrained_model()` di `app.py` mengasumsikan kamu menyimpan model
dengan struktur: `EfficientNetB0(include_top=False)` + `GlobalAveragePooling2D`
+ `Dropout` + `Dense(5, softmax)`. Kalau arsitektur head klasifikasimu di
notebook training beda (misal ada layer Dense tambahan), itu tidak masalah —
begitu kamu load model asli dengan `tf.keras.models.load_model(...)`,
arsitektur head yang dipakai adalah yang tersimpan di file `.h5`, bukan
`build_untrained_model()`. Fungsi itu hanya dipakai sebagai fallback ketika
file model belum ditemukan.

Layer konvolusi terakhir untuk Grad-CAM dideteksi otomatis
(`find_last_conv_layer`), jadi tidak perlu diubah manual kecuali kamu memakai
arsitektur backbone yang berbeda dari EfficientNetB0.
