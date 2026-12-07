IPO STOCK PERFORMANCE PREDICTOR (versi 2, menu kiri)
====================================================
Aplikasi Streamlit untuk memprediksi apakah saham IPO akan mengungguli IHSG (klasifikasi biner)
dari data prospektus. Skripsi: Prediksi Kinerja Harga Saham Pasca-IPO berdasarkan Informasi Prospektus.

MENU (sidebar kiri)
  1. Beranda               tujuan aplikasi, angka kunci (jumlah emiten, data latih dan uji, periode IPO), tombol ke Prediksi
  2. Panduan Penggunaan    langkah pakai, format dan ukuran PDF, waktu tunggu, arti kolom form, FAQ
  3. Prediksi              unggah prospektus, data fundamental yang bisa diedit, penjamin, sektor, horizon, hasil:
                           peluang outperform, konteks historis (+ penjelasan cara membaca dan insight), dan pembanding historis (per sektor, per papan, sebaran IPO sektor)
  4. Cara Membaca Analisis arti probabilitas dan base rate, ROC-AUC, grafik historis, pembanding historis, contoh kasus, keterbatasan
  5. Indikator Teknikal    harga vs IHSG, MA20/50/200, RSI, MACD, volume + prediksi vs realisasi per emiten
  6. Informasi Tambahan    kamus istilah, kalender IPO, skor underwriter, metodologi singkat, sumber, disclaimer, referensi

PERUBAHAN DARI VERSI SEBELUMNYA
  - Menu "Hasil Model" dan "Data" dihapus (halaman_model.py dan halaman_data.py ikut dihapus).
  - Warna tema diganti dari maroon ke amber (#f0b429, teks gelap di atasnya) agar kontras di latar gelap; MA50 dan garis Signal di grafik teknikal jadi ungu muda agar tidak kembar dengan tema.
  - Halaman hasil prediksi: "Top 5 fitur paling berpengaruh" dihapus.
  - Konteks historis kini diberi penjelasan cara membaca grafik dan insight (dihitung otomatis dari data).
  - Prediksi harga (regresi) sempat ditambahkan lalu dihapus seluruhnya: kode, model, ringkasan, dan teks terkait. Aplikasi hanya klasifikasi.
  - Di bawah Konteks historis kini ada panel "Pembanding historis" (tiga tab, code/grafik_pembanding.py), semuanya mengikuti jangka waktu
    yang dipilih di form prediksi dan menyorot sektor serta papan emiten:
        Per sektor            persen IPO per sektor yang mengungguli IHSG
        Per papan pencatatan  sama menurut papan, plus penjelasan tiap papan (Akselerasi, Pengembangan, Utama, Ekonomi Baru) dan contoh emiten
        Hasil IPO di sektor ini   dot plot, satu titik = satu IPO di sektor yang sama
    Tiap grafik punya kotak "Cara membaca grafik ini", insight (dihitung dari data), dan catatan. Kelompok dengan kurang dari 5 emiten tidak ditampilkan.
  - Beranda: tabel "Model terbaik" per jangka waktu dihapus; di bawah strip angka ada satu kalimat penjelas data latih dan uji.
  - Horizon bertambah dari 2 menjadi 4: H+1, H+30, H+90, H+180 (1 hari, 1 bulan, 3 bulan, 6 bulan).
    Model klasifikasi H+1 dan H+30 dilatih dengan code/latih_horizon_tambahan.py (prosedur sama dengan H+90/H+180: pembagian
    data, validasi silang 5-fold, parameter model disalin; menambah model skenario teks ke output/v2/models_v2.pkl.gz dan baris ke
    summary_clf_v2.csv). Skenario Terstruktur direproduksi persis; skenario teks untuk dua horizon baru adalah perkiraan terdekat.
  - Model terbaik per horizon kini mengikuti dua notebook penelitian (skenario Terstruktur, 30 fitur):
        H+1 XGBoost (tuning), H+30 AdaBoost (tuning), H+90 CatBoost (parameter bawaan), H+180 AdaBoost (tuning).
    H+90 dari preprocessing_model.ipynb; H+1, H+30, H+180 dari tuning_copy.ipynb. Dibangun ulang dengan
    code/latih_model_notebook.py (hasilnya dicocokkan dengan angka di notebook). Fitur UW Tally, Market Activity, dan
    Offer Price tidak lagi dipakai klasifikasi baku (kolomnya tetap tampil di form; skenario teks lama masih memakainya). Skenario baku kini Terstruktur.
    Urutan menjalankan bila model dibuat ulang: latih_model_notebook.py, lalu latih_horizon_tambahan.py (skenario teks).
  - Kalimat di bagian Keterbatasan (halaman Cara Membaca Analisis) ditulis ulang dan disesuaikan dengan empat horizon.

ISI FOLDER
  code/app_streamlit_v2.py        kerangka aplikasi: tema dan menu kiri (jalankan file ini)
  code/umum.py                    konstanta, pemuat model/data, evaluasi ulang pada data uji (dipakai semua halaman)
  code/halaman_info.py            Beranda, Panduan Penggunaan, Cara Membaca Analisis, Informasi Tambahan
  code/halaman_prediksi.py        menu Prediksi (form, hasil, konteks historis)
  code/grafik_pembanding.py       panel Pembanding historis (grafik per sektor, per papan, dot plot sektor)
  code/latih_model_notebook.py    membangun model skenario Terstruktur sesuai notebook penelitian
  code/latih_horizon_tambahan.py  melatih skenario teks untuk H+1 dan H+30
  code/halaman_teknikal.py        menu Indikator Teknikal
  code/tampilan.py                CSS
  code/prospectus_extractor.py    ekstraksi data dari PDF prospektus
  output/v2/                      model terlatih (models_v2.pkl.gz, transformers_nb.pkl.gz, fitted_transformers_v2.pkl) dan ringkasan metrik
  output/artifacts/dataset_final.parquet   data 249 emiten
  data/kalender_ipo.csv, data/skor_underwriter.csv   kalender IPO dan skor reputasi penjamin emisi
  .streamlit/config.toml          tema tampilan

CARA MENJALANKAN (Windows)
  1. Pasang Python 3.10 (disarankan 3.10 atau 3.11; versi di komputer pembuat: 3.10.11).
  2. Buka terminal di folder ini lalu buat lingkungan virtual:
         python -m venv venv
         venv\Scripts\activate
  3. Pasang library (versi dikunci karena file model .pkl sensitif terhadap versi scikit-learn/xgboost/catboost):
         pip install -r requirements.txt
  4. Jalankan:
         streamlit run code/app_streamlit_v2.py
     (atau klik dua kali jalankan.bat setelah langkah 2-3 selesai)
  5. Buka http://localhost:8501 di browser.

INDIKATOR TEKNIKAL: KEBUTUHAN INTERNET
  Harga harian diambil dari Yahoo Finance (kode saham + ".JK", IHSG = ^JKSE) saat tombol "Ambil data harga" ditekan,
  lewat library yfinance. Menu lain tidak memerlukan internet. Bila Yahoo Finance gagal (koneksi, kode tidak tersedia,
  atau saham sudah delisting), pilih "Unggah CSV" pada bagian Sumber data harga (format seperti unduhan Yahoo Finance:
  kolom Date atau Tanggal, Close, dan opsional Volume). Data harga ini hanya untuk informasi, tidak dipakai model.

CATATAN
  - Hasil adalah keluaran penelitian akademik, BUKAN rekomendasi investasi. Data uji hanya 50 emiten.
  - Sektor industri dipilih manual (tidak tercantum di prospektus).
  - Perbandingan prediksi vs realisasi memakai skenario Terstruktur saja: pembagian latih/uji direproduksi
    dari dataset_final.parquet dan diperiksa cocok dengan summary_clf_v2.csv saat aplikasi dibuka. Skenario berbasis teks
    tidak bisa direproduksi persis dari berkas data yang ada.
  - Kalau muncul error saat memuat model, hampir pasti versi library berbeda: pakai versi di requirements.txt.
