IPO STOCK PERFORMANCE PREDICTOR (versi 2, menu kiri)
====================================================
Aplikasi Streamlit untuk memprediksi apakah saham IPO akan mengungguli IHSG (klasifikasi biner)
dari data prospektus. Skripsi: Prediksi Kinerja Harga Saham Pasca-IPO berdasarkan Informasi Prospektus.

MENU (sidebar kiri)
  1. Beranda               tujuan aplikasi, angka kunci (jumlah emiten, data latih dan uji, periode IPO), tombol ke Prediksi
  2. Panduan Penggunaan    langkah pakai, format dan ukuran PDF, waktu tunggu, arti kolom form, FAQ
  3. Prediksi              unggah prospektus, kode saham (ticker), data fundamental yang bisa diedit, penjamin, sektor, papan, horizon, hasil:
                           peluang outperform, konteks historis (+ penjelasan cara membaca dan insight), dan pembanding historis (per sektor, per papan, sebaran IPO sektor)
  4. Cara Membaca Analisis arti probabilitas dan base rate, ROC-AUC, grafik historis, pembanding historis, contoh kasus, keterbatasan
  5. Informasi Tambahan    kamus istilah, kalender IPO, skor underwriter, metodologi singkat, sumber data, disclaimer

ISI FOLDER
  code/app_streamlit_v2.py        kerangka aplikasi: tema dan menu kiri (jalankan file ini)
  code/umum.py                    konstanta, pemuat model/data, evaluasi ulang pada data uji (dipakai semua halaman)
  code/halaman_info.py            Beranda, Panduan Penggunaan, Cara Membaca Analisis, Informasi Tambahan
  code/halaman_prediksi.py        menu Prediksi (form, hasil, konteks historis)
  code/grafik_pembanding.py       panel Pembanding historis (grafik per sektor, per papan, dot plot sektor)
  code/latih_model_notebook.py    membangun model skenario Terstruktur sesuai notebook penelitian
  code/tampilan.py                CSS
  code/prospectus_extractor.py    ekstraksi data dari PDF prospektus
  output/v2/                      model terlatih (models_v2.pkl.gz, transformers_nb.pkl.gz, fitted_transformers_v2.pkl) dan ringkasan metrik
  output/v2/model_terbaik/        empat model terbaik (xgboost_h1, adaboost_h30, catboost_h90, adaboost_h180 .pkl) dari run notebook terbaru
  output/artifacts/dataset_final.parquet   data 249 emiten
  data/kalender_ipo.csv, data/skor_underwriter.csv   kalender IPO dan skor reputasi penjamin emisi
  .streamlit/config.toml          tema tampilan

PEMBARUAN MODEL TERBAIK (acuan: dasar.ipynb dan tuning_last_final.ipynb)
  Empat model terbaik per horizon dimuat dari output/v2/model_terbaik/{xgboost_h1,adaboost_h30,catboost_h90,adaboost_h180}.pkl (lihat umum.muat_model),
  menggantikan model yang sama di models_v2.pkl.gz. Pemilihan: CV AUC tertinggi lintas kedua notebook, skenario Terstruktur (num).

    Horizon  Model                         Sumber               CV AUC    Akurasi uji  ROC-AUC uji
    H+1      XGBoost (tuning)              tuning_last_final    0,7294    0,78         0,7692 (*)
    H+30     AdaBoost (tuning)             tuning_last_final    0,6294    0,60         0,6308
    H+90     CatBoost (parameter bawaan)   dasar                0,6412    0,72         0,7115
    H+180    AdaBoost (tuning)             tuning_last_final    0,6864    0,68         0,7392

  (*) ROC-AUC uji H+1 di summary_clf_v2.csv adalah hasil pkl pada data uji aplikasi (0,769231). Presisi, recall, dan F1 H+1 di CSV diambil dari notebook terbaru.

CARA MENJALANKAN (Windows)
  1. Pasang Python 3.10 (disarankan 3.10 atau 3.11; versi di komputer kami: 3.10.11).
  2. Buka terminal di folder ini lalu buat lingkungan virtual:
         python -m venv venv
         venv\Scripts\activate
  3. Pasang library (versi dikunci karena file model .pkl sensitif terhadap versi scikit-learn/xgboost/catboost):
         pip install -r requirements.txt
  4. Jalankan:
         streamlit run code/app_streamlit_v2.py
     (atau klik dua kali jalankan.bat setelah langkah 2-3 selesai)
  5. Buka http://localhost:8501 di browser.

CATATAN
  - Hasil adalah keluaran penelitian akademik, BUKAN rekomendasi investasi. Data uji hanya 50 emiten.
  - Sektor industri dan papan pencatatan dipilih manual (sektor tidak tercantum di prospektus; papan tidak dibaca otomatis). Keduanya kosong sampai dipilih.
  - Contoh kasus di Cara Membaca Analisis: pembagian latih/uji direproduksi dari dataset_final.parquet dan diperiksa cocok
    dengan summary_clf_v2.csv saat halaman dibuka.
  - Kalau muncul error saat memuat model, hampir pasti versi library berbeda: pakai versi di requirements.txt.
