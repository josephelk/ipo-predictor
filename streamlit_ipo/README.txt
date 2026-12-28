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

PERUBAHAN DARI VERSI SEBELUMNYA
  - Menu "Hasil Model" dan "Data" dihapus (halaman_model.py dan halaman_data.py ikut dihapus).
  - Warna tema diganti dari maroon ke amber (#f0b429, teks gelap di atasnya) agar kontras di latar gelap.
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
  - Perbaikan glitch form Prediksi: pilihan Sektor, Papan, dan Jangka Waktu (juga kotak lock-up) kadang tidak berubah pada klik pertama.
    Penyebab: nilai awal widget dipasang lewat parameter index/value yang berubah tiap run, sehingga Streamlit menganggapnya widget baru dan
    mengabaikan klik. Kini widget memakai key tetap (in_sektor, in_papan, in_jangka, lock_*) dan nilai awal dipasang lewat session_state.
  - Pilihan "Fitur yang dipakai", pilihan model, dan panel "Pengaturan lanjutan" dihapus: aplikasi selalu memakai skenario Terstruktur dan
    model terbaik tiap jangka waktu. Skenario teks (TF-IDF) tidak lagi dipakai: kode, kotak faktor risiko, model, dan baris ringkasannya dihapus
    (hasil perbandingan teks ada di notebook penelitian). Papan pencatatan pindah ke form utama di samping Sektor, tanpa nilai awal.
  - Input kode saham (ticker, 4 huruf, contoh BBCA) wajib diisi dan ditampilkan di hasil prediksi; kotak Skenario dan Model di hasil dihapus.
  - Kotak "Detail model dan keterbatasan" di halaman hasil dihapus. Menu Indikator Teknikal (grafik harga, RSI, MACD, volume, dan tabel
    prediksi vs realisasi), halaman_teknikal.py, dan library yfinance dihapus; aplikasi tidak lagi memerlukan internet saat berjalan.
  - Kartu Beranda "Model ML hybrid" diganti "Model machine learning"; tab "Sumber dan referensi" menjadi "Sumber data" (referensi dihapus).
  - Teks batas unggah bawaan Streamlit disembunyikan lewat CSS; batas yang berlaku dan ditulis aplikasi adalah 50 MB.
  - Model terbaik per horizon kini mengikuti dua notebook penelitian (skenario Terstruktur, 30 fitur):
        H+1 AdaBoost (tuning), H+30 AdaBoost (tuning), H+90 CatBoost (parameter bawaan), H+180 AdaBoost (tuning).
    Sumber model: lihat bagian "PEMBARUAN MODEL TERBAIK" di bawah. Model non-pemenang di models_v2.pkl.gz dibangun ulang dengan
    code/latih_model_notebook.py (jangan dijalankan ulang, karena menimpa summary_clf_v2.csv). Fitur UW Tally, Market Activity,
    dan Offer Price tidak dipakai klasifikasi (kolomnya tetap tampil di form).
  - Kalimat di bagian Keterbatasan (halaman Cara Membaca Analisis) ditulis ulang dan disesuaikan dengan empat horizon.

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
  output/v2/model_terbaik/        empat model terbaik (adaboost_h1, adaboost_h30, catboost_h90, adaboost_h180 .pkl) dari run notebook terbaru
  output/artifacts/dataset_final.parquet   data 249 emiten
  data/kalender_ipo.csv, data/skor_underwriter.csv   kalender IPO dan skor reputasi penjamin emisi
  .streamlit/config.toml          tema tampilan

PEMBARUAN MODEL TERBAIK (acuan: dasar.ipynb dan tuning_last_final.ipynb)
  Empat model terbaik per horizon dimuat dari output/v2/model_terbaik/{adaboost_h1,adaboost_h30,catboost_h90,adaboost_h180}.pkl (lihat umum.muat_model),
  menggantikan model yang sama di models_v2.pkl.gz. Pemilihan: CV AUC tertinggi lintas kedua notebook, skenario Terstruktur (num).

    Horizon  Model                         Sumber               CV AUC    Akurasi uji  ROC-AUC uji
    H+1      AdaBoost (tuning, pohon dasar) tuning_last_final_copy 0,7413  0,82         0,7587
    H+30     AdaBoost (tuning)             tuning_last_final    0,6294    0,60         0,6308
    H+90     CatBoost (parameter bawaan)   dasar                0,6412    0,72         0,7115
    H+180    AdaBoost (tuning, pohon dasar) tuning_last_final_copy 0,6889  0,66         0,7517

  H+1 dan H+180 berasal dari tuning_last_final_copy.ipynb (AdaBoost dengan pohon dasar DecisionTree, max_features sqrt). H+30 dan H+90 tetap
  dari run sebelumnya, karena CV AUC-nya masih tertinggi di antara semua notebook.
  Baris 16 model non-pemenang di CSV berasal dari run lama dan cocok dengan model yang sama di models_v2.pkl.gz.
  - 16 model lain (bukan yang terbaik) masih berasal dari models_v2.pkl.gz dan baris CSV-nya belum diperbarui ke notebook terbaru
    (sumber: tuning_copy / preprocessing_model). Model-model itu tidak dipakai untuk prediksi.
  - Jangan menjalankan ulang code/latih_model_notebook.py: skrip itu menimpa summary_clf_v2.csv dengan angka run lama.

ANALISIS PROSPEKTUS (halaman hasil prediksi)
  Di atas kotak hasil prediksi tampil ringkasan prospektus: emiten (kode saham, sektor, papan), IPO Overview, lalu empat kategori
  (kepemilikan, penggunaan dana, finansial, faktor risiko). Kodenya ada di code/analisis_prospektus.py, dipanggil dari layar_hasil().
  - Kepemilikan: dua irisan (pemegang saham lama dan publik) dari Owner Retention dan Share offered; irisan "Lainnya" muncul bila tidak berjumlah 100%.
  - Penggunaan dana: dari persentase rencana penggunaan dana yang terbaca; nominal rupiah = persentase x dana IPO.
  - Finansial: DER dan ROA dibandingkan dengan median data latih.
  - Faktor risiko: porsi panjang teks tiap kategori bab risiko dan kutipan awal risiko utama; bukan jumlah butir risiko.
  Bagian yang tidak terbaca dari PDF ditulis "tidak terbaca", tidak diisi tebakan. Nama perusahaan belum dibaca, sehingga yang tampil kode saham.
  Tab Sumber data (halaman Informasi): ditambah rentang tanggal pencatatan data (8 Maret 2021 sampai 17 Desember 2025).

NAVIGASI HALAMAN PREDIKSI
  - Jangka waktu awalnya kosong dan wajib dipilih sebelum "Jalankan prediksi".
  - Setiap pindah layar (form ke hasil, hasil ke form) halaman dibuka dari paling atas.
  - Tombol "Prediksi ulang": kembali ke form dengan prospektus dan isian yang sama, untuk mencoba jangka waktu lain.
  - Tombol "Prediksi prospektus baru": mengosongkan semua isian dan kembali ke form awal.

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

CATATAN
  - Hasil adalah keluaran penelitian akademik, BUKAN rekomendasi investasi. Data uji hanya 50 emiten.
  - Sektor industri dan papan pencatatan dipilih manual (sektor tidak tercantum di prospektus; papan tidak dibaca otomatis). Keduanya kosong sampai dipilih.
  - Contoh kasus di Cara Membaca Analisis: pembagian latih/uji direproduksi dari dataset_final.parquet dan diperiksa cocok
    dengan summary_clf_v2.csv saat halaman dibuka.
  - Kalau muncul error saat memuat model, hampir pasti versi library berbeda: pakai versi di requirements.txt.
