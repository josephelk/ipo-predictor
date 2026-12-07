"""Menambah model klasifikasi SKENARIO TEKS (tfidf dan num_tfidf) untuk horizon H+1 dan H+30 ke output/v2/.

Skenario Terstruktur ("num") semua horizon dibuat oleh code/latih_model_notebook.py (sesuai notebook penelitian).

Dijalankan sekali (dari folder proyek):  python code/latih_horizon_tambahan.py

Prosedur dibuat sama dengan model H+90/H+180 yang sudah ada:
  - pembagian latih/uji 80:20, seed 42, stratifikasi label_90 (umum.bagi_data)
  - 3 skenario fitur x 5 model, tanpa tuning; hiperparameter disalin dari model H+90 yang sudah ada
  - CV AUC = rata-rata ROC-AUC validasi silang StratifiedKFold(5, shuffle, seed 42) pada 199 data latih
  - metrik uji (akurasi, presisi, recall, F1, ROC-AUC) dihitung pada 50 data uji, ambang 0,5
Catatan: skenario Terstruktur bisa direproduksi persis dari dataset_final.parquet. Fitur teks dibentuk ulang dari kolom
teks bersih di parquet dengan TF-IDF yang tersimpan, sehingga baris teks untuk horizon baru adalah perkiraan terdekat.
"""
from __future__ import annotations

import pickle
import sys
import tempfile
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import umum  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402

HORIZON_BARU = ("1", "30")
MODEL_NAMA = ["Logistic Regression", "Random Forest", "XGBoost", "AdaBoost", "CatBoost"]
SKENARIO_URUT = ["tfidf", "num_tfidf"]
CKPT = Path(tempfile.gettempdir()) / "ckpt_horizon_tambahan.pkl"   # simpanan progres sementara; dihapus bila selesai


def matriks_fitur(df: pd.DataFrame) -> pd.DataFrame:
    trf = umum.muat_ringan()["trf"]
    blok = [umum.fitur_terstruktur(df)]
    for awalan in umum.PETA_RISIKO.values():
        vec = trf["tfidf_vectorizers"][f"{awalan}_clean"]
        blok.append(pd.DataFrame(vec.transform(df[f"{awalan}_clean"].fillna("")).toarray(),
                                 columns=[f"tfidf_{awalan}__{t}" for t in vec.get_feature_names_out()], index=df.index))
    return pd.concat(blok, axis=1)


def main() -> None:
    df = umum.data_asli()
    model_lama, kolom = umum.muat_model()
    itr, ite = umum.bagi_data(df["label_90"])
    X = matriks_fitur(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    sidik = (umum.FILE_ASLI.stat().st_size, round(umum.FILE_ASLI.stat().st_mtime))
    ck = pickle.load(open(CKPT, "rb")) if CKPT.exists() else {}
    if ck.get("sidik") != sidik:
        ck = {"sidik": sidik, "baru": {}, "baris": {}}
    baru, baris = {}, []
    for h in HORIZON_BARU:
        y = df[f"label_{h}"]
        for sk in SKENARIO_URUT:
            cols = kolom[sk]
            for nama in MODEL_NAMA:
                kunci = (h, sk, nama)
                if kunci in ck["baru"]:                      # sudah selesai pada proses sebelumnya
                    baru[kunci], b = ck["baru"][kunci], ck["baris"][kunci]
                    baris.append(b)
                    continue
                m = clone(model_lama[("90", sk, nama)]["model"])
                cv_auc = float(cross_val_score(m, X.loc[itr, cols], y.loc[itr], cv=cv, scoring="roc_auc").mean())
                m.fit(X.loc[itr, cols], y.loc[itr])
                p = m.predict_proba(X.loc[ite, cols])[:, 1]
                yu, yp = y.loc[ite].to_numpy(), (p >= 0.5).astype(int)
                baru[(h, sk, nama)] = {"model": m}
                baris.append({"Horizon": f"H+{h}", "Feature Set": sk, "Model": nama, "Target": f"label_{h}", "CV AUC": cv_auc,
                              "Accuracy": accuracy_score(yu, yp), "Precision": precision_score(yu, yp, zero_division=0),
                              "Recall": recall_score(yu, yp, zero_division=0), "F1-Score": f1_score(yu, yp, zero_division=0),
                              "ROC-AUC": float(roc_auc_score(yu, p))})
                ck["baru"][kunci], ck["baris"][kunci] = baru[kunci], baris[-1]
                pickle.dump(ck, open(CKPT, "wb"))
                print(h, sk, nama, round(cv_auc, 3), round(baris[-1]["ROC-AUC"], 3), flush=True)

    art = umum.baca_pkl("models_v2")
    for k in [k for k in art["clf"] if k[0] in HORIZON_BARU and k[1] in SKENARIO_URUT]:
        del art["clf"][k]                                    # aman dijalankan ulang
    art["clf"].update(baru)
    umum.tulis_pkl("models_v2", art)

    ringkas = pd.read_csv(umum.V2_DIR / "summary_clf_v2.csv")
    ringkas = ringkas[~(ringkas["Horizon"].isin([f"H+{h}" for h in HORIZON_BARU]) & ringkas["Feature Set"].isin(SKENARIO_URUT))]
    urut = {"H+1": 0, "H+30": 1, "H+90": 2, "H+180": 3}
    ringkas = pd.concat([pd.DataFrame(baris), ringkas], ignore_index=True)
    ringkas = ringkas.sort_values("Horizon", key=lambda s: s.map(urut), kind="stable").reset_index(drop=True)
    ringkas.to_csv(umum.V2_DIR / "summary_clf_v2.csv", index=False)
    CKPT.unlink(missing_ok=True)
    print("selesai:", len(baru), "model baru")


if __name__ == "__main__":
    main()
