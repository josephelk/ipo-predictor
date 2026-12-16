"""Membangun skenario Terstruktur ('num') sesuai notebook penelitian (preprocessing_model.ipynb dan tuning_copy.ipynb).

Dijalankan sekali (dari folder proyek):  python code/latih_model_notebook.py
Sumber model per horizon:
  H+90                 -> preprocessing_model.ipynb : lima model dengan parameter bawaan
  H+1, H+30, H+180     -> tuning_copy.ipynb         : lima model dengan GridSearchCV (roc_auc, 5-fold) pada grid kecil
Fitur (30 kolom): 13 numerik (imputasi median + RobustScaler), Listing Board dan Sector (one-hot), Is Shareholders Lock.
  UW Tally, Market Activity, dan Offer Price TIDAK dipakai klasifikasi (sesuai notebook).
Pembagian data: 80:20, seed 42, stratifikasi label_90 (199 latih / 50 uji), sama dengan model lain di aplikasi.
Keluaran: output/v2/transformers_nb.pkl.gz; skenario 'num' di models_v2.pkl.gz dan summary_clf_v2.csv diganti.
Hasil sudah dicocokkan dengan angka yang tercetak di kedua notebook (CV AUC dan ROC-AUC uji).
"""
from __future__ import annotations

import pickle
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import umum  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, RobustScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

NUM_COLS = ["Debt (Liability) To Equity", "ROA", "Number of Shares Offered", "Share offered",
            "IPO Offer Size (represented in Rupiah)", "Owner Retention", "Promised Dividend", "Overall UW Rep",
            "uop_pct_capex", "uop_pct_bayar_utang", "uop_pct_modal_kerja", "uop_pct_akuisisi", "uop_pct_ekspansi"]
CAT_COLS, BIN_COLS = ["Listing Board", "Sector"], ["Is Shareholders Lock"]
HORIZON_SEMUA = ("1", "30", "90", "180")
TANPA_TUNING = "90"                                   # H+90 memakai hasil preprocessing_model.ipynb (parameter bawaan)
CKPT = Path(tempfile.gettempdir()) / "ckpt_model_notebook.pkl"

PARAM_GRIDS = {
    "Logistic Regression": {"C": [0.01, 1, 10]},
    "Random Forest": {"n_estimators": [100, 200, 500], "max_depth": [None, 5, 10]},
    "XGBoost": {"n_estimators": [100, 300], "max_depth": [4, 6], "learning_rate": [0.01, 0.1]},
    "AdaBoost": {"n_estimators": [100, 300], "learning_rate": [0.01, 0.1]},
    "CatBoost": {"iterations": [100], "depth": [4], "learning_rate": [0.01]},
}


def buat_model() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=42),
        "CatBoost": CatBoostClassifier(iterations=200, verbose=0, random_state=42, allow_writing_files=False),
    }


def main() -> None:
    df = umum.data_asli()
    itr, ite = umum.bagi_data(df["label_90"])
    dtr, dte = df.loc[itr], df.loc[ite]

    imputer = SimpleImputer(strategy="median").fit(dtr[NUM_COLS])
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(dtr[CAT_COLS].fillna("UNKNOWN"))
    scaler = RobustScaler().fit(imputer.transform(dtr[NUM_COLS]))
    ohe_cols = list(ohe.get_feature_names_out(CAT_COLS))

    def bangun(f: pd.DataFrame) -> pd.DataFrame:
        num = pd.DataFrame(scaler.transform(imputer.transform(f[NUM_COLS])), columns=NUM_COLS, index=f.index)
        kat = pd.DataFrame(ohe.transform(f[CAT_COLS].fillna("UNKNOWN")), columns=ohe_cols, index=f.index)
        return pd.concat([num, kat, f[BIN_COLS].astype(float)], axis=1)

    Xtr, Xte = bangun(dtr), bangun(dte)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    ck = pickle.load(open(CKPT, "rb")) if CKPT.exists() else {}

    for h in HORIZON_SEMUA:
        if h in ck:
            continue
        ytr, yte = dtr[f"label_{h}"], dte[f"label_{h}"]
        modelku, baris = {}, []
        for nama, m in buat_model().items():
            if h == TANPA_TUNING:
                cv_auc, param, terbaik = float(cross_val_score(m, Xtr, ytr, cv=cv, scoring="roc_auc").mean()), "bawaan", m
                terbaik.fit(Xtr, ytr)
            else:
                g = GridSearchCV(m, PARAM_GRIDS[nama], cv=cv, scoring="roc_auc", n_jobs=-1, refit=True).fit(Xtr, ytr)
                cv_auc, param, terbaik = float(g.best_score_), str(g.best_params_), g.best_estimator_
            p = terbaik.predict_proba(Xte)[:, 1]
            yp = terbaik.predict(Xte)
            modelku[("num", nama)] = {"model": terbaik}
            baris.append({"Horizon": f"H+{h}", "Feature Set": "num", "Model": nama, "Target": f"label_{h}", "CV AUC": cv_auc,
                          "Accuracy": accuracy_score(yte, yp), "Precision": precision_score(yte, yp, zero_division=0),
                          "Recall": recall_score(yte, yp), "F1-Score": f1_score(yte, yp), "ROC-AUC": float(roc_auc_score(yte, p)),
                          "Sumber": "preprocessing_model.ipynb" if h == TANPA_TUNING else "tuning_copy.ipynb", "Parameter": param})
            print(h, nama, round(cv_auc, 6), round(baris[-1]["ROC-AUC"], 6), param, flush=True)
        ck[h] = {"model": modelku, "baris": baris}
        pickle.dump(ck, open(CKPT, "wb"))
    if len(ck) < len(HORIZON_SEMUA):
        return

    art = umum.baca_pkl("models_v2")
    for k in [k for k in art["clf"] if k[1] == "num"]:
        del art["clf"][k]
    for h in HORIZON_SEMUA:
        for (sk, nama), v in ck[h]["model"].items():
            art["clf"][(h, sk, nama)] = v
    art["kolom"]["num"] = list(Xtr.columns)
    umum.tulis_pkl("models_v2", art)
    umum.tulis_pkl("transformers_nb", {"imputer": imputer, "scaler": scaler, "ohe": ohe, "ohe_cols": ohe_cols,
                                       "num_cols": NUM_COLS, "cat_cols": CAT_COLS, "bin_cols": BIN_COLS})

    ringkas = pd.read_csv(umum.V2_DIR / "summary_clf_v2.csv")
    ringkas = ringkas[ringkas["Feature Set"] != "num"]
    baru = pd.DataFrame([b for h in HORIZON_SEMUA for b in ck[h]["baris"]])
    urut = {"H+1": 0, "H+30": 1, "H+90": 2, "H+180": 3}
    ringkas = pd.concat([baru, ringkas], ignore_index=True)
    ringkas = ringkas.sort_values("Horizon", key=lambda s: s.map(urut), kind="stable").reset_index(drop=True)
    ringkas.to_csv(umum.V2_DIR / "summary_clf_v2.csv", index=False)
    CKPT.unlink(missing_ok=True)
    print("selesai: skenario num diganti untuk", len(HORIZON_SEMUA), "horizon")


if __name__ == "__main__":
    main()
