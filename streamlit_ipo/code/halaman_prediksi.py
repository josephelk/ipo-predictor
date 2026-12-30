"""Menu Prediksi: unggah prospektus, isi/koreksi data, jalankan model, lalu baca hasilnya.

Logika (ekstraksi, pembentukan fitur, hitung, laporan, form, hasil) dipindahkan apa adanya dari
app_streamlit_v2.py versi sebelumnya. Perubahan hanya: judul halaman, draf isian yang disimpan
(_draft) agar form tidak hilang saat pindah menu, dan fungsi halaman() sebagai pintu masuk menu.
"""
from __future__ import annotations

import html
import re
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from analisis_prospektus import panel_analisis  # noqa: E402
from grafik_pembanding import panel_pembanding  # noqa: E402
from umum import (FILE_ASLI, FITUR_FORM, HORIZON, JANGKA_TEKS, MAKS_MB, NAMA_FITUR, angka as fmt_angka,
                  header, kinerja_model, muat_model, muat_ringan, muat_transformer_nb, persen, pe, urut_model)


@st.cache_data(show_spinner=False, max_entries=8)
def ekstrak(berkas_bytes: bytes, nama_berkas: str) -> dict:
    R = muat_ringan()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(berkas_bytes)
        tmp = Path(f.name)
    try:
        halaman = pe.baca_pdf(tmp)
    finally:
        tmp.unlink(missing_ok=True)

    pen = pe.ekstrak_penawaran(halaman)
    keu = pe.ekstrak_keuangan(halaman)
    uw = pe.ekstrak_penjamin(halaman)
    uop = pe.ekstrak_uop(halaman, dana_kotor=pen["nilai_penawaran"])
    tgl = pe.tanggal_pencatatan(halaman)
    risiko = pe.ekstrak_risiko(halaman)
    hasil = {
        "Number of Shares Offered": pen["jumlah_saham"], "Share offered": pen["porsi_saham"],
        "Offer Price": pen["harga_penawaran"], "IPO Offer Size (represented in Rupiah)": pen["nilai_penawaran"],
        "Owner Retention": pen["owner_retention"], "Debt (Liability) To Equity": keu["der"], "ROA": keu["roa"],
        "Promised Dividend": pe.ekstrak_dividen(halaman)["dividen_rasio"],
        "Is Shareholders Lock": pe.ekstrak_lockup(halaman)["lockup"],
        "UW Tally": uw["uw_total"],
        "Overall UW Rep": pe.overall_uw_rep(uw["uw_nama"], uw["uw_porsi"], R["skor_uw"]),
        **{f"uop_pct_{k}": uop[f"uop_pct_{k}"] for k in pe.KATEGORI_UOP},
    }
    hasil["Market Activity"] = pe.market_activity(tgl, R["kalender"]) if tgl else None
    return {"fitur": hasil, "uw": {"nama": uw["uw_nama"], "porsi": uw["uw_porsi"]},
            "info": {"jumlah_halaman": len(halaman), "nama_berkas": nama_berkas,
                     "risiko": {s: risiko[f"risk_{s}"] for s in "ABCD"},
                     "risk_ditemukan": risiko["risk_ditemukan"]}}


def fitur_numerik_nb(nilai: dict) -> pd.DataFrame:
    """Fitur skenario Terstruktur (30 kolom, mengikuti notebook penelitian) untuk satu emiten."""
    t = muat_transformer_nb()
    d = pd.DataFrame([nilai])
    num = d.reindex(columns=t["num_cols"]).apply(pd.to_numeric, errors="coerce")
    num = pd.DataFrame(t["scaler"].transform(t["imputer"].transform(num)), columns=t["num_cols"])    # median data latih
    kat = pd.DataFrame(t["ohe"].transform(d[t["cat_cols"]].fillna("UNKNOWN")), columns=t["ohe_cols"])
    return pd.concat([num, kat, d[t["bin_cols"]].astype(float).reset_index(drop=True)], axis=1)


def baris_fitur(nilai: dict, kolom: dict) -> pd.DataFrame:
    return fitur_numerik_nb(nilai)[kolom["num"]]


def hitung(form: dict, pdf: tuple | None) -> dict:
    R = muat_ringan()
    MODEL, KOLOM = muat_model()
    trf = R["trf"]
    h = HORIZON[form["jangka"]]

    fitur = {k: None for k in trf["numeric_cols"]}
    kunci = {k: None for k in trf["numeric_cols"]}       # asal tiap nilai
    lock = 0.0
    ek = None
    if pdf is not None:
        ek = ekstrak(*pdf)
        for k, v in ek["fitur"].items():
            if k in fitur and v is not None:
                fitur[k], kunci[k] = v, "prospektus"
        lock = float(bool(ek["fitur"].get("Is Shareholders Lock")))
    if "lock" in form:
        lock = float(form["lock"])
    for k, v in form["angka"].items():
        if v is None:
            continue
        if kunci.get(k) == "prospektus" and fitur[k] is not None and np.isclose(float(v), float(fitur[k])):
            continue                                       # tidak diubah pengguna: tetap bersumber prospektus
        fitur[k], kunci[k] = v, "diisi pengguna"            # isian pengguna menimpa ekstraksi
    fitur["Sector"], fitur["Listing Board"], fitur["Is Shareholders Lock"] = form["sektor"], form["papan"], lock

    dipakai = list(muat_transformer_nb()["num_cols"])
    terisi = [k for k in dipakai if fitur[k] is not None]

    X = baris_fitur(fitur, KOLOM)
    nama = urut_model(h, "num")[0]                       # selalu model terbaik (CV AUC tertinggi) untuk jangka waktu ini
    model = MODEL[(h, "num", nama)]["model"]
    p = float(model.predict_proba(X)[0, 1])
    return {"p": p, "model": nama, "ticker": form.get("ticker", ""), "h": h, "jangka": form["jangka"],
            "X": X, "fitur": fitur, "asal": kunci, "terisi": len(terisi), "total": len(dipakai),
            "kinerja": kinerja_model(h, "num", nama), "info": ek["info"] if ek else None}


def laporan_html(h: dict) -> str:
    ok = h["p"] >= 0.5
    baris = "".join(f"<tr><td>{html.escape(NAMA_FITUR.get(k, k))}</td><td>{'' if v is None else html.escape(f'{v:,.4g}')}</td>"
                    f"<td>{html.escape(h['asal'].get(k) or 'median data latih')}</td></tr>"
                    for k, v in h["fitur"].items() if k in NAMA_FITUR)
    return f"""<!doctype html><html lang="id"><meta charset="utf-8"><title>Laporan prediksi IPO</title>
<style>body{{font-family:Arial,sans-serif;max-width:760px;margin:2rem auto;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:6px 10px;text-align:left}}
.b{{font-size:1.6rem;font-weight:700;color:{'#2e6b2e' if ok else '#9a3a30'}}}</style>
<h1>Laporan Prediksi Kinerja Saham IPO</h1><p>Dibuat {date.today():%d-%m-%Y}</p>
<p class="b">{'OUTPERFORM' if ok else 'UNDERPERFORM'} &mdash; peluang mengungguli IHSG {h['p']:.1%}</p>
<p>Kode saham: <b>{html.escape(h.get('ticker', '') or '-')}</b> &middot; Horizon: {h['h']} hari ({html.escape(h['jangka'])}) &middot;
Model: {html.escape(h['model'])}<br>
Kinerja model pada penelitian: akurasi uji {h['kinerja']['Accuracy']:.0%}, ROC-AUC validasi silang {h['kinerja']['CV AUC']:.2f}.<br>
Fitur terisi nilai nyata: {h['terisi']} dari {h['total']} (sisanya median data latih).</p>
<h2>Nilai fitur</h2><table><tr><th>Variabel</th><th>Nilai</th><th>Sumber</th></tr>{baris}</table>
<p><i>Keluaran penelitian akademik, bukan rekomendasi investasi.</i></p></html>"""


def cocokkan_uw(nama: list[str], tabel: dict) -> list[str]:
    """Samakan nama penjamin hasil ekstraksi dengan nama pada tabel skor (mis. tanpa 'Indonesia')."""
    import difflib
    hasil = []
    for n in nama:
        n = n.strip().lower()
        cocok = n if n in tabel else (difflib.get_close_matches(n, list(tabel), n=1, cutoff=0.8) or [n])[0]
        if cocok not in hasil:
            hasil.append(cocok)
    return hasil


def format_nilai(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    v = float(v)
    return f"{v:,.0f}" if abs(v) >= 1e5 else f"{v:.4g}"


def skala_uw(R) -> tuple[float, float]:
    """Rentang skor penjamin pada skor_underwriter.csv (untuk konversi skala 0-10 <-> 0-1)."""
    skor = list(R["skor_uw"].values()) if isinstance(R["skor_uw"], dict) else []
    return (min(skor), max(skor)) if skor else (0.0, 10.0)


KUNCI_FORM = ("pdf", "pdf_id", "_ekinfo", "_ekdata", "_prefill_uw", "form", "_draft", "hasil",
              "in_ticker", "in_uw_nama", "uw_porsi_map", "in_sektor", "in_papan", "in_jangka")


def _gulir_atas() -> None:
    """Gulung halaman ke paling atas (dipanggil sekali setelah pindah layar, supaya tidak muncul di tengah atau bawah)."""
    skrip = ("<script>const gulir=()=>{const d=window.parent.document;"
             "const m=d.querySelector('[data-testid=\"stMain\"]')||d.querySelector('section.main');"
             "if(m){m.scrollTo({top:0});}window.parent.scrollTo(0,0);};gulir();setTimeout(gulir,150);"
             f"/*{time.time()}*/</script>")
    try:
        components.html(skrip, height=0)
    except Exception:                                       # gagal menggulir tidak boleh merusak halaman
        pass


def pindah_layar(tujuan: str) -> None:
    st.session_state["halaman"] = tujuan
    st.session_state["_gulir"] = True
    st.rerun()


def prediksi_baru() -> None:
    """Kosongkan semua isian (file, kode saham, tabel data, penjamin, sektor, papan, jangka waktu) lalu kembali ke form kosong."""
    for k in list(st.session_state.keys()):
        if k in KUNCI_FORM or k.startswith(("fund_", "lock_", "uw_porsi_")):
            st.session_state.pop(k, None)
    pindah_layar("form")


def layar_form():
    header("Prediksi", mono=True)
    R = muat_ringan()
    trf = R["trf"]
    # Isian terakhir (draf) ikut dibaca supaya form tidak kosong lagi setelah pengguna membuka menu lain.
    simpan = {**st.session_state.get("form", {}), **st.session_state.get("_draft", {})}

    # Nilai penjamin hasil ekstraksi dipasang SEBELUM widget dibuat (Streamlit tidak mengizinkan
    # mengubah state widget setelah widget itu tampil pada run yang sama).
    pend_uw = st.session_state.pop("_prefill_uw", None)
    if pend_uw is not None:
        st.session_state["in_uw_nama"] = pend_uw["nama"]
        st.session_state["uw_porsi_map"] = pend_uw["porsi"]
    elif "in_uw_nama" not in st.session_state:
        st.session_state["in_uw_nama"] = simpan.get("uw_nama", [])
        st.session_state["uw_porsi_map"] = simpan.get("uw_porsi", {})
    if "in_ticker" not in st.session_state:
        st.session_state["in_ticker"] = simpan.get("ticker", "")
    # Sektor, papan, dan jangka waktu: nilai awal dipasang lewat session_state, bukan lewat index yang berubah tiap run.
    # (index yang berubah membuat Streamlit menganggapnya widget baru sehingga setiap klik kedua hilang.)
    sektor_opsi = list(trf["ohe"].categories_[1])
    papan_opsi = list(trf["ohe"].categories_[0])
    jangka_opsi = list(HORIZON)
    for kunci, opsi, kini in (("in_sektor", sektor_opsi, simpan.get("sektor")), ("in_papan", papan_opsi, simpan.get("papan")),
                              ("in_jangka", jangka_opsi, simpan.get("jangka"))):
        if kunci not in st.session_state:
            st.session_state[kunci] = kini if kini in opsi else None

    # ---- 1. Upload prospektus (dulu); data lain terisi darinya ----
    st.markdown("### 1. Upload prospektus")
    pdf_lama = st.session_state.get("pdf")
    berkas = st.file_uploader("Prospektus (PDF)", type="pdf",
                              help="Setelah diunggah, seluruh data di bawah terisi otomatis dari prospektus. "
                                   f"Periksa dan koreksi bila perlu. Maks. {MAKS_MB}MB.")
    st.markdown(f'<div class="cap">Format: PDF, maks. {MAKS_MB}MB. Tanpa prospektus, data di bawah dapat diisi manual.</div>',
                unsafe_allow_html=True)
    ticker = st.text_input("Kode saham (ticker)", key="in_ticker", max_chars=4, placeholder="Contoh: BBCA",
                           help="Kode 4 huruf emiten yang prospektusnya Anda unggah. Hanya untuk label hasil prediksi; "
                                "tidak memengaruhi perhitungan.")
    st.markdown('<div class="cap">Contoh: BBCA, BBRI, TLKM, GOTO.</div>', unsafe_allow_html=True)

    if berkas is not None:
        pid_baru = (berkas.name, berkas.size)
        if st.session_state.get("pdf_id") != pid_baru:       # file baru -> ekstrak dan isi form
            if berkas.size > MAKS_MB * 1024 * 1024:
                st.error(f"Ukuran file melebihi {MAKS_MB}MB.")
            else:
                try:
                    with st.spinner("Membaca prospektus (bisa 1-2 menit untuk dokumen tebal)..."):
                        ek = ekstrak(berkas.getvalue(), berkas.name)
                except Exception as e:                       # PDF rusak / format tak dikenali
                    st.error(f"Prospektus tidak dapat dibaca ({type(e).__name__}). "
                             "Isi data di bawah secara manual.")
                else:
                    nama_uw = cocokkan_uw(ek["uw"]["nama"], R["skor_uw"])
                    porsi_uw = {}
                    for n_asli, p in zip(ek["uw"]["nama"], ek["uw"]["porsi"]):
                        porsi_uw.setdefault(cocokkan_uw([n_asli], R["skor_uw"])[0], p)
                    st.session_state.update({
                        "pdf": (berkas.getvalue(), berkas.name), "pdf_id": pid_baru,
                        "_prefill_uw": {"nama": nama_uw, "porsi": porsi_uw},
                        "_ekdata": {"fitur": ek["fitur"], "teks": ek["info"]["risiko"], "kunci": berkas.name,
                                    "risiko": {s: len(str(t).split()) if t else 0
                                               for s, t in ek["info"]["risiko"].items()}},
                        "_ekinfo": {"nama": berkas.name, "halaman": ek["info"]["jumlah_halaman"]}})
                    st.rerun()
    pdf_lama = st.session_state.get("pdf")
    info_ek = st.session_state.get("_ekinfo")
    ekdata = st.session_state.get("_ekdata") if pdf_lama else None
    pid = st.session_state.get("pdf_id") if pdf_lama else None
    if pdf_lama and info_ek:
        n_ok = sum(ekdata["fitur"].get(k) is not None for k, _, _ in FITUR_FORM) if ekdata else 0
        st.success(f"Terbaca {info_ek['halaman']} halaman dari **{html.escape(info_ek['nama'])}**: "
                   f"{n_ok} dari {len(FITUR_FORM)} baris data fundamental terisi otomatis. "
                   "Periksa dan koreksi nilai di tabel bila ada yang keliru.")
        if berkas is None and st.button("Hapus file prospektus", key="hapus_pdf"):
            for k in ("pdf", "pdf_id", "_ekinfo", "_ekdata"):
                st.session_state.pop(k, None)
            st.rerun()

    # ---- 2. Data fundamental: semua kolom, dapat diubah ----
    st.markdown("### 2. Data fundamental perusahaan")
    st.caption("Semua variabel fitur terstruktur. Klik sel pada kolom Nilai untuk mengubah; "
               "nilai yang Anda ubah menimpa hasil ekstraksi prospektus.")
    fund_simpan = simpan.get("fund") if simpan.get("pdf_id") == pid else None
    baris = []
    for kol, label, ket in FITUR_FORM:
        nilai_ek = ekdata["fitur"].get(kol) if ekdata else None
        nilai = fund_simpan.get(kol) if fund_simpan and kol in fund_simpan else nilai_ek
        status = ("terbaca" if nilai_ek is not None else "tidak terbaca") if ekdata else "isi manual"
        baris.append({"Variabel": label, "Nilai": None if nilai is None else float(nilai),
                      "Status": status, "Keterangan": ket})
    ed = st.data_editor(
        pd.DataFrame(baris), hide_index=True, width="stretch", num_rows="fixed",
        height=40 + 35 * len(baris), key=f"fund_{pid}", disabled=["Variabel", "Status", "Keterangan"],
        column_config={"Nilai": st.column_config.NumberColumn(format="%.6g")})
    fund = {kol: (None if pd.isna(v) else float(v)) for (kol, _, _), v in zip(FITUR_FORM, ed["Nilai"])}
    kunci_lock = f"lock_{pid}"
    if kunci_lock not in st.session_state:
        st.session_state[kunci_lock] = (bool(simpan["lock"]) if "lock" in simpan and simpan.get("pdf_id") == pid
                                        else bool(ekdata["fitur"].get("Is Shareholders Lock")) if ekdata else False)
    lock = st.checkbox("Ada lock-up pemegang saham", key=kunci_lock)

    # ---- Penjamin emisi: skor reputasi dihitung otomatis dari nama dan porsi ----
    tabel_uw = R["skor_uw"]
    uw_nama = st.multiselect(
        "Penjamin emisi (underwriter)", sorted(tabel_uw, key=lambda n: -tabel_uw[n]), key="in_uw_nama",
        accept_new_options=True, placeholder="Pilih atau ketik nama penjamin...",
        help="Boleh lebih dari satu. Skor reputasi dihitung otomatis dari tabel data/skor_underwriter.csv. "
             "Penjamin yang tidak ada di tabel diberi skor median.")
    uw_skala, uw_porsi_skrg = None, {}
    if uw_nama:
        peta_porsi = st.session_state.get("uw_porsi_map", {})
        sama = round(100 / len(uw_nama), 2)
        lengkap = all(peta_porsi.get(n) is not None for n in uw_nama)   # porsi terbaca untuk semua penjamin
        awal = pd.DataFrame({
            "Penjamin": uw_nama,
            "Skor": [tabel_uw.get(n.strip().lower()) for n in uw_nama],
            "Porsi (%)": [peta_porsi[n] for n in uw_nama] if lengkap else [sama] * len(uw_nama)})
        ed_uw = st.data_editor(
            awal, hide_index=True, width="stretch", num_rows="fixed", key=f"uw_porsi_{abs(hash(tuple(uw_nama)))}",
            column_config={"Penjamin": st.column_config.TextColumn(disabled=True),
                           "Skor": st.column_config.NumberColumn(disabled=True, format="%.2f",
                                                                 help="Kosong = tidak ada di tabel (dipakai median)"),
                           "Porsi (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, format="%.2f")})
        porsi = [None if pd.isna(p) else float(p) for p in ed_uw["Porsi (%)"]]
        uw_porsi_skrg = dict(zip(ed_uw["Penjamin"], porsi))
        uw_skala = pe.overall_uw_rep(list(ed_uw["Penjamin"]), porsi, tabel_uw)
        lo_t, hi_t = skala_uw(R)
        if uw_skala is not None:
            st.markdown(f"Skor reputasi gabungan: **{lo_t + uw_skala * (hi_t - lo_t):.2f}** "
                        f"(skala {lo_t:.1f}-{hi_t:.1f}) · {len(uw_nama)} penjamin")
        st.caption("Lebih dari satu penjamin: skor gabungan = rata-rata skor yang ditimbang porsi penjaminan. "
                   "Jika semua porsi 0, dipakai rata-rata biasa.")

    k_sektor, k_papan = st.columns(2)
    with k_sektor:
        sektor = st.selectbox("Sektor industri", sektor_opsi, index=None, key="in_sektor", placeholder="Pilih sektor...")
    with k_papan:
        papan = st.selectbox("Papan pencatatan", papan_opsi, index=None, key="in_papan", placeholder="Pilih papan...",
                             help="Papan tempat saham dicatatkan di BEI. Tidak dibaca otomatis dari prospektus, jadi pilih sendiri; "
                                  "papan memengaruhi hasil prediksi.")
    jangka = st.selectbox("Jangka Waktu", jangka_opsi, index=None, key="in_jangka", placeholder="Pilih jangka waktu...",
                          help="Jarak waktu setelah listing yang dipakai untuk membandingkan saham dengan IHSG.")

    st.session_state["_draft"] = {"pdf_id": pid, "fund": fund, "lock": lock, "uw_nama": uw_nama, "uw_porsi": uw_porsi_skrg,
                                 "sektor": sektor, "jangka": jangka, "papan": papan, "ticker": ticker}
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    if st.button("Jalankan prediksi →", key="jalan", width="stretch"):
        pdf = (berkas.getvalue(), berkas.name) if berkas is not None else pdf_lama
        terisi = sum(v is not None for v in fund.values()) + (uw_skala is not None)
        kode = ticker.strip().upper()
        if not re.fullmatch(r"[A-Z]{4}", kode):
            st.error("Isi kode saham 4 huruf terlebih dahulu, contoh: BBCA.")
        elif sektor is None:
            st.error("Pilih sektor industri terlebih dahulu.")
        elif papan is None:
            st.error("Pilih papan pencatatan terlebih dahulu.")
        elif jangka is None:
            st.error("Pilih jangka waktu terlebih dahulu.")
        elif pdf is None and terisi < 3:
            st.error("Isi minimal 3 baris data fundamental atau upload prospektus.")
        elif pdf is not None and len(pdf[0]) > MAKS_MB * 1024 * 1024:
            st.error(f"Ukuran file melebihi {MAKS_MB}MB.")
        else:
            angka = {**{k: v for k, v in fund.items() if v is not None},
                     "UW Tally": len(uw_nama) if uw_nama else None, "Overall UW Rep": uw_skala}
            form = {"angka": angka, "fund": fund, "pdf_id": pid, "lock": lock, "sektor": sektor, "jangka": jangka,
                    "papan": papan, "uw_nama": uw_nama, "uw_porsi": uw_porsi_skrg, "ticker": kode}
            st.session_state["form"] = {**form}
            st.session_state["pdf"] = pdf
            with st.spinner("Membaca prospektus dan menghitung prediksi..." if pdf else "Menghitung prediksi..."):
                st.session_state["hasil"] = hitung(form, pdf)
            pindah_layar("hasil")
    if st.session_state.pop("_gulir", False):
        _gulir_atas()


@st.cache_data(show_spinner=False)
def data_historis(mtime: float) -> pd.DataFrame:
    kolom = ["Ticker Code", "Sector"] + [f"{k}_{h}" for h in HORIZON.values() for k in ("log_excess_return", "label")]
    return pd.read_parquet(FILE_ASLI, columns=kolom)


# Rentang sumbu dan lebar kelompok grafik per horizon: H+1 bergerak sempit (batas naik-turun harian), horizon lain lebih lebar.
BATAS_GRAFIK = {"1": ((-100, 100), 5), "30": ((-100, 300), 20), "90": ((-100, 300), 20), "180": ((-100, 300), 20)}


def grafik_historis(hasil: dict) -> None:
    """Sebaran return relatif terhadap IHSG pada IPO historis, dibandingkan dengan peluang prediksi model."""
    import altair as alt
    h, p = hasil["h"], hasil["p"]
    if not FILE_ASLI.exists():
        return
    d = data_historis(FILE_ASLI.stat().st_mtime).copy()
    d["rel"] = (np.exp(d[f"log_excess_return_{h}"]) - 1) * 100          # % lebih tinggi/rendah dari IHSG
    d["Hasil"] = np.where(d["rel"] > 0, "Outperform", "Underperform")
    base = float(d[f"label_{h}"].mean())
    sektor = st.session_state.get("form", {}).get("sektor")
    ds = d[d["Sector"] == sektor] if sektor else d.iloc[0:0]

    st.markdown(f'<div class="fi-title">Konteks historis: {len(d)} IPO BEI (H+{h})</div>', unsafe_allow_html=True)
    k1, k2, k3 = st.columns(3)
    k1.metric(f"Mengungguli IHSG (semua IPO)", f"{base:.0%}")
    if len(ds) >= 5:
        k2.metric(f"Sektor {sektor} (n = {len(ds)})", f"{float(ds[f'label_{h}'].mean()):.0%}")
    else:
        k2.metric("Sektor yang sama", "n < 5")
    k3.metric("Prediksi model untuk emiten ini", f"{p:.0%}")

    batas, langkah = BATAS_GRAFIK.get(h, ((-100, 300), 20))
    dd = d[(d["rel"] >= batas[0]) & (d["rel"] <= batas[1])]
    grafik = (alt.Chart(dd).mark_bar().encode(
        x=alt.X("rel:Q", bin=alt.Bin(step=langkah, extent=list(batas)), title="Return relatif terhadap IHSG (%)"),
        y=alt.Y("count()", title="Jumlah emiten"),
        color=alt.Color("Hasil:N", scale=alt.Scale(domain=["Underperform", "Outperform"],
                                                    range=["#e9a39b", "#b6dcae"]), legend=alt.Legend(orient="top")),
        tooltip=["count()"]).properties(height=240))
    garis = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="white", strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart(grafik + garis, width="stretch")
    luar = len(d) - len(dd)
    st.caption(f"Garis putus-putus = kinerja sama dengan IHSG. {luar} emiten di luar rentang {batas[0]}% sampai "
               f"{batas[1]}% tidak ditampilkan. Ini gambaran hasil IPO historis; "
               "peluang model di atas adalah probabilitas mengungguli IHSG, bukan perkiraan besar keuntungan.")
    interpretasi_historis(d, h, p, sektor, ds)


def interpretasi_historis(d: pd.DataFrame, h: str, p: float, sektor: str | None, ds: pd.DataFrame) -> None:
    """Penjelasan untuk pembaca: arti grafik, dan insight yang bisa diambil (angka dihitung dari data)."""
    base = float(d[f"label_{h}"].mean())
    bulan = JANGKA_TEKS[h]
    rel = d["rel"]
    median_rel = float(rel.median())
    besar_naik = float((rel > 100).mean())     # unggul lebih dari 100% di atas IHSG
    besar_turun = float((rel < -50).mean())    # tertinggal lebih dari 50% di bawah IHSG
    selisih = p - base

    if abs(selisih) < 0.05:
        posisi = (f"Prediksi model untuk emiten ini ({persen(p)}) **dekat dengan rata-rata IPO** ({persen(base)}). "
                  "Artinya, dari data prospektusnya model tidak melihat tanda yang jelas lebih baik maupun lebih buruk "
                  "dibanding IPO pada umumnya.")
    elif selisih > 0:
        posisi = (f"Prediksi model untuk emiten ini ({persen(p)}) **di atas rata-rata IPO** ({persen(base)}), sekitar "
                  f"{fmt_angka(p / base, 1)} kali lipat. Artinya, karakteristik prospektus emiten ini lebih mirip IPO "
                  "yang dulu berhasil mengungguli IHSG daripada yang tertinggal.")
    else:
        posisi = (f"Prediksi model untuk emiten ini ({persen(p)}) **di bawah rata-rata IPO** ({persen(base)}). "
                  "Artinya, karakteristik prospektus emiten ini lebih mirip IPO yang dulu tertinggal dari IHSG.")

    if base < 0.5:
        mayoritas = (f"**Kebanyakan IPO tertinggal dari IHSG.** Hanya {persen(base)} dari {len(d)} IPO yang mengungguli IHSG "
                     f"dalam {bulan}. Tanpa analisis tambahan, peluang awal sebuah IPO justru di bawah separuh.")
    else:
        mayoritas = (f"**Sebagian besar IPO mengungguli IHSG.** {persen(base)} dari {len(d)} IPO berhasil unggul dalam "
                     f"{bulan}, tetapi sisanya tetap tertinggal.")

    sektor_txt = ""
    if sektor and len(ds) >= 5:
        bs = float(ds[f"label_{h}"].mean())
        sektor_txt = (f"- **Pembanding sektor.** Pada sektor {sektor} ({len(ds)} emiten), {persen(bs)} IPO mengungguli IHSG. "
                      + ("Jumlah emitennya sedikit, jadi angka ini mudah berubah dan jangan dianggap pasti. " if len(ds) < 20 else "")
                      + "\n")

    with st.container(border=True):
        st.markdown(
            "**Cara membaca grafik ini**\n\n"
            f"Grafik menunjukkan hasil {len(d)} IPO di BEI, diukur {bulan} setelah listing: seberapa jauh kenaikan "
            "harga sahamnya lebih tinggi (kanan) atau lebih rendah (kiri) dibanding IHSG. Batang **merah** adalah IPO yang "
            "tertinggal dari IHSG, batang **hijau** yang mengungguli. Semakin tinggi batangnya, semakin banyak emiten "
            "dengan hasil seperti itu. Garis putus-putus adalah titik impas: kinerjanya sama dengan IHSG.\n\n"
            "**Insight yang bisa diambil**\n\n"
            f"- {mayoritas}\n"
            f"- **Hasilnya sangat beragam.** Selisih terhadap IHSG ada di kisaran dari tertinggal tajam sampai unggul jauh. "
            f"Sekitar {persen(besar_naik)} IPO unggul lebih dari 100% di atas IHSG, sedangkan {persen(besar_turun)} "
            f"tertinggal lebih dari 50% di bawahnya. Nilai tengahnya {median_rel:+.0f}% terhadap IHSG.\n"
            + sektor_txt +
            f"- **Posisi emiten ini.** {posisi}\n\n"
            "**Yang perlu diingat**\n\n"
            f"Peluang model bukan jaminan dan bukan besarnya keuntungan: {persen(p)} berarti model menaksir peluang unggul, "
            f"bukan perkiraan imbal hasil {persen(p)}. Peluang tinggi tetap bisa berakhir tertinggal, dan sebaliknya. "
            "Grafik ini gambaran masa lalu, bukan rekomendasi investasi.")


def layar_hasil():
    header("Hasil prediksi", mono=True)
    hasil = st.session_state.get("hasil")
    if not hasil or "galat" in hasil:
        st.error(hasil["galat"] if hasil else "Belum ada hasil prediksi.")
        if st.button("← Kembali ke form", width="stretch"):
            st.session_state["halaman"] = "form"
            st.rerun()
        return

    panel_analisis(hasil)

    ok = hasil["p"] >= 0.5
    bulan = JANGKA_TEKS[hasil["h"]]
    st.markdown(f"""
<div class="res-grid">
  <div class="res-main {'ok' if ok else 'no'}"><div class="lbl">PREDIKSI</div>
    <div class="big">{'OUTPERFORM' if ok else 'UNDERPERFORM'}</div>
    <div class="sub">Saham {html.escape(hasil.get('ticker', ''))} diprediksi {'mengungguli' if ok else 'tertinggal dari'} IHSG dalam {bulan}</div></div>
  <div class="res-stat wide"><div class="lbl">Kode saham</div><div class="val">{html.escape(hasil.get('ticker', '') or '-')}</div></div>
  <div class="res-stat"><div class="lbl">Probabilitas</div><div class="val {'g' if ok else 'r'}">{hasil['p']:.1%}</div></div>
  <div class="res-stat"><div class="lbl">Horizon</div><div class="val">{hasil['h']} hari</div></div>
</div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    grafik_historis(hasil)
    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    panel_pembanding(hasil)
    st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("↻ Prediksi ulang", key="ulang", width="stretch"):
            pindah_layar("form")
        st.caption("Lihat hasil analisis prospektus yang sama dengan jangka waktu yang berbeda.")
    with b2:
        if st.button("＋ Prediksi prospektus baru", key="baru", width="stretch"):
            prediksi_baru()
        st.caption("Mulai dari awal dengan prospektus lain; semua isian dikosongkan.")
    with b3:
        st.download_button("⤓ Download laporan", data=laporan_html(hasil).encode("utf-8"),
                           file_name="laporan_prediksi_ipo.html", mime="text/html", width="stretch")
        st.caption("Simpan hasil ini sebagai berkas HTML.")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    if hasil["terisi"] < hasil["total"] / 2:
        st.warning(f"Hanya {hasil['terisi']} dari {hasil['total']} fitur model terisi nilai nyata; sisanya memakai "
                   "median data latih. Upload prospektus agar prediksi lebih informatif.")
    if st.session_state.pop("_gulir", False):
        _gulir_atas()


def halaman() -> None:
    """Pintu masuk menu Prediksi. Tahap terakhir (form atau hasil) diingat selama sesi."""
    {"hasil": layar_hasil}.get(st.session_state.get("halaman"), layar_form)()
