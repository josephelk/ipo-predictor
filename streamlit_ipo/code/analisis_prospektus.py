"""Panel Analisis Prospektus: ringkasan prospektus yang tampil di atas hasil prediksi.

Isi: emiten, IPO Overview, lalu empat kategori (kepemilikan, penggunaan dana, finansial, faktor risiko).
Semua angka berasal dari ekstraksi PDF dan/atau isian pengguna (hasil["fitur"]); bagian yang tidak terbaca
ditulis apa adanya, tidak diisi tebakan.
"""
from __future__ import annotations

import html
import re

import streamlit as st

from umum import muat_transformer_nb

WARNA = ["#f0b429", "#6ea8ff", "#b6dcae", "#e9a39b", "#9b9b9b"]
NAMA_UOP = {"ekspansi": "Ekspansi", "modal_kerja": "Modal kerja", "bayar_utang": "Bayar utang",
            "akuisisi": "Akuisisi", "capex": "Belanja modal"}
NAMA_RISIKO = [("A", "Utama"), ("B", "Usaha"), ("C", "Umum"), ("D", "Investor")]
KOSONG = "-"


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x                       # NaN dianggap tidak ada


def _id(x: float, d: int = 1) -> str:
    """Angka berformat Indonesia (koma desimal, titik ribuan); ',0' di belakang dibuang."""
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s[:-2] if d and s.endswith(",0") else s


def _ringkas(x: float, d: int) -> str:
    """Seperti _id, tetapi semua nol di belakang koma dibuang (600,00 menjadi 600)."""
    s = _id(x, d)
    return s.rstrip("0").rstrip(",") if "," in s else s


def _rp(v) -> str:
    v = _num(v)
    if v is None:
        return KOSONG
    for batas, satuan in ((1e12, "triliun"), (1e9, "miliar"), (1e6, "juta")):
        if abs(v) >= batas:
            return f"Rp {_ringkas(v / batas, 2)} {satuan}"
    return f"Rp {_id(v, 0)}"


def _lembar(v) -> str:
    v = _num(v)
    if v is None:
        return ""
    for batas, satuan in ((1e9, "miliar"), (1e6, "juta")):
        if abs(v) >= batas:
            return f"{_ringkas(v / batas, 2)} {satuan} lembar"
    return f"{_id(v, 0)} lembar"


def _item(label: str, nilai: str, sub: str = "") -> str:
    s = f'<div class="ap-s">{html.escape(sub)}</div>' if sub else ""
    return f'<div><div class="ap-k">{html.escape(label)}</div><div class="ap-v">{html.escape(nilai)}</div>{s}</div>'


def _legenda(baris: list[tuple[str, str]]) -> str:
    return '<div class="ap-leg">' + "".join(
        f'<div><span class="ap-d" style="background:{c}"></span>{html.escape(t)}</div>' for c, t in baris) + "</div>"


def _kartu(judul: str, isi: str) -> str:
    return f'<div class="ap-card"><div class="lbl">{judul}</div>{isi}</div>'


def _kosong(teks: str) -> str:
    return f'<div class="ap-note">{html.escape(teks)}</div>'


def _kepemilikan(f: dict) -> str:
    ret, pub = _num(f.get("Owner Retention")), _num(f.get("Share offered"))
    if ret is None and pub is None:
        return _kartu("KEPEMILIKAN", _kosong("Porsi saham yang ditawarkan tidak terbaca dari PDF."))
    lama = ret if ret is not None else 1 - pub
    publik = pub if pub is not None else 1 - ret
    irisan = [("Pemegang saham lama", lama, WARNA[0]), ("Publik (IPO)", publik, WARNA[1])]
    sisa = 1 - lama - publik
    if sisa > 0.03:
        irisan.append(("Lainnya", sisa, WARNA[4]))
    total = sum(p for _, p, _ in irisan)
    awal, stop = 0.0, []
    for _, p, c in irisan:
        akhir = awal + p / total * 100
        stop.append(f"{c} {awal:.2f}% {akhir:.2f}%")
        awal = akhir
    donut = f'<div class="ap-donut" style="background:conic-gradient({",".join(stop)})"><i></i></div>'
    leg = _legenda([(c, f"{n} {_id(p / total * 100, 1)}%") for n, p, c in irisan])
    jml = _num(f.get("Number of Shares Offered"))
    catatan = f"Saham ditawarkan: {_lembar(jml)}." if jml else ""
    return _kartu("KEPEMILIKAN SETELAH IPO", f'<div class="ap-row">{donut}{leg}</div>' + (_kosong(catatan) if catatan else ""))


def _dana(f: dict) -> str:
    nilai = {k: _num(f.get(f"uop_pct_{k}")) or 0.0 for k in NAMA_UOP}
    total = sum(v for v in nilai.values() if v > 0)
    if total <= 0:
        return _kartu("PENGGUNAAN DANA", _kosong("Rencana penggunaan dana tidak terbaca dari PDF."))
    dana = _num(f.get("IPO Offer Size (represented in Rupiah)"))
    urut = sorted(((k, v) for k, v in nilai.items() if v > 0), key=lambda x: -x[1])
    seg, leg = [], []
    for i, (k, v) in enumerate(urut):
        porsi = v / total
        c = WARNA[i % len(WARNA)]
        seg.append(f'<div style="width:{porsi * 100:.2f}%;background:{c}"></div>')
        rp = f" · {_rp(dana * porsi)}" if dana else ""
        leg.append((c, f"{NAMA_UOP[k]} {_id(porsi * 100, 0)}%{rp}"))
    return _kartu("PENGGUNAAN DANA", f'<div class="ap-bar">{"".join(seg)}</div><div style="margin-top:.9rem">{_legenda(leg)}</div>')


def _finansial(f: dict) -> str:
    t = muat_transformer_nb()
    med = dict(zip(t["num_cols"], t["imputer"].statistics_))
    der, roa = _num(f.get("Debt (Liability) To Equity")), _num(f.get("ROA"))
    md, mr = _num(med.get("Debt (Liability) To Equity")), _num(med.get("ROA"))
    if der is None and roa is None:
        return _kartu("FINANSIAL", _kosong("DER dan ROA tidak terbaca dari PDF."))
    a = _item("Debt to Equity", f"{_id(der, 2)}x" if der is not None else KOSONG,
              f"median IPO historis {_id(md, 2)}x" if md is not None else "")
    b = _item("ROA", f"{_id(roa * 100, 1)}%" if roa is not None else KOSONG,
              f"median IPO historis {_id(mr * 100, 1)}%" if mr is not None else "")
    kalimat = []
    if der is not None and md is not None:
        kalimat.append("rasio utang " + ("lebih rendah" if der < md else "lebih tinggi" if der > md else "sama"))
    if roa is not None and mr is not None:
        kalimat.append("ROA " + ("lebih tinggi" if roa > mr else "lebih rendah" if roa < mr else "sama"))
    ket = _kosong((lambda k: k[0].upper() + k[1:])(" dan ".join(kalimat)) + " dari median IPO historis.") if kalimat else ""
    return _kartu("FINANSIAL", f'<div class="ap-fin">{a}{b}</div>{ket}')


def _kutipan(teks: str, n: int = 230) -> str:
    t = re.sub(r"\s+", " ", teks).strip()
    if len(t) <= n:
        return t
    return t[:n].rsplit(" ", 1)[0] + " …"


def _risiko(info: dict | None) -> str:
    if info is None:
        return _kartu("FAKTOR RISIKO", _kosong("Unggah prospektus untuk melihat analisis faktor risiko."))
    ris = info.get("risiko") or {}
    panjang = {k: len(re.sub(r"\s+", " ", ris[k]).strip()) for k, _ in NAMA_RISIKO if ris.get(k)}
    total = sum(panjang.values())
    if not info.get("risk_ditemukan") or total == 0:
        return _kartu("FAKTOR RISIKO", _kosong("Bab Faktor Risiko tidak ditemukan di PDF."))
    baris = ""
    for i, (k, nama) in enumerate(NAMA_RISIKO):
        pct = panjang.get(k, 0) / total * 100
        c = WARNA[0] if pct == max(p / total * 100 for p in panjang.values()) else WARNA[1]
        baris += (f'<div class="ap-pb"><span>{nama}</span><div class="tk"><b style="width:{pct:.1f}%;background:{c}"></b></div>'
                  f'<span style="text-align:right">{_id(pct, 0)}%</span></div>')
    k0 = next((k for k, _ in NAMA_RISIKO if ris.get(k)), None)
    nama0 = dict(NAMA_RISIKO)[k0]
    kutip = (f'<div class="ap-q"><b>Risiko {nama0.lower()}, kutipan awal:</b> {html.escape(_kutipan(ris[k0]))}</div>')
    return _kartu("FAKTOR RISIKO", f'<div class="ap-s" style="margin-top:.6rem">Porsi teks bab Faktor Risiko per kategori</div>{baris}{kutip}')


def panel_analisis(hasil: dict) -> None:
    f = hasil.get("fitur") or {}
    info = hasil.get("info")
    ticker = hasil.get("ticker") or KOSONG
    sektor, papan = f.get("Sector") or KOSONG, f.get("Listing Board") or KOSONG
    sumber = (f"Berkas: {info['nama_berkas']} · {info['jumlah_halaman']} halaman" if info
              else "Data diisi manual, tanpa prospektus")
    harga, porsi, kunci = _num(f.get("Offer Price")), _num(f.get("Share offered")), _num(f.get("Is Shareholders Lock"))
    uw = _num(f.get("Overall UW Rep"))
    ov = (_item("Harga penawaran", f"Rp {_id(harga, 0)}" if harga else KOSONG)
          + _item("Saham ditawarkan", f"{_id(porsi * 100, 1)}%" if porsi is not None else KOSONG, _lembar(f.get("Number of Shares Offered")))
          + _item("Dana IPO", _rp(f.get("IPO Offer Size (represented in Rupiah)")))
          + _item("Reputasi penjamin", _id(uw, 2) if uw is not None else KOSONG)
          + _item("Lock-up pemegang saham", KOSONG if kunci is None else "Ya" if kunci >= 0.5 else "Tidak"))
    kepala = (f'<div class="ap-head"><div><div class="lbl">ANALISIS PROSPEKTUS</div><div class="ap-nama">{html.escape(str(ticker))}</div>'
              f'<div class="ap-sub">{html.escape(str(sektor))} · Papan {html.escape(str(papan))}</div></div>'
              f'<div class="ap-src">{html.escape(sumber)}</div></div>')
    grid = f'<div class="ap-grid">{_kepemilikan(f)}{_dana(f)}{_finansial(f)}{_risiko(info)}</div>'
    cat = '<div class="cap" style="margin-top:.7rem">Angka berasal dari PDF yang diunggah dan/atau isian Anda; periksa dengan dokumen asli.</div>'
    overview = _kartu("IPO OVERVIEW", '<div class="ap-ov">' + ov + "</div>")
    st.markdown('<div class="ap">' + kepala + overview + grid + cat + "</div>", unsafe_allow_html=True)
