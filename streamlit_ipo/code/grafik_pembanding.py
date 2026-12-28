"""Grafik pembanding historis di halaman hasil prediksi.

Tiga grafik dalam satu panel bertab, semuanya dihitung dari 249 IPO di dataset_final.parquet:
  1. Angka dasar per sektor            : persen IPO per sektor yang mengungguli IHSG
  2. Angka dasar per papan pencatatan  : sama, per papan, plus penjelasan tiap papan dan contoh emitennya
  3. Hasil IPO di sektor emiten ini    : dot plot, satu titik = satu IPO

Semua grafik memakai jangka waktu yang dipilih di form prediksi (hasil["h"]) dan menyorot sektor dan papan
emiten yang diprediksi. Tiap grafik disertai penjelasan cara membacanya. Angka dihitung dari data, bukan ditulis tangan.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from umum import FILE_ASLI, HORIZON, JANGKA_TEKS, persen

UKURAN = "IPO Offer Size (represented in Rupiah)"
MIN_N = 5                                                  # kelompok dengan emiten kurang dari ini tidak ditampilkan
BATAS = {"1": (-100, 100), "30": (-100, 300), "90": (-100, 300), "180": (-100, 300)}   # sama dengan histogram konteks historis

# Ringkasan syarat papan (Peraturan BEI Nomor I-A dan POJK 53/POJK.04/2017). Angka dapat berubah; lihat catatan di layar.
PAPAN = {
    "Akselerasi": "Papan untuk perusahaan beraset skala kecil (total aset kurang dari Rp50 miliar) atau menengah "
                  "(Rp50 miliar sampai Rp250 miliar) yang belum memenuhi syarat Papan Pengembangan. Syaratnya paling longgar; "
                  "perusahaan yang masih merugi pun boleh mencatatkan saham.",
    "Pengembangan": "Papan untuk perusahaan skala menengah yang diharapkan berkembang, atau yang belum memenuhi syarat "
                    "Papan Utama (misalnya belum membukukan laba). Syarat awalnya antara lain aktiva berwujud bersih minimal "
                    "Rp5 miliar dan pengalaman operasional minimal 12 bulan.",
    "Utama": "Papan untuk perusahaan besar dengan rekam jejak panjang. Syarat awalnya antara lain pengalaman operasional "
             "minimal 36 bulan dan aktiva berwujud bersih minimal Rp100 miliar (atau memenuhi alternatif ukuran keuangan "
             "lain yang diatur BEI).",
    "Ekonomi Baru": "Papan yang setara Papan Utama, untuk perusahaan berbasis teknologi dengan pertumbuhan tinggi "
                    "(diluncurkan BEI pada Desember 2022).",
}
URUTAN_PAPAN = ["Akselerasi", "Pengembangan", "Utama", "Ekonomi Baru"]


@st.cache_data(show_spinner=False)
def data_pembanding(mtime: float) -> pd.DataFrame:
    kolom = ["Ticker Code", "Sector", "Listing Board", UKURAN] + [f"{k}_{h}" for h in HORIZON.values()
                                                                    for k in ("log_excess_return", "label")]
    return pd.read_parquet(FILE_ASLI, columns=kolom)


def _rupiah_miliar(v: float) -> str:
    return f"Rp{v / 1e9:,.0f} miliar".replace(",", ".")


def _batang(baris: list[tuple], rata: float) -> str:
    """Batang horizontal. baris = [(nama, nilai 0-1, n, disorot)]; rata = rata-rata semua IPO (garis putus-putus)."""
    skala = max(0.8, float(np.ceil(max(b[1] for b in baris) * 10) / 10))
    out = ""
    for nama, nilai, n, sorot in baris:
        out += (f'<div class="hb{" hl" if sorot else ""}"><div class="nm">{html.escape(nama)}</div>'
                f'<div class="pl"><div class="tk"><b style="width:{nilai / skala * 100:.1f}%"></b></div>'
                f'<div class="avg" style="left:{rata / skala * 100:.1f}%"></div></div>'
                f'<div class="nn">{nilai:.0%} · n={n}</div></div>')
    return out


def _kelompok(d: pd.DataFrame, kolom: str, h: str, pilihan: str | None) -> tuple[pd.DataFrame, float]:
    g = d.groupby(kolom)[f"label_{h}"].agg(n="size", r="mean")
    tampil = g[(g["n"] >= MIN_N) | (g.index == pilihan)].sort_values("r", ascending=False)
    return tampil, float(d[f"label_{h}"].mean())


def _arah(selisih: float) -> str:
    return "setara dengan" if abs(selisih) < 0.03 else ("di atas" if selisih > 0 else "di bawah")


def _tab_sektor(d: pd.DataFrame, h: str, sektor: str | None) -> None:
    jangka = JANGKA_TEKS[h]
    tampil, base = _kelompok(d, "Sector", h, sektor)
    st.markdown("**Peluang mengungguli IHSG menurut sektor**")
    st.markdown('<div class="hbwrap">' + _batang([(i, r["r"], int(r["n"]), i == sektor) for i, r in tampil.iterrows()], base)
                + "</div>", unsafe_allow_html=True)
    st.caption(f"Garis putus-putus = rata-rata semua IPO ({persen(base)}). Sektor dengan kurang dari {MIN_N} emiten tidak ditampilkan"
               + (", kecuali sektor emiten Anda (disorot, dengan catatan)." if sektor in tampil.index and int(tampil.loc[sektor, "n"]) < MIN_N else "."))

    pelengkap = []
    if sektor in tampil.index:
        r, n = float(tampil.loc[sektor, "r"]), int(tampil.loc[sektor, "n"])
        kuat = tampil[tampil["n"] >= MIN_N]
        peringkat = int((kuat["r"] > r).sum()) + 1
        if n >= MIN_N:
            pelengkap.append(f"**Sektor emiten ini ({sektor}):** {persen(r)} IPO-nya mengungguli IHSG dalam {jangka}, "
                             f"**{_arah(r - base)} rata-rata semua IPO** ({persen(base)}), peringkat {peringkat} dari {len(kuat)} sektor.")
        else:
            pelengkap.append(f"**Sektor emiten ini ({sektor}):** hanya {n} IPO di data ({persen(r)} di antaranya mengungguli IHSG). "
                             "Jumlahnya terlalu sedikit untuk dibandingkan dengan rata-rata semua IPO atau dijadikan patokan.")
        if 5 <= n < 20:
            pelengkap.append(f"Jumlah IPO di sektor ini sedikit ({n}), jadi angkanya mudah bergeser: satu emiten saja "
                             f"mengubahnya sekitar {100 / n:.0f} poin persentase.")
    else:
        pelengkap.append("Sektor emiten belum dipilih, jadi tidak ada batang yang disorot.")
    kuat = tampil[tampil["n"] >= MIN_N]
    if len(kuat) >= 2:
        pelengkap.append(f"**Tertinggi:** {kuat.index[0]} ({persen(kuat['r'].iloc[0])}); "
                         f"**terendah:** {kuat.index[-1]} ({persen(kuat['r'].iloc[-1])}).")
    with st.container(border=True):
        st.markdown(
            "**Cara membaca grafik ini**\n\n"
            f"Setiap batang adalah satu sektor. Panjang batang = persentase IPO di sektor itu yang mengungguli IHSG dalam {jangka} "
            "setelah listing. Batang **amber** adalah sektor emiten Anda, dan garis putus-putus adalah rata-rata semua IPO. "
            "Batang yang melewati garis berarti sektor itu lebih sering mengungguli IHSG daripada IPO pada umumnya. "
            "Angka **n** adalah jumlah IPO di sektor itu; semakin kecil n, semakin mudah angkanya berubah.\n\n"
            "**Insight yang bisa diambil**\n\n" + "\n".join(f"- {x}" for x in pelengkap) + "\n\n"
            "**Yang perlu diingat**\n\n"
            "Ini riwayat sektor, bukan prediksi. Peluang model mempertimbangkan banyak faktor lain, jadi emiten di sektor "
            "yang kurang baik tetap bisa mendapat peluang tinggi, dan sebaliknya.")


def _tab_papan(d: pd.DataFrame, h: str, papan: str | None) -> None:
    jangka = JANGKA_TEKS[h]
    tampil, base = _kelompok(d, "Listing Board", h, papan)
    st.markdown("**Peluang mengungguli IHSG menurut papan pencatatan**")
    st.markdown('<div class="hbwrap">' + _batang([(i, r["r"], int(r["n"]), i == papan) for i, r in tampil.iterrows()], base)
                + "</div>", unsafe_allow_html=True)
    tersembunyi = [i for i in d["Listing Board"].unique() if i not in tampil.index]
    st.caption(f"Garis putus-putus = rata-rata semua IPO ({persen(base)})."
               + (f" Papan {', '.join(tersembunyi)} tidak ditampilkan karena kurang dari {MIN_N} emiten." if tersembunyi else ""))

    pelengkap = []
    if papan in tampil.index:
        r, n = float(tampil.loc[papan, "r"]), int(tampil.loc[papan, "n"])
        if n >= MIN_N:
            pelengkap.append(f"**Papan emiten ini ({papan}):** {persen(r)} IPO-nya mengungguli IHSG dalam {jangka}, "
                             f"**{_arah(r - base)} rata-rata semua IPO** ({persen(base)}).")
        else:
            pelengkap.append(f"**Papan emiten ini ({papan}):** hanya {n} IPO di data ({persen(r)} di antaranya mengungguli IHSG). "
                             "Jumlahnya terlalu sedikit untuk dibandingkan dengan rata-rata semua IPO atau dijadikan patokan.")
    else:
        pelengkap.append("Papan emiten belum dipilih, jadi tidak ada batang yang disorot.")
    kuat = tampil[tampil["n"] >= MIN_N]
    if len(kuat) >= 2:
        pelengkap.append(f"**Tertinggi:** {kuat.index[0]} ({persen(kuat['r'].iloc[0])}); "
                         f"**terendah:** {kuat.index[-1]} ({persen(kuat['r'].iloc[-1])}).")
    with st.container(border=True):
        st.markdown(
            "**Cara membaca grafik ini**\n\n"
            f"Setiap batang adalah satu papan pencatatan di BEI. Panjang batang = persentase IPO di papan itu yang mengungguli "
            f"IHSG dalam {jangka} setelah listing. Batang **amber** adalah papan emiten Anda, dan garis putus-putus adalah "
            "rata-rata semua IPO. Angka **n** adalah jumlah IPO di papan itu.\n\n"
            "**Insight yang bisa diambil**\n\n" + "\n".join(f"- {x}" for x in pelengkap) + "\n\n"
            "**Yang perlu diingat**\n\n"
            "Papan mencerminkan ukuran dan kematangan perusahaan saat listing, bukan jaminan hasil. Perbedaan antar papan "
            "bisa juga berasal dari faktor lain yang berjalan bersamaan, misalnya sektor atau kondisi pasar.")

    with st.container(border=True):
        st.markdown("**Mengenal papan pencatatan**")
        baris = []
        for nama in URUTAN_PAPAN:
            g = d[d["Listing Board"] == nama].sort_values(UKURAN, ascending=False)
            if g.empty:
                continue
            contoh = ", ".join(f"{t} ({s})" for t, s in zip(g["Ticker Code"].head(3), g["Sector"].head(3)))
            tanda = " ← **papan emiten Anda**" if nama == papan else ""
            baris.append(f"- **{nama}**{tanda}: {PAPAN[nama]} Contoh di data: {contoh}. Ada {len(g)} emiten di data ini, "
                         f"dengan nilai penawaran IPO median {_rupiah_miliar(g[UKURAN].median())}.")
        st.markdown("\n".join(baris))
        st.caption("Contoh emiten adalah tiga IPO dengan nilai penawaran terbesar di tiap papan pada data penelitian ini. "
                   "Ringkasan syarat bersifat umum (Peraturan BEI Nomor I-A dan POJK 53/POJK.04/2017) dan angkanya dapat berubah; "
                   "cek ketentuan BEI terbaru. Aktiva berwujud bersih = kekayaan bersih perusahaan di luar aset tak berwujud.")


def _tab_sebaran(d: pd.DataFrame, h: str, sektor: str | None) -> None:
    import altair as alt
    jangka = JANGKA_TEKS[h]
    if not sektor:
        st.info("Pilih sektor emiten di form prediksi untuk melihat sebaran IPO di sektornya.")
        return
    s = d[d["Sector"] == sektor].copy()
    if s.empty:
        st.info(f"Tidak ada IPO di sektor {sektor} pada data penelitian.")
        return
    lo, hi = BATAS[h]
    s["asli"] = (np.exp(s[f"log_excess_return_{h}"]) - 1) * 100
    s["x"] = s["asli"].clip(lo, hi)
    s["luar"] = np.where(s["asli"] != s["x"], "ya", "tidak")
    s["Hasil"] = np.where(s["asli"] > 0, "Outperform", "Underperform")
    s = s.sort_values("asli").reset_index(drop=True)
    s["y"] = np.arange(len(s)) % 4                                    # sebar vertikal agar titik tidak menumpuk

    st.markdown(f"**Return relatif terhadap IHSG: {len(s)} IPO sektor {sektor}**")
    skala_y = alt.Scale(domain=[-0.6, 3.6])
    titik = alt.Chart(s).mark_point(filled=True, size=170, opacity=0.95).encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[lo, hi]), title=f"Return relatif terhadap IHSG, {jangka} setelah listing (%)"),
        y=alt.Y("y:Q", scale=skala_y, axis=None),
        color=alt.Color("Hasil:N", scale=alt.Scale(domain=["Underperform", "Outperform"], range=["#e9a39b", "#b6dcae"]),
                        legend=alt.Legend(orient="top", title=None)),
        shape=alt.Shape("luar:N", scale=alt.Scale(domain=["tidak", "ya"], range=["circle", "diamond"]), legend=None),
        tooltip=[alt.Tooltip("Ticker Code:N", title="Emiten"), alt.Tooltip("asli:Q", title="Return relatif (%)", format=",.0f")])
    garis = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="white", strokeDash=[4, 4]).encode(x="x:Q")
    lapisan = [titik, garis]
    luar = s[s["luar"] == "ya"]
    if not luar.empty:
        luar = luar.assign(teks=luar["asli"].map(lambda v: f"{v:+,.0f}%".replace(",", ".")))
        lapisan.append(alt.Chart(luar).mark_text(align="right", dx=-10, fontSize=11, color="#d9d9d9").encode(
            x="x:Q", y=alt.Y("y:Q", scale=skala_y), text="teks:N"))
    st.altair_chart(alt.layer(*lapisan).properties(height=200), width="stretch")
    st.caption("Garis putus-putus = kinerja sama dengan IHSG. Arahkan kursor ke titik untuk melihat kode emiten dan nilainya.")

    n = len(s)
    naik = int((s["asli"] > 0).sum())
    terbaik, terburuk = s.iloc[-1], s.iloc[0]
    if n == 1:
        pelengkap = [f"Hanya 1 IPO di sektor {sektor} ({terbaik['Ticker Code']}, {terbaik['asli']:+,.0f}% terhadap IHSG dalam {jangka}), "
                     "terlalu sedikit untuk dijadikan gambaran sektor."]
    else:
        pelengkap = [f"**{naik} dari {n}** IPO di sektor {sektor} mengungguli IHSG dalam {jangka} ({persen(naik / n)}).",
                     f"Nilai tengah selisihnya **{s['asli'].median():+.0f}%** terhadap IHSG.",
                     f"**Terbaik:** {terbaik['Ticker Code']} ({terbaik['asli']:+,.0f}%); **terburuk:** {terburuk['Ticker Code']} "
                     f"({terburuk['asli']:+,.0f}%)."]
    if not luar.empty:
        pelengkap.append(f"{len(luar)} titik berada di luar rentang grafik ({lo}% sampai {hi}%) dan ditandai belah ketupat dengan nilainya.")
    if 2 <= n < 20:
        pelengkap.append(f"Hanya {n} IPO, jadi lihat sebaran titiknya, bukan hanya persentasenya. Satu IPO yang ekstrem bisa mengubah gambaran.")
    with st.container(border=True):
        st.markdown(
            "**Cara membaca grafik ini**\n\n"
            f"Setiap titik adalah satu IPO nyata di sektor {sektor}. Posisi ke kanan berarti harga sahamnya naik lebih tinggi "
            f"daripada IHSG dalam {jangka} setelah listing, ke kiri berarti tertinggal. Titik **hijau** mengungguli IHSG, titik "
            "**merah** tertinggal, dan semakin jauh dari garis putus-putus, semakin besar selisihnya. Belah ketupat berarti nilainya "
            "di luar rentang grafik; nilai sebenarnya ada di label dan tooltip.\n\n"
            "**Insight yang bisa diambil**\n\n" + "\n".join(f"- {x}" for x in pelengkap) + "\n\n"
            "**Yang perlu diingat**\n\n"
            "Ini riwayat IPO di sektor yang sama, bukan perkiraan harga emiten Anda. Grafik ini berbeda dari histogram di atas, "
            "yang menampilkan semua IPO, bukan hanya satu sektor.")


def panel_pembanding(hasil: dict) -> None:
    """Panel bertab di bawah Konteks historis. Semua tab mengikuti jangka waktu yang dipilih di form prediksi."""
    if not FILE_ASLI.exists():
        return
    d = data_pembanding(FILE_ASLI.stat().st_mtime)
    h = hasil["h"]
    form = st.session_state.get("form", {})
    sektor, papan = form.get("sektor"), form.get("papan")
    st.markdown(f'<div class="fi-title">Pembanding historis ({JANGKA_TEKS[h]} setelah listing)</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["Per sektor", "Per papan pencatatan", "Hasil IPO di sektor ini"])
    with t1:
        _tab_sektor(d, h, sektor)
    with t2:
        _tab_papan(d, h, papan)
    with t3:
        _tab_sebaran(d, h, sektor)
