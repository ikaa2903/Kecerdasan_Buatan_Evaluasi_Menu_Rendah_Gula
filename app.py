"""
app.py  --  SPK Evaluasi Pola Konsumsi & Rekomendasi Menu Rendah Gula (Fuzzy Mamdani)

Jalankan:   streamlit run app.py
Struktur:   app.py  +  fuzzy_engine.py  +  dataset_spk_menu_rendah_gula/ (CSV)  +  .streamlit/config.toml (tema)

Alur penggunaan:
    1. Isi data pada formulir di halaman utama.
    2. Tekan tombol "Kirim data & hitung rekomendasi".
    3. Hasil tampil di lima tab (profil, rekomendasi, detail inferensi, paket harian, metodologi).

Susunan berkas ini (dari atas ke bawah):
    1. Konfigurasi & konstanta       4. Grafik
    2. Pemuatan data                 5. Komponen UI (CSS, header, formulir input)
    3. Riwayat preferensi            6. Tab-tab hasil
                                     7. main()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import fuzzy_engine as fe

# =============================================================================
# 1. KONFIGURASI & KONSTANTA
# =============================================================================
st.set_page_config(page_title="SPK Menu Rendah Gula", page_icon="🥗", layout="wide")

BASE = Path(__file__).resolve().parent
KANDIDAT_FOLDER = [BASE / "dataset_spk_menu_rendah_gula", BASE / "data", BASE]
DATA_DIR = next(
    (p for p in KANDIDAT_FOLDER if (p / "data_kombinasi_menu.csv").exists()), None
)
PREF_FILE = BASE / "riwayat_preferensi.csv"
PREF_COLS = ["id_individu", "id_menu", "status_preferensi", "alasan_penolakan", "waktu"]

ACUAN_GULA_G = (
    50  # g/hari, anjuran umum Kemenkes (titik rujuk edukatif, bukan target klinis)
)
URUTAN_SLOT = ["Sarapan", "Makan siang", "Makan malam", "Camilan"]
ALASAN_TOLAK = [
    "Tidak suka",
    "Alergi / pantangan",
    "Bosan",
    "Bahan sulit didapat",
    "Lainnya",
]
LABEL_KELAS = {
    "Direkomendasikan": "ok",
    "Dipertimbangkan": "warn",
    "Tidak Layak": "bad",
}
LABEL_TAMPIL = {
    "Direkomendasikan": "Cocok untuk Anda",
    "Dipertimbangkan": "Boleh dipertimbangkan",
    "Tidak Layak": "Kurang cocok",
}
GRAM_PER_SDT = 4  # 1 sendok teh gula pasir ≈ 4 gram

SUMBER_MANUAL = "Isi data saya sendiri"
SUMBER_DATASET = "Pilih responden contoh"
PILIHAN_AKTIVITAS = {
    "Rendah": "Rendah — banyak duduk, jarang olahraga",
    "Sedang": "Sedang — jalan kaki / olahraga ringan 1–3× seminggu",
    "Tinggi": "Tinggi — olahraga rutin atau pekerjaan fisik",
}
# Perkiraan kasar asupan gula harian (asumsi operasional; isi angka pasti bila Anda tahu)
PILIHAN_GULA = {
    "Sedikit — jarang minuman/makanan manis (± 20 g per hari)": 20.0,
    "Sedang — sekitar 1 minuman manis per hari (± 40 g per hari)": 40.0,
    "Banyak — 2 minuman manis atau lebih + camilan manis (± 70 g per hari)": 70.0,
    "Sangat banyak — hampir setiap makan ada yang manis (± 100 g per hari)": 100.0,
}
# Keterangan hasil ringkasan: kategori -> (kelas warna, ikon, kalimat penjelas)
KET_GULA = {
    "Rendah": ("ok", "✅", "masih di bawah anjuran."),
    "Sedang": ("warn", "⚠️", "mendekati batas anjuran."),
    "Tinggi": ("bad", "❗", "di atas anjuran, sebaiknya dikurangi."),
}
KET_ENERGI = {
    "Kurang": ("warn", "⚠️", "asupan lebih sedikit dari kebutuhan."),
    "Sesuai": ("ok", "✅", "asupan sudah pas dengan kebutuhan."),
    "Berlebih": ("warn", "⚠️", "asupan melebihi kebutuhan."),
}
SKALA_GULA_G = 100  # batas kanan bar gula (= batas semesta fuzzy gula)
SKALA_ENERGI_PCT = 150  # batas kanan bar kecukupan energi

# Palet tema putih-hijau (selaras dengan .streamlit/config.toml)
HIJAU_900, HIJAU_700, HIJAU_600 = "#14532D", "#15803D", "#16A34A"
HIJAU_200, HIJAU_100, HIJAU_50 = "#BBF7D0", "#DCFCE7", "#F0FDF4"
WARNA_GRAFIK = [
    "#166534",
    "#0E7490",
    "#B45309",
    "#7C3AED",
]  # hijau tua, teal, cokelat, ungu

if DATA_DIR is None:
    st.error(
        "Folder dataset tidak ditemukan. Letakkan folder `dataset_spk_menu_rendah_gula/` "
        "(berisi file CSV) di samping `app.py`."
    )
    st.stop()


# =============================================================================
# 2. PEMUATAN DATA
# =============================================================================
def _csv(nama: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / nama, encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def muat_data() -> dict[str, pd.DataFrame]:
    individu, aktivitas = _csv("data_individu.csv"), _csv("data_aktivitas_fisik.csv")
    pola, asupan = _csv("data_pola_konsumsi.csv"), _csv("data_asupan_gizi.csv")
    profil = (
        individu.merge(aktivitas, on="id_individu")
        .merge(pola, on="id_individu")
        .merge(asupan, on="id_individu")
    )
    menu = _csv("data_kombinasi_menu.csv")
    menu = menu[menu["status_menu"].str.lower() == "aktif"].reset_index(drop=True)
    return {
        "profil": profil,
        "menu": menu,
        "membership": _csv("data_membership_fuzzy.csv"),
        "rule": _csv("data_rule_fuzzy.csv"),
    }


@st.cache_resource(show_spinner=False)
def muat_sistem_fuzzy() -> fe.FuzzySystem:
    return fe.FuzzySystem(
        _csv("data_membership_fuzzy.csv"), _csv("data_rule_fuzzy.csv")
    )


DATA = muat_data()
FS = muat_sistem_fuzzy()
MENU_ALL: pd.DataFrame = DATA["menu"]


def daftar_bahan(teks: str) -> list[str]:
    return [b.strip() for b in str(teks).split(";") if b.strip()]


SEMUA_BAHAN = sorted(
    {b for t in MENU_ALL["bahan_yang_digunakan"] for b in daftar_bahan(t)}
)


def komposisi_porsi(row_menu: pd.Series, faktor: float) -> pd.DataFrame:
    """Komposisi bahan + gram setelah dikalikan faktor porsi."""
    nama = [
        x.split(":", 1)[1].strip() for x in str(row_menu["komposisi_bahan"]).split(";")
    ]
    gram = [
        float(x.replace("g", "").strip())
        for x in str(row_menu["berat_porsi_setiap_bahan"]).split(";")
    ]
    return pd.DataFrame(
        {"Bahan": nama, "Berat (g)": [round(g * faktor, 1) for g in gram]}
    )


# =============================================================================
# 3. RIWAYAT PREFERENSI (tabel terpisah per pengguna per menu, sesuai README dataset)
# =============================================================================
def muat_preferensi() -> pd.DataFrame:
    if PREF_FILE.exists():
        try:
            return pd.read_csv(PREF_FILE)
        except Exception:
            pass
    memori = st.session_state.get("_pref_memori")  # cadangan bila folder read-only
    return memori.copy() if memori is not None else pd.DataFrame(columns=PREF_COLS)


def simpan_preferensi(df: pd.DataFrame) -> None:
    try:
        df.to_csv(PREF_FILE, index=False)
    except OSError:
        st.session_state["_pref_memori"] = (
            df  # lingkungan read-only: simpan di sesi saja
        )


def tolak_menu(id_individu: str, id_menu: str, alasan: str) -> None:
    df = muat_preferensi()
    df = df[~((df["id_individu"] == id_individu) & (df["id_menu"] == id_menu))]
    baris = pd.DataFrame(
        [
            [
                id_individu,
                id_menu,
                "ditolak",
                alasan,
                datetime.now().isoformat(timespec="seconds"),
            ]
        ],
        columns=PREF_COLS,
    )
    simpan_preferensi(pd.concat([df, baris], ignore_index=True))


def pulihkan_menu(id_individu: str, id_menu: str) -> None:
    df = muat_preferensi()
    simpan_preferensi(
        df[~((df["id_individu"] == id_individu) & (df["id_menu"] == id_menu))]
    )


def menu_ditolak(pref: pd.DataFrame, id_individu: str) -> set[str]:
    sel = (pref["id_individu"] == id_individu) & (
        pref["status_preferensi"] == "ditolak"
    )
    return set(pref[sel]["id_menu"])


# =============================================================================
# 4. GRAFIK
# =============================================================================
def _gaya_sumbu(ax) -> None:
    ax.set_facecolor("white")
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    for sisi in ("left", "bottom"):
        ax.spines[sisi].set_color("#9CA3AF")
    ax.grid(True, color=HIJAU_100, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors="#374151")


def plot_membership(var: str, nilai: float, judul: str, satuan: str):
    lo, hi = FS.universe[var]
    x = np.linspace(lo, hi, 800)
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    _gaya_sumbu(ax)
    for i, (nama, fs_) in enumerate(FS.sets[var].items()):
        ax.plot(
            x, fs_.mu(x), label=nama, lw=2, color=WARNA_GRAFIK[i % len(WARNA_GRAFIK)]
        )
    nilai_c = float(FS.clamp(var, nilai))
    ax.axvline(nilai_c, color="#111827", ls="--", lw=1)
    for fs_ in FS.sets[var].values():
        m = float(fs_.mu(nilai_c))
        if m > 0:
            ax.plot([nilai_c], [m], "o", color="#111827", ms=4)
    ax.set_title(
        f"{judul}  (x = {nilai:.1f})", fontsize=9, color=HIJAU_900, fontweight="bold"
    )
    ax.set_xlabel(satuan, fontsize=8)
    ax.set_ylim(-0.02, 1.08)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    fig.tight_layout()
    return fig


def plot_agregasi(agregat: np.ndarray, skor: float):
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    _gaya_sumbu(ax)
    for i, (nama, mu) in enumerate(FS.out_mu.items()):
        ax.plot(
            FS.z,
            mu,
            ls=":",
            lw=1.2,
            label=nama,
            color=WARNA_GRAFIK[i % len(WARNA_GRAFIK)],
        )
    ax.fill_between(FS.z, agregat, alpha=0.45, color=HIJAU_600, label="Agregasi (MAX)")
    ax.axvline(skor, color="#B91C1C", lw=2, label=f"Centroid = {skor:.2f}")
    ax.set_title(
        "Agregasi output & defuzzifikasi",
        fontsize=9,
        color=HIJAU_900,
        fontweight="bold",
    )
    ax.set_xlabel("Skor kelayakan menu", fontsize=8)
    ax.set_ylim(-0.02, 1.08)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def tampil_grafik(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


# =============================================================================
# 5. KOMPONEN UI: CSS, HEADER, FORMULIR INPUT
# =============================================================================
CSS = f"""
<style>
.block-container {{ max-width: 1150px; padding-top: 4.5rem; padding-bottom: 3rem; }}

.hero {{
    background: linear-gradient(135deg, {HIJAU_700} 0%, {HIJAU_600} 60%, #4ADE80 100%);
    color: #fff; padding: 1rem 1.4rem; border-radius: 14px; margin-bottom: 1.2rem;
}}
.hero .judul {{ font-size: 1.45rem; font-weight: 700; line-height: 1.3; }}
.hero .sub {{ font-size: .9rem; opacity: .95; margin-top: .2rem; }}

[data-testid="stMetric"] {{ background: #fff; border: 1px solid {HIJAU_200}; border-radius: 12px; padding: .6rem .9rem; }}
[data-testid="stForm"] {{ background: #fff; border: 1px solid {HIJAU_200}; border-radius: 14px; padding: 1rem 1.2rem; }}
[data-testid="stFormSubmitButton"] button {{ width: 100%; font-weight: 600; padding: .55rem 0; }}
.stTabs [data-baseweb="tab-list"] {{ gap: .5rem; border-bottom: 1px solid {HIJAU_200}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; padding: .6rem 1rem; }}

.chips {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: .1rem 0 .9rem 0; }}
.chip {{ background: {HIJAU_50}; border: 1px solid {HIJAU_200}; color: {HIJAU_900}; border-radius: 999px; padding: .15rem .75rem; font-size: .8rem; }}

.stat {{ background: #fff; border: 1px solid {HIJAU_200}; border-radius: 14px; padding: .9rem 1.1rem; display: flex; flex-direction: column; }}
.stat .top {{ display: flex; justify-content: space-between; align-items: center; gap: .5rem; }}
.stat .lbl {{ font-size: .8rem; color: #4B5563; }}
.stat .val {{ font-size: 1.7rem; font-weight: 700; color: {HIJAU_900}; line-height: 1.35; }}
.stat .val .unit {{ font-size: .85rem; font-weight: 600; color: #4B5563; margin-left: .15rem; }}
.stat .sub {{ font-size: .78rem; color: #6B7280; }}
.stat .foot {{ margin-top: auto; padding-top: .5rem; font-size: .72rem; color: #9CA3AF; }}

.meter {{ position: relative; height: 8px; background: {HIJAU_100}; border-radius: 999px; margin: .7rem 0 .2rem 0; }}
.meter .fill {{ height: 100%; border-radius: 999px; }}
.meter .fill.ok {{ background: {HIJAU_600}; }}
.meter .fill.warn {{ background: #F59E0B; }}
.meter .fill.bad {{ background: #EF4444; }}
.meter .tick {{ position: absolute; top: -4px; bottom: -4px; width: 2px; background: #111827; border-radius: 1px; }}
.meter-lbl {{ position: relative; height: 1rem; font-size: .7rem; color: #6B7280; }}
.meter-lbl span {{ position: absolute; white-space: nowrap; }}
.meter-lbl .kiri {{ left: 0; }}
.meter-lbl .kanan {{ right: 0; }}
.meter-lbl .tanda {{ transform: translateX(-50%); color: #111827; font-weight: 600; }}

.insight {{ display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; margin-top: .8rem; }}
.insight .row {{ display: flex; gap: .6rem; align-items: flex-start; padding: .65rem .85rem; border-radius: 12px; border: 1px solid; font-size: .88rem; line-height: 1.4; }}
.insight .row.ok {{ background: {HIJAU_50}; border-color: {HIJAU_200}; color: {HIJAU_900}; }}
.insight .row.warn {{ background: #FFFBEB; border-color: #FDE68A; color: #92400E; }}
.insight .row.bad {{ background: #FEF2F2; border-color: #FECACA; color: #991B1B; }}
.insight .ico {{ font-size: 1.1rem; line-height: 1.3; }}
.insight .tt {{ font-weight: 700; display: block; }}
@media (min-width: 641px) {{ .stat {{ min-height: 8.8rem; }} }}
@media (max-width: 640px) {{ .insight {{ grid-template-columns: 1fr; }} }}

.slot {{
    font-size: 1.1rem; font-weight: 700; color: {HIJAU_900};
    border-left: 5px solid {HIJAU_600}; padding-left: .6rem; margin: 1.4rem 0 .7rem 0;
}}

.badge {{ display: inline-block; padding: .1rem .65rem; border-radius: 999px; font-size: .78rem; font-weight: 700; }}
.badge.ok   {{ background: {HIJAU_100}; color: {HIJAU_900}; border: 1px solid {HIJAU_600}; }}
.badge.warn {{ background: #FEF3C7; color: #92400E; border: 1px solid #F59E0B; }}
.badge.bad  {{ background: #FEE2E2; color: #991B1B; border: 1px solid #EF4444; }}
.skor {{ color: #374151; font-size: .85rem; margin-left: .5rem; }}

.langkah {{ background: #fff; border: 1px solid {HIJAU_200}; border-radius: 14px; padding: 1rem 1.1rem; height: 100%; }}
.langkah .no {{
    display: inline-block; width: 1.9rem; height: 1.9rem; line-height: 1.9rem; text-align: center;
    border-radius: 50%; background: {HIJAU_600}; color: #fff; font-weight: 700; margin-bottom: .4rem;
}}
.langkah .jdl {{ font-weight: 700; color: {HIJAU_900}; }}
.langkah .isi {{ font-size: .88rem; color: #374151; margin-top: .2rem; }}
</style>
"""


def badge(label: str) -> str:
    return f'<span class="badge {LABEL_KELAS.get(label, "warn")}">{LABEL_TAMPIL.get(label, label)}</span>'


def render_header() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <div class="judul">🥗 Menu Rendah Gula untuk Anda</div>
            <div class="sub">Rekomendasi menu sesuai kebutuhan gizi, dihitung dengan metode Fuzzy Mamdani.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.divider()
    render_panduan()
    st.caption(
        "Dataset ini sintetis (prototipe penelitian). Sistem hanya alat bantu edukasi/perencanaan menu, "
        "bukan alat diagnosis atau intervensi klinis diabetes, dan skor bukan klaim pencegahan penyakit."
    )


@dataclass
class Masukan:
    """Seluruh data yang dikirim pengguna lewat formulir (disimpan di session_state)."""

    sumber: str
    id_individu: str
    usia: int
    jenis_kelamin: str
    berat_badan: float
    tinggi_badan: float
    aktivitas: str
    kebutuhan: float
    gula_harian: float
    energi_harian: float
    alokasi: dict[str, float]
    porsi_otomatis: bool
    porsi_tetap: float
    bahan_hindari: list[str]
    slot_tampil: list[str]
    top_n: int
    kat_gula_data: str | None = None
    kat_energi_data: str | None = None
    pola_rinci: dict[str, str] = field(default_factory=dict)


def render_form_input(profil_df: pd.DataFrame, expanded: bool) -> None:
    """Formulir di halaman utama. Data baru dipakai setelah tombol Kirim ditekan."""
    with st.expander("📝 Isi / ubah data Anda", expanded=expanded):
        # Radio sengaja di luar form agar isian langsung berganti saat pilihan diubah.
        sumber = st.radio(
            "Cara mengisi data", [SUMBER_MANUAL, SUMBER_DATASET], horizontal=True
        )

        with st.form("form_input"):
            tab_data, tab_lanjut = st.tabs(
                ["1 · Data Anda", "2 · Pengaturan lanjutan (boleh dilewati)"]
            )

            with tab_data:
                if sumber == SUMBER_DATASET:
                    id_ind = st.selectbox(
                        "Pilih responden contoh", profil_df["id_individu"].tolist()
                    )
                    st.caption(
                        "Responden contoh adalah data simulasi dari dataset penelitian."
                    )
                else:
                    k1, k2 = st.columns(2)
                    with k1:
                        usia = st.number_input("Usia (tahun)", 19, 64, 30)
                        jk = st.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan"])
                        aktivitas = st.selectbox(
                            "Seberapa aktif Anda sehari-hari?",
                            list(PILIHAN_AKTIVITAS),
                            index=1,
                            format_func=PILIHAN_AKTIVITAS.get,
                        )
                    with k2:
                        tb = st.number_input(
                            "Tinggi badan (cm)", 120.0, 220.0, 165.0, 0.5
                        )
                        bb = st.number_input("Berat badan (kg)", 30.0, 200.0, 60.0, 0.5)
                        pilihan_gula = st.selectbox(
                            "Seberapa banyak makanan/minuman manis yang biasa Anda konsumsi?",
                            list(PILIHAN_GULA),
                            index=1,
                            help="Perkiraan kasar saja. 1 sendok teh gula ≈ 4 gram.",
                        )
                    st.caption(
                        "Tahu angka pastinya? Isi di bawah ini. Kalau tidak tahu, biarkan **0**."
                    )
                    a1, a2 = st.columns(2)
                    with a1:
                        gula_pasti = st.number_input(
                            "Gula per hari (gram) — opsional", 0.0, 300.0, 0.0, 1.0
                        )
                    with a2:
                        energi_pasti = st.number_input(
                            "Energi per hari (kkal) — opsional", 0.0, 5000.0, 0.0, 10.0
                        )
                bahan_hindari = st.multiselect(
                    "Ada bahan yang tidak boleh / tidak disukai? (opsional)",
                    SEMUA_BAHAN,
                    help="Menu yang mengandung bahan ini tidak akan direkomendasikan.",
                )

            with tab_lanjut:
                p1, p2, p3 = st.columns(3)
                with p1:
                    st.markdown("**⚙️ Jatah energi tiap waktu makan**")
                    alokasi: dict[str, float] = {}
                    for slot, default in fe.ALOKASI_DEFAULT.items():
                        alokasi[slot] = (
                            st.slider(f"{slot} (%)", 5, 45, int(default * 100), 5) / 100
                        )
                    st.caption(
                        "Nilai awal: sarapan 25%, siang 30%, malam 25%, camilan 10% dari kebutuhan energi harian."
                    )
                with p2:
                    st.markdown("**🍽️ Ukuran porsi**")
                    porsi_mode = st.radio(
                        "Penentuan porsi", ["Otomatis (disarankan)", "Tetap"]
                    )
                    porsi_tetap = st.select_slider(
                        "Faktor porsi (jika memilih Tetap)",
                        options=[float(f) for f in fe.FAKTOR_PORSI],
                        value=1.0,
                    )
                    st.caption(
                        "Otomatis: sistem memilih porsi 0,5×–2× yang paling pas untuk kebutuhan Anda."
                    )
                with p3:
                    st.markdown("**👁️ Tampilan**")
                    slot_tampil = st.multiselect(
                        "Waktu makan yang ditampilkan", URUTAN_SLOT, default=URUTAN_SLOT
                    )
                    top_n = st.slider("Jumlah menu per waktu makan", 1, 6, 3)

            kirim = st.form_submit_button(
                "📨 Kirim & lihat rekomendasi", type="primary"
            )

        if st.button("↺ Reset hasil"):
            st.session_state.pop("masukan", None)
            st.rerun()

    if not kirim:
        return

    umum = dict(
        alokasi=alokasi,
        porsi_otomatis=porsi_mode.startswith("Otomatis"),
        porsi_tetap=float(porsi_tetap),
        bahan_hindari=list(bahan_hindari),
        slot_tampil=list(slot_tampil),
        top_n=int(top_n),
    )
    if sumber == SUMBER_DATASET:
        p = profil_df.set_index("id_individu").loc[id_ind]
        masukan = Masukan(
            sumber=sumber,
            id_individu=id_ind,
            usia=int(p["usia"]),
            jenis_kelamin=p["jenis_kelamin"],
            berat_badan=float(p["berat_badan_kg"]),
            tinggi_badan=float(p["tinggi_badan_cm"]),
            aktivitas=p["tingkat_aktivitas"],
            kebutuhan=float(p["estimasi_kebutuhan_energi_harian"]),
            gula_harian=float(p["konsumsi_gula_harian_g"]),
            energi_harian=float(p["energi_harian_kcal"]),
            kat_gula_data=p["kategori_pola_konsumsi"],
            kat_energi_data=p["kategori_kecukupan_energi"],
            pola_rinci={
                "Minuman manis (kali/minggu)": str(
                    p["frekuensi_minuman_manis_per_minggu"]
                ),
                "Makanan manis (kali/minggu)": str(
                    p["frekuensi_makanan_manis_per_minggu"]
                ),
                "Camilan (kali/minggu)": str(p["frekuensi_camilan_per_minggu"]),
                "Menambahkan gula": str(p["kebiasaan_menambahkan_gula"]),
            },
            **umum,
        )
    else:
        kebutuhan = float(fe.kebutuhan_energi(int(usia), jk, aktivitas))
        masukan = Masukan(
            sumber=sumber,
            id_individu="MANUAL",
            usia=int(usia),
            jenis_kelamin=jk,
            berat_badan=float(bb),
            tinggi_badan=float(tb),
            aktivitas=aktivitas,
            kebutuhan=kebutuhan,
            gula_harian=(
                float(gula_pasti) if gula_pasti > 0 else PILIHAN_GULA[pilihan_gula]
            ),
            energi_harian=(
                float(energi_pasti) if energi_pasti > 0 else kebutuhan
            ),  # tidak diisi = dianggap pas
            **umum,
        )
    st.session_state["masukan"] = masukan
    st.rerun()  # muat ulang agar formulir menciut dan hasil tampil


def render_keadaan_awal() -> None:
    """Tampilan sebelum pengguna menekan tombol Kirim."""
    st.markdown("### Cara pakai")
    langkah = [
        (
            "1",
            "Isi data Anda",
            "Buka kotak <b>Isi / ubah data Anda</b> di atas: usia, tinggi, berat, aktivitas, dan kebiasaan makan manis.",
        ),
        (
            "2",
            "Kirim",
            "Tekan tombol <b>Kirim &amp; lihat rekomendasi</b>. Bagian pengaturan lanjutan boleh dilewati.",
        ),
        (
            "3",
            "Baca hasilnya",
            "Sistem menampilkan menu yang cocok untuk tiap waktu makan, lengkap dengan porsi dan kandungan gulanya.",
        ),
    ]
    for kolom, (no, judul, isi) in zip(st.columns(3), langkah):
        kolom.markdown(
            f'<div class="langkah"><div class="no">{no}</div><div class="jdl">{judul}</div>'
            f'<div class="isi">{isi}</div></div>',
            unsafe_allow_html=True,
        )


def render_panduan() -> None:
    with st.expander("❓ Penjelasan istilah (kkal, porsi, skor)"):
        st.markdown(f"""
- **kkal (kilokalori)** — satuan energi dari makanan, yang sehari-hari disebut "kalori". Orang dewasa umumnya butuh
  sekitar 1.800–2.650 kkal per hari, tergantung usia, jenis kelamin, dan seberapa aktif. Angka ini hanya ukuran energi,
  bukan takaran obat.
- **Gram & sendok teh gula** — 1 sendok teh gula ≈ {GRAM_PER_SDT} gram. Anjuran umum: gula tidak lebih dari sekitar
  {ACUAN_GULA_G} gram (≈ {ACUAN_GULA_G // GRAM_PER_SDT} sendok teh) per hari.
- **Porsi 1×, 1,5×, 0,5×** — 1× adalah ukuran standar menu; 1,5× berarti satu setengah kali lipatnya; 0,5× berarti setengahnya.
- **Skor kecocokan (0–100)** — makin tinggi makin cocok: gulanya rendah, energinya pas dengan kebutuhan, dan menunya bergizi.
- **Cocok untuk Anda / Boleh dipertimbangkan / Kurang cocok** — keputusan sistem berdasarkan skor tersebut.
- Tab **Detail perhitungan** dan **Metodologi** dipakai untuk laporan penelitian. Kalau hanya ingin tahu menu apa yang
  dipilih, boleh dilewati.
            """)


def nama_kategori(var: str, nilai: float) -> str:
    """Himpunan fuzzy dengan derajat keanggotaan tertinggi untuk nilai tersebut."""
    mu = {k: float(v[0]) for k, v in FS.fuzzify(var, [nilai]).items()}
    return max(mu, key=mu.get)


def meter(
    nilai: float,
    skala: float,
    tanda: float,
    kelas: str,
    kiri: str,
    label_tanda: str,
    kanan: str,
) -> str:
    """Bar horizontal: isi = nilai, garis hitam = titik acuan. (HTML satu baris, tanpa indentasi.)"""
    isi = max(0.0, min(nilai / skala, 1.0)) * 100
    pos = max(0.0, min(tanda / skala, 1.0)) * 100
    return (
        f'<div class="meter"><div class="fill {kelas}" style="width:{isi:.1f}%"></div>'
        f'<div class="tick" style="left:{pos:.1f}%"></div></div>'
        f'<div class="meter-lbl"><span class="kiri">{kiri}</span>'
        f'<span class="tanda" style="left:{pos:.1f}%">{label_tanda}</span>'
        f'<span class="kanan">{kanan}</span></div>'
    )


def kartu_stat(
    label: str,
    nilai: str,
    satuan: str,
    sub: str,
    status: tuple[str, str] | None = None,
    bar: str = "",
    foot: str = "",
) -> str:
    """Kartu angka: label (+ lencana status), nilai besar, keterangan, bar opsional."""
    lencana = f'<span class="badge {status[0]}">{status[1]}</span>' if status else ""
    return (
        f'<div class="stat"><div class="top"><span class="lbl">{label}</span>{lencana}</div>'
        f'<div class="val">{nilai}<span class="unit">{satuan}</span></div>'
        f'<div class="sub">{sub}</div>{bar}'
        + (f'<div class="foot">{foot}</div>' if foot else "")
        + "</div>"
    )


def baris_ket(judul: str, ket: tuple[str, str, str]) -> str:
    kelas, ikon, kalimat = ket
    return (
        f'<div class="row {kelas}"><span class="ico">{ikon}</span>'
        f'<div><span class="tt">{judul}</span>{kalimat[0].upper() + kalimat[1:]}</div></div>'
    )


def render_ringkasan(m: Masukan) -> None:
    pct = m.energi_harian / m.kebutuhan * 100
    imt = m.berat_badan / (m.tinggi_badan / 100) ** 2
    kat_g, kat_e = nama_kategori(fe.VAR_GULA, m.gula_harian), nama_kategori(
        fe.VAR_ENERGI, pct
    )
    ket_g = KET_GULA.get(kat_g, ("warn", "ℹ️", ""))
    ket_e = KET_ENERGI.get(kat_e, ("warn", "ℹ️", ""))
    siapa = (
        "data Anda"
        if m.id_individu == "MANUAL"
        else f"responden contoh {m.id_individu}"
    )

    st.markdown(f"### Ringkasan · {siapa}")

    # Baris identitas singkat
    chip = [
        f"👤 {m.jenis_kelamin}, {m.usia} tahun",
        f"⚖️ {m.berat_badan:.0f} kg · {m.tinggi_badan:.0f} cm (IMT {imt:.1f})",
        f"🏃 Aktivitas {m.aktivitas.lower()}",
    ]
    st.markdown(
        '<div class="chips">'
        + "".join(f'<span class="chip">{c}</span>' for c in chip)
        + "</div>",
        unsafe_allow_html=True,
    )

    # Tiga kartu angka
    a, b, c = st.columns(3)
    a.markdown(
        kartu_stat(
            "Kebutuhan energi",
            f"{m.kebutuhan:,.0f}",
            "kkal / hari",
            "Perkiraan dari usia, jenis kelamin & aktivitas",
            foot="kkal = satuan energi (kalori)",
        ),
        unsafe_allow_html=True,
    )
    b.markdown(
        kartu_stat(
            "Konsumsi gula",
            f"{m.gula_harian:.0f}",
            "g / hari",
            f"≈ {m.gula_harian / GRAM_PER_SDT:.0f} sendok teh gula",
            status=(ket_g[0], kat_g),
            bar=meter(
                m.gula_harian,
                SKALA_GULA_G,
                ACUAN_GULA_G,
                ket_g[0],
                "0 g",
                f"anjuran {ACUAN_GULA_G} g",
                f"{SKALA_GULA_G} g+",
            ),
        ),
        unsafe_allow_html=True,
    )
    c.markdown(
        kartu_stat(
            "Konsumsi energi",
            f"{pct:.0f}%",
            "dari kebutuhan",
            f"≈ {m.energi_harian:,.0f} kkal per hari",
            status=(ket_e[0], kat_e),
            bar=meter(
                pct,
                SKALA_ENERGI_PCT,
                100,
                ket_e[0],
                "0%",
                "kebutuhan 100%",
                f"{SKALA_ENERGI_PCT}%+",
            ),
        ),
        unsafe_allow_html=True,
    )

    # Kesimpulan singkat, berwarna sesuai status
    st.markdown(
        '<div class="insight">'
        + baris_ket(f"Konsumsi gula: {kat_g}", ket_g)
        + baris_ket(f"Kecukupan energi: {kat_e}", ket_e)
        + "</div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# PERHITUNGAN REKOMENDASI
# =============================================================================
def hitung_rekomendasi(m: Masukan, pref: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    ditolak = menu_ditolak(pref, m.id_individu)
    mask_bahan = MENU_ALL["bahan_yang_digunakan"].apply(
        lambda t: not (set(daftar_bahan(t)) & set(m.bahan_hindari))
    )
    mask_tolak = ~MENU_ALL["id_menu"].isin(ditolak)
    kandidat = MENU_ALL[mask_bahan & mask_tolak]
    if kandidat.empty:
        return pd.DataFrame(), ditolak
    hasil = fe.rekomendasikan(
        FS,
        kandidat,
        m.kebutuhan,
        m.alokasi,
        porsi_otomatis=m.porsi_otomatis,
        porsi_tetap=m.porsi_tetap,
    )
    return hasil, ditolak


# =============================================================================
# 6. TAB-TAB HASIL
# =============================================================================
def tabel_keanggotaan(mu: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Himpunan": list(mu),
            "Derajat keanggotaan (µ)": [round(v, 3) for v in mu.values()],
        }
    )


def tab_profil(m: Masukan) -> None:
    imt = m.berat_badan / (m.tinggi_badan / 100) ** 2
    baris1, baris2 = st.columns(3), st.columns(3)
    baris1[0].metric("Usia", f"{m.usia} tahun")
    baris1[1].metric("Jenis kelamin", m.jenis_kelamin)
    baris1[2].metric("Tingkat aktivitas", m.aktivitas)
    baris2[0].metric(
        "Berat / tinggi", f"{m.berat_badan:.1f} kg · {m.tinggi_badan:.0f} cm"
    )
    baris2[1].metric(
        "IMT",
        f"{imt:.1f} kg/m²",
        help="Indeks Massa Tubuh = berat (kg) ÷ tinggi (m) kuadrat.",
    )
    baris2[2].metric("Kebutuhan energi", f"{m.kebutuhan:,.0f} kkal/hari")
    st.caption(
        "Kebutuhan energi diperkirakan dari angka kecukupan gizi (AKG, Permenkes 28/2019) menurut usia & jenis kelamin, "
        "dikali pengali aktivitas 0,90 / 1,00 / 1,12 (asumsi operasional penelitian)."
    )

    if m.pola_rinci:
        st.markdown("**Kebiasaan konsumsi**")
        st.dataframe(pd.Series(m.pola_rinci, name="Nilai").to_frame())

    st.markdown("**Derajat keanggotaan fuzzy pola konsumsi**")
    pct_energi = m.energi_harian / m.kebutuhan * 100
    mu_g = {k: float(v[0]) for k, v in FS.fuzzify(fe.VAR_GULA, [m.gula_harian]).items()}
    mu_e = {k: float(v[0]) for k, v in FS.fuzzify(fe.VAR_ENERGI, [pct_energi]).items()}
    kol_gula, kol_energi = st.columns(2)
    with kol_gula:
        st.caption(f"Asupan gula harian: {m.gula_harian:.1f} g")
        st.dataframe(tabel_keanggotaan(mu_g), hide_index=True)
        tampil_grafik(
            plot_membership(fe.VAR_GULA, m.gula_harian, "Asupan gula harian", "g/hari")
        )
        if m.kat_gula_data:
            st.caption(
                f"Kategori pada dataset: **{m.kat_gula_data}** (label simulatif, bukan diagnosis)."
            )
    with kol_energi:
        st.caption(f"Kecukupan energi: {pct_energi:.1f}%")
        st.dataframe(tabel_keanggotaan(mu_e), hide_index=True)
        tampil_grafik(
            plot_membership(
                fe.VAR_ENERGI, pct_energi, "Kecukupan energi", "% kebutuhan"
            )
        )
        if m.kat_energi_data:
            st.caption(f"Kategori pada dataset: **{m.kat_energi_data}**.")


IKON_SLOT = {"Sarapan": "🌅", "Makan siang": "☀️", "Makan malam": "🌙", "Camilan": "🍎"}


def kartu_menu(r, m: Masukan) -> None:
    st.markdown(f"**{r.nama_menu}**")
    st.markdown(
        f'{badge(r.label)}<span class="skor">Skor {r.skor:.0f}/100</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Porsi {r.faktor_porsi:g}× · {r.energi_porsi_kkal:.0f} kkal · "
        f"gula {r.gula_porsi_g:.1f} g (≈ {r.gula_porsi_g / GRAM_PER_SDT:.1f} sdt)"
    )
    row_menu = MENU_ALL[MENU_ALL["id_menu"] == r.id_menu].iloc[0]
    b1, b2 = st.columns(2)
    with b1.popover("🧾 Komposisi"):
        st.dataframe(komposisi_porsi(row_menu, r.faktor_porsi), hide_index=True)
    with b2.popover("🚫 Tolak"):
        alasan = st.selectbox("Alasan", ALASAN_TOLAK, key=f"alasan_{r.id_menu}")
        if st.button("Tolak menu ini", key=f"tolak_{r.id_menu}", type="primary"):
            tolak_menu(m.id_individu, r.id_menu, alasan)
            st.rerun()


def tab_rekomendasi(
    m: Masukan, hasil: pd.DataFrame, ditolak: set[str], pref: pd.DataFrame
) -> None:
    if hasil.empty:
        st.error(
            "Tidak ada menu yang tersisa setelah penyaringan bahan/penolakan. Longgarkan pantangan Anda."
        )
    else:
        n_cocok = int((hasil["label"] == "Direkomendasikan").sum())
        st.caption(
            f"{len(hasil)} menu dinilai · {n_cocok} cocok untuk Anda · diurutkan dari yang paling cocok. "
            "Tidak suka suatu menu? Tekan **Tolak**, sistem akan menggantinya."
        )
        for slot in [s for s in URUTAN_SLOT if s in m.slot_tampil]:
            sub = hasil[hasil["kategori_menu"] == slot].head(m.top_n)
            st.markdown(
                f'<div class="slot">{IKON_SLOT.get(slot, "🍽️")} {slot}</div>',
                unsafe_allow_html=True,
            )
            if sub.empty:
                st.info("Tidak ada menu tersisa untuk waktu makan ini.")
                continue
            for baris in range(0, len(sub), 3):
                potongan = list(sub.iloc[baris : baris + 3].itertuples())
                kolom = st.columns(3)
                for kol, r in zip(kolom, potongan):
                    with kol.container(border=True):
                        kartu_menu(r, m)

        with st.expander("Lihat seluruh peringkat"):
            tampil = (
                hasil[
                    [
                        "id_menu",
                        "nama_menu",
                        "kategori_menu",
                        "faktor_porsi",
                        "gula_ekuivalen_g_hari",
                        "kecukupan_energi_pct",
                        "kualitas",
                        "skor",
                        "label",
                    ]
                ]
                .rename(
                    columns={
                        "id_menu": "ID",
                        "nama_menu": "Menu",
                        "kategori_menu": "Waktu makan",
                        "faktor_porsi": "Porsi (×)",
                        "gula_ekuivalen_g_hari": "Gula ekuivalen (g/hari)",
                        "kecukupan_energi_pct": "Kecukupan energi (%)",
                        "kualitas": "Kualitas",
                        "skor": "Skor",
                        "label": "Keputusan",
                    }
                )
                .round(1)
            )
            tampil["Keputusan"] = tampil["Keputusan"].map(LABEL_TAMPIL)
            st.dataframe(
                tampil,
                hide_index=True,
                column_config={
                    "Skor": st.column_config.ProgressColumn(
                        "Skor", min_value=0, max_value=100, format="%.1f"
                    )
                },
            )
            st.download_button(
                "⬇️ Unduh peringkat (CSV)",
                tampil.to_csv(index=False).encode("utf-8-sig"),
                file_name="peringkat_menu.csv",
                mime="text/csv",
            )

    riwayat = pref[
        (pref["id_individu"] == m.id_individu)
        & (pref["status_preferensi"] == "ditolak")
    ]
    if len(riwayat):
        with st.expander(f"Menu yang Anda tolak ({len(riwayat)})"):
            nama_map = MENU_ALL.set_index("id_menu")["nama_menu"]
            for r in riwayat.itertuples():
                a, b = st.columns([5, 1])
                a.write(
                    f"**{nama_map.get(r.id_menu, r.id_menu)}** — {r.alasan_penolakan}"
                )
                if b.button("Pulihkan", key=f"pulih_{r.id_menu}"):
                    pulihkan_menu(m.id_individu, r.id_menu)
                    st.rerun()


def tab_detail(m: Masukan, hasil: pd.DataFrame) -> None:
    if hasil.empty:
        st.info("Belum ada hasil untuk dijelaskan.")
        return
    pilihan = {
        f"{r.id_menu} · {r.nama_menu} ({r.kategori_menu})": r.id_menu
        for r in hasil.itertuples()
    }
    id_pilih = pilihan[st.selectbox("Pilih menu", list(pilihan))]
    r = hasil[hasil["id_menu"] == id_pilih].iloc[0]

    inf = FS.infer(
        [r["gula_ekuivalen_g_hari"]],
        [r["kecukupan_energi_pct"]],
        [r["kualitas"]],
        detail=True,
    )
    st.markdown(
        f"#### {r['nama_menu']} — skor **{inf['skor'][0]:.2f}** &nbsp; {badge(inf['label'][0])}",
        unsafe_allow_html=True,
    )

    st.markdown("**1) Input crisp & fuzzifikasi**")
    baris = []
    for var, nilai, satuan in [
        (fe.VAR_GULA, r["gula_ekuivalen_g_hari"], "g/hari (ekuivalen)"),
        (fe.VAR_ENERGI, r["kecukupan_energi_pct"], "% alokasi"),
        (fe.VAR_KUALITAS, r["kualitas"], "skor 0-100"),
    ]:
        for himpunan, v in inf["mu_in"][var].items():
            baris.append(
                {
                    "Variabel": var,
                    "Nilai crisp": f"{nilai:.2f} {satuan}",
                    "Himpunan": himpunan,
                    "µ": round(float(v[0]), 3),
                }
            )
    st.dataframe(pd.DataFrame(baris), hide_index=True)

    st.markdown("**2) Rule aktif (α = MIN dari ketiga µ)**")
    st.dataframe(
        FS.rule_table(inf["alpha"][0])
        .rename(
            columns={
                "id_rule": "Rule",
                "kategori_asupan_gula": "Gula",
                "kategori_kecukupan_energi": "Energi",
                "kategori_kualitas_menu": "Kualitas",
                "output_kelayakan_menu": "Maka kelayakan",
                "alpha": "α",
            }
        )
        .round(4),
        hide_index=True,
    )

    st.markdown("**3) Grafik fuzzifikasi & defuzzifikasi**")
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        tampil_grafik(
            plot_membership(fe.VAR_GULA, r["gula_ekuivalen_g_hari"], "Gula", "g/hari")
        )
    with g2:
        tampil_grafik(
            plot_membership(
                fe.VAR_ENERGI, r["kecukupan_energi_pct"], "Energi", "% alokasi"
            )
        )
    with g3:
        tampil_grafik(
            plot_membership(fe.VAR_KUALITAS, r["kualitas"], "Kualitas", "skor")
        )
    with g4:
        tampil_grafik(plot_agregasi(inf["agregat"][0], float(inf["skor"][0])))

    st.markdown("**Cara input dihitung**")
    st.markdown(
        f"- Gula ekuivalen = (gula menu ÷ energi menu) × kebutuhan energi = ({r['gula_menu_g']:.2f} ÷ "
        f"{r['energi_menu_kkal']:.1f}) × {m.kebutuhan:,.0f} = **{r['gula_ekuivalen_g_hari']:.1f} g/hari**\n"
        f"- Kecukupan energi = {r['energi_porsi_kkal']:.1f} kkal ÷ alokasi {r['alokasi_kkal']:.0f} kkal × 100 = "
        f"**{r['kecukupan_energi_pct']:.1f}%** (porsi {r['faktor_porsi']:g}×)\n"
        f"- Kualitas = skor_kualitas_menu katalog = **{r['kualitas']:.1f}**"
    )


def tab_paket(m: Masukan, hasil: pd.DataFrame) -> None:
    if hasil.empty:
        st.info("Belum ada hasil.")
        return
    st.caption(
        "Paket dibentuk dari menu peringkat teratas pada tiap waktu makan (setelah penyaringan Anda)."
    )
    teratas = [hasil[hasil["kategori_menu"] == s].head(1) for s in URUTAN_SLOT]
    teratas = [t for t in teratas if len(t)]
    if not teratas:
        st.info("Tidak ada menu tersedia.")
        return
    paket = pd.concat(teratas, ignore_index=True)
    paket["serat_porsi_g"] = paket["serat_menu_g"] * paket["faktor_porsi"]
    paket["protein_porsi_g"] = paket["protein_menu_g"] * paket["faktor_porsi"]
    tabel = (
        paket[
            [
                "kategori_menu",
                "nama_menu",
                "faktor_porsi",
                "energi_porsi_kkal",
                "gula_porsi_g",
                "protein_porsi_g",
                "serat_porsi_g",
                "skor",
                "label",
            ]
        ]
        .rename(
            columns={
                "kategori_menu": "Waktu makan",
                "nama_menu": "Menu",
                "faktor_porsi": "Porsi (×)",
                "energi_porsi_kkal": "Energi (kkal)",
                "gula_porsi_g": "Gula (g)",
                "protein_porsi_g": "Protein (g)",
                "serat_porsi_g": "Serat (g)",
                "skor": "Skor",
                "label": "Keputusan",
            }
        )
        .round(1)
    )
    tabel["Keputusan"] = tabel["Keputusan"].map(LABEL_TAMPIL)
    st.dataframe(tabel, hide_index=True)

    tot_e, tot_g = paket["energi_porsi_kkal"].sum(), paket["gula_porsi_g"].sum()
    k = st.columns(4)
    k[0].metric(
        "Total energi paket",
        f"{tot_e:,.0f} kkal",
        f"{tot_e / m.kebutuhan * 100:.0f}% kebutuhan",
        delta_color="off",
    )
    k[1].metric(
        "Total gula paket",
        f"{tot_g:.1f} g",
        f"{tot_g - ACUAN_GULA_G:+.1f} g vs acuan {ACUAN_GULA_G} g",
        delta_color="inverse",
    )
    k[2].metric("Total protein", f"{paket['protein_porsi_g'].sum():.0f} g")
    k[3].metric("Total serat", f"{paket['serat_porsi_g'].sum():.0f} g")
    st.caption(
        "Total gula adalah **gula total** dari bahan pada menu yang dipilih (bukan gula bebas/tambahan) dan tidak "
        "mencakup minuman atau makanan di luar paket. Acuan 50 g/hari adalah titik rujuk edukatif Kemenkes, "
        "bukan target klinis individual."
    )
    st.download_button(
        "⬇️ Unduh paket menu (CSV)",
        tabel.to_csv(index=False).encode("utf-8-sig"),
        file_name="paket_menu_harian.csv",
        mime="text/csv",
    )


def tab_metodologi() -> None:
    st.markdown("""
### Alur Fuzzy Mamdani
1. **Fuzzifikasi** – tiap input crisp diubah menjadi derajat keanggotaan (µ) pada himpunan segitiga/trapesium
   yang dibaca dari `data_membership_fuzzy.csv`.
2. **Evaluasi rule** – 27 rule dari `data_rule_fuzzy.csv`; operator **AND = MIN** → firing strength α.
3. **Implikasi** – himpunan output tiap rule **dipotong (clipping)** pada α.
4. **Agregasi** – seluruh himpunan output terpotong digabung dengan **MAX**.
5. **Defuzzifikasi** – **centroid** pada semesta 0–100 (integrasi trapesium, resolusi 0,01).

### Tiga input untuk setiap alternatif menu
| Input | Cara hitung | Himpunan |
|---|---|---|
| Asupan gula (g/hari) | (gula menu ÷ energi menu) × kebutuhan energi harian individu | Rendah / Sedang / Tinggi |
| Kecukupan energi (%) | energi menu × porsi ÷ (kebutuhan × alokasi waktu makan) × 100 | Kurang / Sesuai / Berlebih |
| Kualitas menu | `skor_kualitas_menu` pada katalog | Rendah / Sedang / Tinggi |

Output: **Kelayakan menu** (Tidak Layak / Dipertimbangkan / Direkomendasikan); label akhir = himpunan
dengan µ tertinggi pada skor centroid.

### Asumsi & batasan (cantumkan di laporan)
- Seluruh 200 responden **sintetis**; tidak mewakili prevalensi masyarakat dan tidak untuk inferensi epidemiologis.
- Parameter fungsi keanggotaan, rule, pengali aktivitas, alokasi energi per waktu makan, dan skor kualitas menu
  adalah **rancangan penelitian**, bukan standar Kemenkes/WHO; validasi dengan ahli gizi.
- Himpunan gula didefinisikan dalam g/hari, sedangkan menu adalah satu waktu makan; karena itu kepadatan gula menu
  diproyeksikan ke kebutuhan energi harian individu (*gula ekuivalen*).
- Gula yang dihitung adalah **gula total**, bukan gula bebas/tambahan (buah utuh dan susu tawar mengandung gula alami).
- Komposisi bahan berasal dari USDA FoodData Central (SR Legacy) – cocokkan dengan TKPI untuk skripsi final.
- Aplikasi tidak menggantikan saran tenaga kesehatan; tidak mengecek alergi/kondisi medis di luar filter bahan yang Anda isi.
        """)
    c1, c2 = st.columns(2)
    c1.markdown("**Fungsi keanggotaan**")
    c1.dataframe(DATA["membership"].drop(columns=["dasar_penentuan"]), hide_index=True)
    c2.markdown("**Basis rule**")
    c2.dataframe(DATA["rule"], hide_index=True)


# =============================================================================
# 7. MAIN
# =============================================================================
def main() -> None:
    render_header()
    render_form_input(DATA["profil"], expanded="masukan" not in st.session_state)

    m: Masukan | None = st.session_state.get("masukan")
    if m is None:
        render_keadaan_awal()
        render_footer()
        return

    render_ringkasan(m)
    pref = muat_preferensi()
    hasil, ditolak = hitung_rekomendasi(m, pref)

    st.write("")
    t_rek, t_paket, t_teknis = st.tabs(
        ["🍽️ Menu untuk Anda", "📦 Menu sehari penuh", "🔬 Untuk laporan (teknis)"]
    )
    with t_rek:
        tab_rekomendasi(m, hasil, ditolak, pref)
    with t_paket:
        tab_paket(m, hasil)
    with t_teknis:
        st.caption("Bagian ini untuk laporan penelitian — boleh dilewati.")
        with st.expander("Profil lengkap & pola konsumsi"):
            tab_profil(m)
        with st.expander("Detail perhitungan fuzzy per menu"):
            tab_detail(m, hasil)
        with st.expander("Metodologi & asumsi"):
            tab_metodologi()

    render_footer()


main()
