"""
fuzzy_engine.py
===============
Mesin Fuzzy Mamdani untuk SPK Menu Rendah Gula.

Alur Mamdani (Min-Max-Centroid) yang diimplementasikan:
    1. Fuzzifikasi   : nilai crisp -> derajat keanggotaan (segitiga / trapesium)
    2. Evaluasi rule : AND = MIN  -> firing strength (alpha) tiap rule
    3. Implikasi     : konsekuen dipotong (clipping) pada alpha  -> MIN(alpha, mu_output(z))
    4. Agregasi      : MAX seluruh konsekuen yang sudah dipotong
    5. Defuzzifikasi : centroid (center of gravity) pada semesta output

Semua parameter (membership & rule) dibaca dari CSV dataset, bukan di-hardcode,
sehingga perubahan parameter cukup dilakukan di CSV.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Nama variabel di data_membership_fuzzy.csv
# --------------------------------------------------------------------------
VAR_GULA = "Asupan gula harian"
VAR_ENERGI = "Kecukupan energi"
VAR_KUALITAS = "Kualitas menu"
VAR_OUTPUT = "Kelayakan menu"
INPUT_VARS = (VAR_GULA, VAR_ENERGI, VAR_KUALITAS)

# Resolusi semesta output untuk centroid (0.01 -> 10001 titik pada 0..100)
OUTPUT_STEP = 0.01


# --------------------------------------------------------------------------
# Fungsi keanggotaan
# --------------------------------------------------------------------------
def trimf(x, a: float, b: float, c: float):
    """Segitiga [a, b, c]. Mendukung bahu (a == b atau b == c)."""
    return trapmf(x, a, b, b, c)


def trapmf(x, a: float, b: float, c: float, d: float):
    """Trapesium [a, b, c, d]. Mendukung bahu kiri (a == b) dan kanan (c == d)."""
    x = np.asarray(x, dtype=float)
    if b > a:
        left = (x - a) / (b - a)
    else:  # bahu kiri: penuh sejak x >= b
        left = (x >= b).astype(float)
    if d > c:
        right = (d - x) / (d - c)
    else:  # bahu kanan: penuh sampai x <= c
        right = (x <= c).astype(float)
    return np.clip(np.minimum(np.minimum(left, 1.0), right), 0.0, 1.0)


def evaluate_mf(jenis: str, params: list[float], x):
    jenis = jenis.strip().lower()
    if jenis == "segitiga":
        return trimf(x, *params)
    if jenis == "trapesium":
        return trapmf(x, *params)
    raise ValueError(f"Jenis fungsi keanggotaan tidak dikenal: {jenis!r}")


# --------------------------------------------------------------------------
# Struktur data sistem fuzzy
# --------------------------------------------------------------------------
@dataclass
class FuzzySet:
    variabel: str
    nama: str
    jenis: str
    params: list[float]
    satuan: str = ""

    def mu(self, x):
        return evaluate_mf(self.jenis, self.params, x)


class FuzzySystem:
    """Sistem inferensi Mamdani 3 input -> 1 output."""

    def __init__(self, membership_df: pd.DataFrame, rule_df: pd.DataFrame):
        # --- baca himpunan fuzzy ------------------------------------------
        self.sets: dict[str, dict[str, FuzzySet]] = {}
        for _, r in membership_df.iterrows():
            fs = FuzzySet(
                variabel=r["variabel"].strip(),
                nama=r["himpunan_fuzzy"].strip(),
                jenis=r["jenis_fungsi"].strip(),
                params=[float(v) for v in ast.literal_eval(str(r["parameter"]))],
                satuan=str(r.get("satuan", "")),
            )
            self.sets.setdefault(fs.variabel, {})[fs.nama] = fs

        missing = [v for v in (*INPUT_VARS, VAR_OUTPUT) if v not in self.sets]
        if missing:
            raise ValueError(f"Variabel tidak ditemukan di data_membership_fuzzy.csv: {missing}")

        # --- universe pembicaraan tiap variabel ---------------------------
        self.universe: dict[str, tuple[float, float]] = {}
        for var, sets in self.sets.items():
            lo = min(min(s.params) for s in sets.values())
            hi = max(max(s.params) for s in sets.values())
            self.universe[var] = (lo, hi)

        # --- semesta output diskrit untuk agregasi & centroid -------------
        lo, hi = self.universe[VAR_OUTPUT]
        self.z = np.round(np.arange(lo, hi + OUTPUT_STEP / 2, OUTPUT_STEP), 10)
        self.out_names = list(self.sets[VAR_OUTPUT].keys())
        self.out_mu = {n: self.sets[VAR_OUTPUT][n].mu(self.z) for n in self.out_names}

        # --- rule base -----------------------------------------------------
        self.rules = rule_df.copy().reset_index(drop=True)
        self._validate_rules()
        self.n_rules = len(self.rules)
        # indeks himpunan output tiap rule + matriks MF output (n_output, n_titik)
        self._rule_out_idx = np.array([self.out_names.index(o) for o in self.rules["output_kelayakan_menu"]])
        self._out_mu_mat = np.vstack([self.out_mu[n] for n in self.out_names])
        # bobot integrasi trapesium (ujung semesta berbobot setengah)
        self._w = np.full(len(self.z), OUTPUT_STEP)
        self._w[0] = self._w[-1] = OUTPUT_STEP / 2

    # ------------------------------------------------------------------
    def _validate_rules(self):
        kolom = {
            "kategori_asupan_gula": VAR_GULA,
            "kategori_kecukupan_energi": VAR_ENERGI,
            "kategori_kualitas_menu": VAR_KUALITAS,
            "output_kelayakan_menu": VAR_OUTPUT,
        }
        for kol, var in kolom.items():
            tak_dikenal = set(self.rules[kol]) - set(self.sets[var])
            if tak_dikenal:
                raise ValueError(f"Rule memakai himpunan yang tak terdefinisi untuk '{var}': {tak_dikenal}")

    # ------------------------------------------------------------------
    def clamp(self, var: str, x):
        """Nilai di luar semesta dipotong ke batas semesta (praktik standar toolbox fuzzy)."""
        lo, hi = self.universe[var]
        return np.clip(np.asarray(x, dtype=float), lo, hi)

    def fuzzify(self, var: str, x) -> dict[str, np.ndarray]:
        x = self.clamp(var, x)
        return {nama: fs.mu(x) for nama, fs in self.sets[var].items()}

    # ------------------------------------------------------------------
    def infer(self, gula, energi, kualitas, detail: bool = False):
        """
        Inferensi untuk satu atau banyak alternatif sekaligus (array 1-D sama panjang).

        Return dict:
            skor       : (n,)    skor centroid 0-100
            label      : (n,)    himpunan output dengan derajat tertinggi pada skor
            mu_in      : dict[var -> dict[himpunan -> (n,)]]   hasil fuzzifikasi
        Bila detail=True ditambah:
            alpha      : (n, n_rule)  firing strength tiap rule
            agregat    : (n, n_titik) kurva agregasi (MAX)
        """
        gula = np.atleast_1d(np.asarray(gula, dtype=float))
        energi = np.atleast_1d(np.asarray(energi, dtype=float))
        kualitas = np.atleast_1d(np.asarray(kualitas, dtype=float))

        # 1. fuzzifikasi
        mu_g = self.fuzzify(VAR_GULA, gula)
        mu_e = self.fuzzify(VAR_ENERGI, energi)
        mu_q = self.fuzzify(VAR_KUALITAS, kualitas)

        # 2. evaluasi rule: alpha = MIN(mu_gula, mu_energi, mu_kualitas)
        alpha = np.column_stack(
            [
                np.minimum.reduce(
                    [
                        mu_g[r.kategori_asupan_gula],
                        mu_e[r.kategori_kecukupan_energi],
                        mu_q[r.kategori_kualitas_menu],
                    ]
                )
                for r in self.rules.itertuples(index=False)
            ]
        )  # (n, n_rule)

        # 3. implikasi (MIN / clipping) + 4. agregasi (MAX)
        #    Rule yang berkonsekuen himpunan output yang sama dikelompokkan lebih dulu:
        #    MAX_i MIN(alpha_i, mu_S(z)) = MIN(MAX_i alpha_i, mu_S(z))  (identik secara matematis,
        #    tetapi hemat memori). Hasil akhirnya sama dengan memotong tiap rule satu per satu.
        n_out = len(self.out_names)
        alpha_out = np.column_stack(
            [alpha[:, self._rule_out_idx == k].max(axis=1) for k in range(n_out)]
        )  # (n, n_output)
        agregat = np.minimum(alpha_out[:, :, None], self._out_mu_mat[None, :, :]).max(axis=1)

        # 5. defuzzifikasi centroid: integral(z*mu)/integral(mu), integrasi trapesium
        luas = (agregat * self._w).sum(axis=1)
        momen = (agregat * self._w * self.z).sum(axis=1)
        skor = np.where(luas > 0, momen / np.where(luas > 0, luas, 1.0), 0.0)

        # label keputusan: himpunan output dengan derajat tertinggi pada skor
        mu_label = np.column_stack([np.interp(skor, self.z, self.out_mu[n]) for n in self.out_names])
        label = np.array(self.out_names)[mu_label.argmax(axis=1)]

        hasil = {
            "skor": skor,
            "label": label,
            "mu_in": {VAR_GULA: mu_g, VAR_ENERGI: mu_e, VAR_KUALITAS: mu_q},
        }
        if detail:
            hasil["alpha"] = alpha
            hasil["agregat"] = agregat
        return hasil

    # ------------------------------------------------------------------
    def rule_table(self, alpha_row: np.ndarray) -> pd.DataFrame:
        """Tabel rule + firing strength untuk satu alternatif (hanya yang aktif > 0)."""
        t = self.rules[
            ["id_rule", "kategori_asupan_gula", "kategori_kecukupan_energi",
             "kategori_kualitas_menu", "output_kelayakan_menu"]
        ].copy()
        t["alpha"] = alpha_row
        return t[t["alpha"] > 0].sort_values("alpha", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# AKG energi dewasa (README.md: Permenkes 28/2019, Tabel I, dewasa 19-64 th)
# + pengali aktivitas (asumsi operasional penelitian, BUKAN angka resmi Permenkes)
# --------------------------------------------------------------------------
AKG_ENERGI = {
    "Laki-laki": [(19, 29, 2650), (30, 49, 2550), (50, 64, 2150)],
    "Perempuan": [(19, 29, 2250), (30, 49, 2150), (50, 64, 1800)],
}
FAKTOR_AKTIVITAS = {"Rendah": 0.90, "Sedang": 1.00, "Tinggi": 1.12}


def kebutuhan_energi(usia: int, jenis_kelamin: str, tingkat_aktivitas: str) -> float:
    for lo, hi, kkal in AKG_ENERGI[jenis_kelamin]:
        if lo <= usia <= hi:
            return round(kkal * FAKTOR_AKTIVITAS[tingkat_aktivitas])
    raise ValueError("Usia di luar rentang dewasa 19-64 tahun pada dataset ini.")


# --------------------------------------------------------------------------
# Penyusunan input fuzzy untuk setiap alternatif menu
# --------------------------------------------------------------------------
ALOKASI_DEFAULT = {"Sarapan": 0.25, "Makan siang": 0.30, "Makan malam": 0.25, "Camilan": 0.10}
FAKTOR_PORSI = np.round(np.arange(0.5, 2.0001, 0.25), 2)  # 0.5x ... 2.0x


def hitung_input_menu(
    menu: pd.DataFrame,
    kebutuhan_kkal: float,
    alokasi: dict[str, float],
    faktor_porsi,
) -> pd.DataFrame:
    """
    Menghasilkan 3 input fuzzy untuk tiap baris `menu` pada faktor porsi tertentu.

    gula_ekuivalen  (g/hari) = (gula menu / energi menu) x kebutuhan energi harian
                               -> kepadatan gula menu diproyeksikan ke satu hari makan
                               sehingga sebanding dengan skala himpunan 'Asupan gula harian'
                               (acuan 50 g/hari). Tidak bergantung pada ukuran porsi.
    kecukupan_energi (%)     = energi menu x porsi / (kebutuhan x alokasi waktu makan) x 100
    kualitas                 = skor_kualitas_menu (atribut katalog)
    """
    faktor = np.broadcast_to(np.asarray(faktor_porsi, dtype=float), (len(menu),))
    alok = menu["kategori_menu"].map(alokasi).to_numpy(dtype=float)
    energi_porsi = menu["total_energi_kcal"].to_numpy(dtype=float) * faktor
    gula_porsi = menu["total_gula_g"].to_numpy(dtype=float) * faktor

    out = pd.DataFrame(index=menu.index)
    out["faktor_porsi"] = faktor
    out["energi_porsi_kkal"] = energi_porsi
    out["gula_porsi_g"] = gula_porsi
    out["alokasi_kkal"] = kebutuhan_kkal * alok
    out["gula_ekuivalen_g_hari"] = (
        menu["total_gula_g"].to_numpy(dtype=float) / menu["total_energi_kcal"].to_numpy(dtype=float)
    ) * kebutuhan_kkal
    out["kecukupan_energi_pct"] = energi_porsi / out["alokasi_kkal"].to_numpy() * 100.0
    out["kualitas"] = menu["skor_kualitas_menu"].to_numpy(dtype=float)
    return out


def rekomendasikan(
    fs: FuzzySystem,
    menu: pd.DataFrame,
    kebutuhan_kkal: float,
    alokasi: dict[str, float],
    porsi_otomatis: bool = True,
    porsi_tetap: float = 1.0,
) -> pd.DataFrame:
    """
    Skor Fuzzy Mamdani untuk seluruh menu. Bila porsi_otomatis=True, untuk tiap menu dipilih
    faktor porsi (0.5x-2.0x, kelipatan 0.25) yang memberi skor centroid tertinggi; bila seri,
    dipilih porsi yang kecukupan energinya paling dekat 100% dari alokasi waktu makan.
    """
    menu = menu.reset_index(drop=True)
    kandidat = list(FAKTOR_PORSI) if porsi_otomatis else [float(porsi_tetap)]

    frames, skors, labels, alphas = [], [], [], []
    for f in kandidat:
        inp = hitung_input_menu(menu, kebutuhan_kkal, alokasi, f)
        inf = fs.infer(
            inp["gula_ekuivalen_g_hari"], inp["kecukupan_energi_pct"], inp["kualitas"], detail=True
        )
        frames.append(inp)
        skors.append(inf["skor"])
        labels.append(inf["label"])
        alphas.append(inf["alpha"])

    S = np.round(np.column_stack(skors), 9)                                   # (n_menu, n_kandidat)
    J = np.abs(np.column_stack([fr["kecukupan_energi_pct"] for fr in frames]) - 100.0)
    # pilih skor tertinggi; bila seri, pilih porsi yang energinya paling dekat 100% alokasi
    J_kandidat = np.where(S >= S.max(axis=1, keepdims=True) - 1e-9, J, np.inf)
    best = J_kandidat.argmin(axis=1)
    idx = np.arange(len(menu))

    hasil = pd.concat(
        [menu[["id_menu", "nama_menu", "kategori_menu", "bahan_yang_digunakan"]],
         pd.DataFrame([frames[b].iloc[i] for i, b in zip(idx, best)]).reset_index(drop=True)],
        axis=1,
    )
    hasil["skor"] = S[idx, best]
    hasil["label"] = np.array([labels[b][i] for i, b in zip(idx, best)])
    hasil["alpha"] = [alphas[b][i] for i, b in zip(idx, best)]
    hasil["energi_menu_kkal"] = menu["total_energi_kcal"]
    hasil["gula_menu_g"] = menu["total_gula_g"]
    hasil["serat_menu_g"] = menu["total_serat_g"]
    hasil["protein_menu_g"] = menu["total_protein_g"]
    return hasil.sort_values("skor", ascending=False).reset_index(drop=True)
