"""
Uji kebenaran mesin Fuzzy Mamdani.  Jalankan:  python test_fuzzy.py   (atau: pytest -q)
Uji silang dengan scikit-fuzzy dilewati otomatis bila paketnya tidak terpasang.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import fuzzy_engine as fe

D = Path(__file__).parent / "dataset_spk_menu_rendah_gula"
rd = lambda f: pd.read_csv(D / f, encoding="utf-8-sig")
FS = fe.FuzzySystem(rd("data_membership_fuzzy.csv"), rd("data_rule_fuzzy.csv"))


def test_bentuk_fungsi_keanggotaan():
    # trapesium bahu kiri [0,0,20,30]
    assert fe.trapmf(0, 0, 0, 20, 30) == 1 and fe.trapmf(25, 0, 0, 20, 30) == 0.5 and fe.trapmf(30, 0, 0, 20, 30) == 0
    # trapesium bahu kanan [50,60,100,100]
    assert fe.trapmf(55, 50, 60, 100, 100) == 0.5 and fe.trapmf(100, 50, 60, 100, 100) == 1
    # segitiga [20,40,60]
    assert fe.trimf(40, 20, 40, 60) == 1 and fe.trimf(30, 20, 40, 60) == 0.5 and fe.trimf(60, 20, 40, 60) == 0


def test_contoh_readme():
    """README: mu gula rendah=0.8, energi sesuai=0.7, kualitas tinggi=0.9 -> alpha rule R06 = MIN = 0.7"""
    g = 20 + (1 - 0.8) * 10          # trapesium Rendah turun 20->30  => mu=0.8 pada x=22
    e = 85 + 0.7 * 15                # segitiga Sesuai naik 85->100   => mu=0.7 pada x=95.5
    q = 70 + 0.9 * 15                # trapesium Tinggi naik 70->85   => mu=0.9 pada x=83.5
    hasil = FS.infer([g], [e], [q], detail=True)
    idx = FS.rules.index[FS.rules["id_rule"] == "R06"][0]
    assert abs(hasil["alpha"][0][idx] - 0.7) < 1e-9


def test_skor_dalam_rentang_dan_label():
    rng = np.random.default_rng(0)
    h = FS.infer(rng.uniform(0, 100, 500), rng.uniform(0, 160, 500), rng.uniform(0, 100, 500))
    assert (h["skor"] >= 0).all() and (h["skor"] <= 100).all()
    assert set(h["label"]) <= {"Tidak Layak", "Dipertimbangkan", "Direkomendasikan"}


def test_arah_pengaruh_gula():
    """Gula 'Tinggi' harus jauh lebih rendah skornya dibanding gula 'Rendah' (energi Sesuai, kualitas Tinggi).

    Catatan temuan rancangan: skor TIDAK monoton di antara gula ~27-40 g/hari, sebab rule R06 (gula Rendah)
    dan R15 (gula Sedang) sama-sama berkonsekuen 'Direkomendasikan'; pada gula 40 g/hari skornya setara
    gula 0-20 g/hari. Ini sifat rule base, bukan galat mesin (mesin cocok dengan scikit-fuzzy).
    """
    s = FS.infer([10, 40, 80], [100, 100, 100], [95, 95, 95])["skor"]
    assert s[0] - s[2] > 25          # rendah >> tinggi
    assert abs(s[0] - s[1]) < 1e-6   # plateau Rendah = Sedang (sifat rancangan)


def test_kebutuhan_energi_sesuai_dataset():
    ind = rd("data_individu.csv").merge(rd("data_aktivitas_fisik.csv"), on="id_individu")
    hitung = [fe.kebutuhan_energi(r.usia, r.jenis_kelamin, r.tingkat_aktivitas) for r in ind.itertuples()]
    assert (np.array(hitung) == ind["estimasi_kebutuhan_energi_harian"].to_numpy()).all()


def test_silang_scikit_fuzzy():
    try:
        import skfuzzy as fuzz
        from skfuzzy import control as ctrl
    except ImportError:
        print("  (dilewati: scikit-fuzzy tidak terpasang)")
        return
    ants = {}
    for var, key in [(fe.VAR_GULA, "g"), (fe.VAR_ENERGI, "e"), (fe.VAR_KUALITAS, "q")]:
        lo, hi = FS.universe[var]
        u = np.round(np.arange(lo, hi + 0.005, 0.01), 10)
        a = ctrl.Antecedent(u, key)
        for n, s in FS.sets[var].items():
            a[n] = fuzz.trapmf(u, s.params) if s.jenis == "trapesium" else fuzz.trimf(u, s.params)
        ants[key] = a
    u = np.round(np.arange(0, 100.005, 0.01), 10)
    c = ctrl.Consequent(u, "k", defuzzify_method="centroid")
    for n, s in FS.sets[fe.VAR_OUTPUT].items():
        c[n] = fuzz.trapmf(u, s.params) if s.jenis == "trapesium" else fuzz.trimf(u, s.params)
    rules = [
        ctrl.Rule(ants["g"][r.kategori_asupan_gula] & ants["e"][r.kategori_kecukupan_energi]
                  & ants["q"][r.kategori_kualitas_menu], c[r.output_kelayakan_menu])
        for r in FS.rules.itertuples()
    ]
    cs = ctrl.ControlSystem(rules)
    rng = np.random.default_rng(1)
    G, E, Q = rng.uniform(0, 100, 60), rng.uniform(0, 160, 60), rng.uniform(0, 100, 60)
    mine = FS.infer(G, E, Q)["skor"]
    for i in range(len(G)):
        sim = ctrl.ControlSystemSimulation(cs)
        sim.input["g"], sim.input["e"], sim.input["q"] = G[i], E[i], Q[i]
        sim.compute()
        assert abs(sim.output["k"] - mine[i]) < 1e-3


if __name__ == "__main__":
    for nama, fn in list(globals().items()):
        if nama.startswith("test_"):
            fn()
            print("OK  ", nama)
