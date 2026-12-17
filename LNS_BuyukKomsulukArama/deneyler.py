"""kroA100 üzerinde LNS deneyleri: doğrulama, berlin52 parametre ayarı ve yöntem karşılaştırma tablosu.

Çalıştırma:
    python deneyler.py            # tam deney (süre bütçeleri aşağıda)
    python deneyler.py --hizli    # birkaç saniyelik deneme çalıştırması (kodu denemek için)

Çıktılar `sonuclar/` klasörüne yazılır:
    berlin52_ayar.csv   : berlin52 üzerinde (sökme yöntemi x sökme oranı) parametre ayarı
    sonuc_tablosu.csv   : kroA100 yöntem karşılaştırma tablosu (taban çizgileri + GA + 6 LNS ayarı)
    ham_sonuclar.csv    : tohum bazlı ham tur uzunlukları
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ga_hoca import genetic_algorithm   # derste yazılan GA (süre bütçesi eklenmiş)
from lns import run_lns
from tsp_common import (build_distance_matrix, is_valid_tour, nearest_neighbor, read_opt_tour,
                        read_tsp, tour_length, two_opt)

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "sonuclar"
OPT = {"kroA100": 21282, "berlin52": 7542}

# ---- Deney ayarları -------------------------------------------------------------------
N_RUNS = 10                       # her ayar için 10 farklı tohum
SEEDS = list(range(1, N_RUNS + 1))
TIME_LIMIT = 3.0                  # kroA100: LNS ve GA'ya verilen süre (sn / koşu)
TUNE_TIME_LIMIT = 0.5             # berlin52 parametre ayarı bütçesi (sn / koşu)
DESTROY_METHODS = ["random", "related"]
RATIOS = [0.10, 0.20, 0.30]       # sökme oranları (yönerge)
DESTROY_TR = {"random": "rastgele", "related": "yakınlık"}


def deviation(length, name="kroA100"):
    return (length - OPT[name]) / OPT[name] * 100


def lns_runs(D, destroy, ratio, time_limit):
    """LNS'yi 10 tohumla çalıştırır; (uzunluklar, süreler, geçmişler, turlar) döndürür.
    Her turun geçerliliği doğrulanır."""
    lengths, durations, histories, tours = [], [], [], []
    for seed in SEEDS:
        t0 = time.perf_counter()
        tour, length, hist = run_lns(D, destroy=destroy, ratio=ratio, n_iter=10 ** 7, seed=seed,
                                     time_limit=time_limit)
        durations.append(time.perf_counter() - t0)
        assert is_valid_tour(tour, len(D)) and tour_length(tour, D) == length, "geçersiz tur!"
        lengths.append(length); histories.append(hist); tours.append(tour)
    return np.array(lengths), np.array(durations), histories, tours


def summarize(name, lengths, durations, opt):
    return {"Yöntem": name, "En iyi": int(np.min(lengths)), "Ortalama": round(float(np.mean(lengths)), 1),
            "Standart sapma": round(float(np.std(lengths, ddof=1)), 1),
            "En iyi sapma (%)": round((np.min(lengths) - opt) / opt * 100, 2),
            "Ortalama sapma (%)": round((np.mean(lengths) - opt) / opt * 100, 2),
            "Süre (s/koşu)": round(float(np.mean(durations)), 3)}


# ---- 0) Doğrulama ---------------------------------------------------------------------
def dogrula():
    print("== Optimal tur doğrulaması ==")
    for name, opt in OPT.items():
        D = build_distance_matrix(read_tsp(DATA / f"{name}.tsp"))
        length = tour_length(read_opt_tour(DATA / f"{name}.opt.tour"), D)
        print(f"  {name}: optimal tur uzunluğu = {length} (beklenen {opt}) -> {'OK' if length == opt else 'HATA'}")
        assert length == opt, f"{name} doğrulaması başarısız"


# ---- 1) berlin52 üzerinde parametre ayarı (SONUÇ 1) -----------------------------------
def ayar_berlin52():
    """(sökme yöntemi x sökme oranı) ayarlarını berlin52 üzerinde dener; kroA100'de kullanılacak
    ana ayarı (en düşük ortalama sapma) döndürür. Böylece kroA100 sonuçlarına bakılarak ayar seçilmez."""
    print("\n== berlin52 parametre ayarı (sökme yöntemi x sökme oranı) ==")
    D = build_distance_matrix(read_tsp(DATA / "berlin52.tsp"))
    rows = []
    for destroy in DESTROY_METHODS:
        for ratio in RATIOS:
            res = lns_runs(D, destroy, ratio, TUNE_TIME_LIMIT)[0]
            rows.append({"sokme_yontemi": DESTROY_TR[destroy], "sokme_orani": ratio,
                         "ortalama_sapma_%": round(deviation(np.mean(res), "berlin52"), 3),
                         "en_iyi": int(res.min()), "en_kotu": int(res.max())})
    tablo = pd.DataFrame(rows)
    print(tablo.to_string(index=False))
    tablo.to_csv(OUT / "berlin52_ayar.csv", index=False)
    best = tablo["ortalama_sapma_%"].idxmin()
    inv = {v: k for k, v in DESTROY_TR.items()}
    chosen = (inv[tablo.loc[best, "sokme_yontemi"]], float(tablo.loc[best, "sokme_orani"]))
    print(f"-> berlin52'de seçilen ana ayar: sökme={DESTROY_TR[chosen[0]]}, oran={chosen[1]}")
    return chosen


# ---- 2) kroA100 yöntem karşılaştırma tablosu (SONUÇ 2) ---------------------------------
def ana_deneyler(chosen):
    coords = read_tsp(DATA / "kroA100.tsp")
    D = build_distance_matrix(coords)
    opt = OPT["kroA100"]
    summary, ham = [], {"tohum": SEEDS}
    dev = {}                                   # grafikler için: yöntem -> sapma (%) listesi

    # Rastgele tur (taban çizgisi): 10 farklı tohum
    rand_len = [tour_length(np.random.default_rng(sd).permutation(len(D)), D) for sd in SEEDS]
    summary.append(summarize("Rastgele tur", rand_len, [0.0] * N_RUNS, opt))
    ham["rastgele"] = rand_len

    # En yakın komşu ve NN + 2-opt: 10 farklı başlangıç şehri
    starts = np.random.default_rng(0).choice(len(D), size=N_RUNS, replace=False)
    nn_len, nn_time, nn2_len, nn2_time = [], [], [], []
    for st in starts:
        t0 = time.perf_counter(); tour = nearest_neighbor(D, int(st)); t1 = time.perf_counter()
        nn_len.append(tour_length(tour, D)); nn_time.append(t1 - t0)
        tour2 = two_opt(tour, D); nn2_len.append(tour_length(tour2, D))
        nn2_time.append(time.perf_counter() - t1 + (t1 - t0))
    summary.append(summarize("En yakın komşu", nn_len, nn_time, opt))
    summary.append(summarize("En yakın komşu + 2-opt", nn2_len, nn2_time, opt))
    ham["nn"], ham["nn_2opt"] = nn_len, nn2_len
    dev["En yakın\nkomşu"] = [deviation(x) for x in nn_len]
    dev["NN +\n2-opt"] = [deviation(x) for x in nn2_len]

    # Genetik algoritma (derste yazılan)
    print("\nGA çalışıyor...")
    ga_len, ga_time, ga_hist = [], [], []
    for s in SEEDS:
        t0 = time.perf_counter(); _, l, h = genetic_algorithm(D, seed=s, time_limit=TIME_LIMIT)
        ga_len.append(l); ga_time.append(time.perf_counter() - t0); ga_hist.append(h)
    dev["Genetik alg.\n(derste)"] = [deviation(x) for x in ga_len]
    summary.append(summarize("Genetik algoritma (derste)", ga_len, ga_time, opt))
    ham["ga"] = ga_len

    # LNS: 2 sökme yöntemi x 3 sökme oranı (yönergedeki görev)
    param_dev = {}                             # Grafik 3 için: ayar etiketi -> sapma listesi
    for destroy in DESTROY_METHODS:
        for ratio in RATIOS:
            print(f"LNS çalışıyor: sökme={DESTROY_TR[destroy]}, oran=%{int(ratio * 100)} ...")
            l, d, hists, tours = lns_runs(D, destroy, ratio, TIME_LIMIT)
            star = " [berlin52'de seçilen]" if (destroy, ratio) == chosen else ""
            summary.append(summarize(f"LNS ({DESTROY_TR[destroy]} sökme, %{int(ratio * 100)}){star}", l, d, opt))
            ham[f"lns_{destroy}_{int(ratio * 100)}"] = list(map(int, l))
            param_dev[f"{DESTROY_TR[destroy]}\n%{int(ratio * 100)}"] = [deviation(x) for x in l]
            if (destroy, ratio) == chosen:     # sizin algoritmanız = berlin52'de seçilen ayar
                chosen_len, chosen_hists, chosen_tours = l, hists, tours
                dev["LNS\n(seçilen ayar)"] = [deviation(x) for x in l]

    tablo = pd.DataFrame(summary)
    print("\n== Yöntem karşılaştırma tablosu (kroA100, optimum 21282) ==")
    print(tablo.to_string(index=False))
    tablo.to_csv(OUT / "sonuc_tablosu.csv", index=False)
    pd.DataFrame(ham).to_csv(OUT / "ham_sonuclar.csv", index=False)

    # ---- Grafikler ----
    best_idx = int(np.argmin(chosen_len))
    grafik1(coords, chosen_tours[best_idx], int(chosen_len[best_idx]), chosen)
    grafik2(chosen_hists, ga_hist, chosen)
    grafik3(param_dev)
    grafik4(dev)


def _label(chosen):
    return f"LNS ({DESTROY_TR[chosen[0]]} sökme, %{int(chosen[1] * 100)})"


def grafik1(coords, tour, length, chosen):
    xy = coords[np.append(tour, tour[0])]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#1F2937", linewidth=1.2, zorder=1)
    ax.scatter(coords[:, 0], coords[:, 1], s=18, color="#1D4ED8", zorder=2, label="Şehirler")
    ax.scatter(*coords[tour[0]], s=80, color="#DC2626", zorder=3, label="Başlangıç şehri")
    ax.set_title(f"Grafik 1: kroA100 en iyi tur = {length} (optimumdan sapma %{deviation(length):.2f})\n{_label(chosen)}")
    ax.set_xlabel("X koordinatı"); ax.set_ylabel("Y koordinatı"); ax.legend(); ax.grid(alpha=0.25, ls="--")
    fig.tight_layout(); fig.savefig(OUT / "grafik1_en_iyi_tur.png", dpi=200); plt.close(fig)


def _on_grid(histories, grid, col):
    """Her koşunun 'zamana göre en iyi uzunluk' eğrisini ortak zaman ızgarasına taşır (basamak fonksiyonu)."""
    out = []
    for h in histories:
        idx = np.searchsorted(h[:, 0], grid, side="right") - 1
        out.append(h[np.clip(idx, 0, None), col])
    return np.array(out)


def grafik2(lns_hist, ga_hist, chosen):
    grid = np.linspace(0.02, TIME_LIMIT, 300)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(grid, _on_grid(ga_hist, grid, 1).mean(axis=0), color="#D97706", lw=1.3, ls="-.",
            label="GA (derste) ortalama")
    curves = _on_grid(lns_hist, grid, 1)
    ax.fill_between(grid, curves.min(axis=0), curves.max(axis=0), color="#1D4ED8", alpha=0.25,
                    label="LNS en iyi–en kötü aralığı")
    ax.plot(grid, curves.mean(axis=0), color="#1D4ED8", lw=2, label=f"{_label(chosen)} ortalama (10 koşu)")
    ax.axhline(OPT["kroA100"], color="#DC2626", ls="--", label=f"Optimum ({OPT['kroA100']})")
    ax.set_ylim(OPT["kroA100"] * 0.99, OPT["kroA100"] * 1.50)
    ax.set_title("Grafik 2: kroA100 yakınsama grafiği (10 koşu)")
    ax.set_xlabel("Süre (saniye)"); ax.set_ylabel("En iyi tur uzunluğu")
    ax.legend(frameon=False); ax.grid(alpha=0.25, ls="--")
    fig.tight_layout(); fig.savefig(OUT / "grafik2_yakinsama.png", dpi=200); plt.close(fig)


def grafik3(param_dev):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(list(param_dev.values()), tick_labels=list(param_dev.keys()))
    ax.set_title(f"Grafik 3: Sökme yöntemi ve sökme oranının etkisi (kroA100, {TIME_LIMIT:g} sn/koşu, 10 koşu)")
    ax.set_xlabel("Sökme yöntemi ve oranı"); ax.set_ylabel("Optimumdan sapma (%)")
    ax.grid(alpha=0.25, ls="--", axis="y")
    fig.tight_layout(); fig.savefig(OUT / "grafik3_parametre_karsilastirma.png", dpi=200); plt.close(fig)


def grafik4(dev):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(list(dev.values()), tick_labels=list(dev.keys()))
    ax.set_title("Grafik 4: Yöntem karşılaştırması (kroA100, 10 koşu)")
    ax.set_xlabel("Yöntem"); ax.set_ylabel("Optimumdan sapma (%)")
    ax.grid(alpha=0.25, ls="--", axis="y")
    fig.tight_layout(); fig.savefig(OUT / "grafik4_yontem_karsilastirma.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hizli", action="store_true", help="kısa süre bütçeleriyle deneme çalıştırması")
    args = ap.parse_args()
    if args.hizli:
        TIME_LIMIT, TUNE_TIME_LIMIT = 0.5, 0.1
    OUT.mkdir(exist_ok=True)
    dogrula()
    chosen = ayar_berlin52()
    ana_deneyler(chosen)
    print("\nBitti. Çıktılar:", OUT)
