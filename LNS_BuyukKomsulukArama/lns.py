"""Büyük Komşuluk Arama (Large Neighborhood Search, LNS): algoritmanın çekirdeği.

Temel fikir (her iterasyonda):
  1. SÖK  (destroy): mevcut turdan k = oran * n şehri çıkar.
  2. KUR  (repair) : çıkarılan şehirleri turun kalan parçasına, en ucuz ekleme kuralıyla geri koy.
  3. KABUL: yeni tur mevcut turdan kötü değilse (<=) mevcut tur yap; değilse eskisine dön.

İki sökme yöntemi:
  * "random"  : k şehir turdan rastgele seçilir (dağınık sökme).
  * "related" : rastgele bir tohum şehir seçilir; tohum ve ona yakın şehirler (en yakın 2k şehirlik
                havuzdan rastgele k-1 tane) çıkarılır (yakınlık tabanlı sökme, Shaw 1998).
                Bir bölgeyi söker.
Sökme oranı (ratio): 0.10, 0.20, 0.30 (yönerge).
"""
import time

import numpy as np

from tsp_common import nearest_neighbor, tour_length


def destroy_random(tour, k, D, rng):
    """Turdan rastgele k şehri çıkarır. Döndürür: (kalan tur parçası, çıkarılan şehirler)."""
    n = len(tour)
    idx = rng.choice(n, size=k, replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return tour[~mask], tour[mask]


def destroy_related(tour, k, D, rng):
    """Yakınlık tabanlı sökme (rastgeleleştirilmiş).

    Rastgele bir tohum şehir seçilir; tohuma en yakın 2k şehirlik bir havuz çıkarılır ve
    tohum + havuzdan rastgele k-1 şehir sökülür. (Havuz yerine hep en yakın k şehir alınsaydı
    sökme deterministik olurdu ve arama kısa sürede aynı komşuluklarda takılıp kalırdı.)
    """
    n = len(tour)
    seed_city = tour[rng.integers(n)]
    order = np.argsort(D[seed_city], kind="stable")          # D[s, s] = 0 -> order[0] tohumun kendisi
    pool = order[1:min(2 * k, n)]                            # tohuma en yakın şehirler (havuz)
    chosen = rng.choice(pool, size=k - 1, replace=False)
    mask = np.isin(tour, np.append(chosen, seed_city))
    return tour[~mask], tour[mask]


DESTROY = {"random": destroy_random, "related": destroy_related}


def repair_greedy(partial, removed, D):
    """En ucuz ekleme (greedy cheapest insertion).

    Her adımda, çıkarılmış tüm şehirler ile turun tüm kenarları arasındaki ekleme maliyetine
    bakılır:  maliyet(c, (a,b)) = D[a,c] + D[c,b] - D[a,b].  En ucuz (şehir, kenar) çifti
    uygulanır; çıkarılan şehirlerin hepsi yerleşene dek tekrarlanır.
    """
    tour = [int(c) for c in partial]
    rest = [int(c) for c in removed]
    while rest:
        t = np.array(tour)
        nxt = np.roll(t, -1)                       # her kenar: t[e] -> nxt[e]
        r = np.array(rest)
        cost = D[np.ix_(r, t)] + D[np.ix_(r, nxt)] - D[t, nxt][None, :]
        flat = int(cost.argmin())
        ci, e = divmod(flat, len(t))               # ci: şehir sırası, e: kenar sırası
        tour.insert(e + 1, rest.pop(ci))           # şehri kenarın ortasına koy
    return np.array(tour)


def run_lns(D, destroy="random", ratio=0.2, n_iter=10 ** 7, seed=0, time_limit=None):
    """LNS'yi çalıştırır. time_limit (sn) verilirse süre dolunca durur.

    Başlangıç turu: rastgele başlangıç şehrinden en yakın komşu turu.
    Döndürür: en iyi tur, en iyi uzunluk, geçmiş. Geçmişin her satırı bir iterasyondur:
    [geçen süre, şimdiye dek en iyi uzunluk, mevcut tur uzunluğu].
    """
    rng = np.random.default_rng(seed)
    n = len(D)
    k = max(2, int(round(ratio * n)))              # sökülecek şehir sayısı
    destroy_fn = DESTROY[destroy]

    cur = nearest_neighbor(D, int(rng.integers(n)))
    cur_len = tour_length(cur, D)
    best, best_len = cur.copy(), cur_len

    t0 = time.perf_counter()
    history = [(0.0, best_len, cur_len)]
    for _ in range(n_iter):
        partial, removed = destroy_fn(cur, k, D, rng)     # 1) sök
        cand = repair_greedy(partial, removed, D)         # 2) kur
        cand_len = tour_length(cand, D)
        if cand_len <= cur_len:                           # 3) kabul: kötüleşmiyorsa
            cur, cur_len = cand, cand_len
            if cur_len < best_len:
                best, best_len = cur.copy(), cur_len
        elapsed = time.perf_counter() - t0
        history.append((elapsed, best_len, cur_len))
        if time_limit is not None and elapsed >= time_limit:
            break
    return best, int(best_len), np.array(history)
