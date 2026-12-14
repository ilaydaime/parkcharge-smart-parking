"""
Sarj cihazi kapasite planlamasi icin kuyruk modelleri.

Erlang-B (M/M/c/c): c cihazin hepsi doluyken gelen EV sarj olmadan ayrilir.
  Bu, simulatordeki bekleme listesiz (geleneksel) otoparkin ta kendisi.

M/M/c/K: en fazla K - c EV cihaz bekleyebilir (SMART bekleme listesinin
  basit modeli); sistemde K EV varken gelen ayrilir.

Sunulan yuk (offered load): a = lambda / mu = lambda x (bir EV'nin cihazi
  ortalama ne kadar sure isgal ettigi). Birimi Erlang.
"""
import math


def erlang_b(c, a):
    """c cihaz, a Erlang yuk icin bloklanma olasiligi.
    Sayisal olarak kararli ozyineleme: B(0)=1, B(k) = a*B(k-1) / (k + a*B(k-1))."""
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def mmck(lam, mu, c, K):
    """M/M/c/K: bloklanma, ortalama kuyruk, bekleme suresi ve doluluk."""
    r = lam / mu
    q = [r ** n / math.factorial(n) if n < c else r ** n / (math.factorial(c) * c ** (n - c))
         for n in range(K + 1)]
    P0 = 1 / sum(q)
    P = [x * P0 for x in q]
    PK = P[K]                                   # sistem dolu olasiligi
    lam_eff = lam * (1 - PK)                    # iceri alinan gelis hizi
    Lq = sum((n - c) * P[n] for n in range(c, K + 1))
    return {
        "block_pct": 100 * PK,
        "Lq": Lq,
        "Wq_min": 60 * Lq / lam_eff if lam_eff > 0 else 0.0,   # Little yasasi
        "utilisation_pct": 100 * lam_eff / (c * mu),
    }


def estimate_from_days(days, P):
    """Simule edilen gunlerden sarj isteyen EV'lerin gelis hizini ve bir EV'nin
    cihazi ortalama isgal suresini tahmin et (geleneksel otoparkta EV cihazi
    ayrilana kadar tutar)."""
    dt = P["step_min"] / 60
    hours = P["close_hour"] - P["open_hour"]
    sph = 60 // P["step_min"]
    n_req, hold, per_hour = 0, [], [0] * hours
    for cars, N in days:
        for c in cars:
            if c.wants_charge:
                n_req += 1
                per_hour[min(c.arrival // sph, hours - 1)] += 1
                hold.append((c.departure - c.arrival) * dt)
    nd = len(days)
    return {
        "lambda_avg": n_req / nd / hours,              # EV / saat (gun ortalamasi)
        "lambda_peak": max(per_hour) / nd,             # en yogun saat
        "mean_hold_h": sum(hold) / max(1, len(hold)),  # ortalama isgal suresi (saat)
        "arrivals_per_hour": [x / nd for x in per_hour],
    }


def erlang_b_time_varying(c, arrivals_per_hour, mean_hold_h):
    """Zamana bagli versiyon (pointwise stationary approximation):
    Erlang-B'yi her saat o saatin gelis hiziyla uygula, gelis sayisiyla agirliklandir."""
    tot = sum(arrivals_per_hour)
    if tot <= 0:
        return 0.0
    return sum(l * erlang_b(c, l * mean_hold_h) for l in arrivals_per_hour) / tot


if __name__ == "__main__":
    # kucuk kontrol: Erlang-B(10, 5) = 0.01838
    print(round(erlang_b(10, 5), 5))