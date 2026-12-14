"""
Akilli otopark ve EV sarj simulatoru (ara rapordaki model).

Zaman adimi 5 dakika, otopark 10:00-22:00 acik.
Her gun ayni rastgele gelislerle 5 politika karsilastirilir:
  UNC   - kontrolsuz: her arac tam guc, sebeke limiti yok
  FCFS  - ilk gelen ilk sarj olur (limit altinda)
  EQ    - limit tum araclar arasinda esit paylasilir
  LLF   - en az "bolluk" (laxity) olan araca once guc verilir
  SMART - LLF + bekleme listesi + "sarj bitti" bildirimi

Rezervasyon modulu (istege bagli, her politikayla calisir):
  sarj isteyen EV'lerin bir kismi onceden cihaz ayirtir. Cihaz, rezervasyon
  saatinden hold_min dakika once tutulmaya baslar; surucu rezervasyon
  saatinden grace_min dakika sonra hala gelmediyse rezervasyon iptal edilir.
"""
import math
import random
from dataclasses import dataclass

# ---------------------------------------------------------------
# 1) Parametreler (ara rapor Tablo 3.x ile ayni)
# ---------------------------------------------------------------
DEFAULT_PARAMS = {
    "spaces": 400,                 # toplam park yeri
    "chargers": 10,                # sarj cihazi sayisi
    "charger_kw": 22.0,            # cihaz basina maksimum guc
    "site_limit_kw": 100.0,        # otoparkin toplam sebeke limiti
    "open_hour": 10,
    "close_hour": 22,
    "cars_per_day": 1880,          # gunluk ortalama arac
    # 10:00 ... 21:00 arasi her saatin gelis agirligi
    "hourly_profile": [0.04, 0.06, 0.08, 0.08, 0.07, 0.07,
                       0.08, 0.10, 0.12, 0.12, 0.10, 0.08],
    "dwell_mean_h": 1.8,           # ortalama kalis suresi (saat)
    "dwell_sigma": 0.5,            # log-normal dagilim parametresi
    "ev_share": 0.06,              # araclarin %6'si elektrikli
    "charge_request_share": 0.60,  # EV'lerin %60'i sarj istiyor
    "onboard_kw": [7.4, 11.0, 22.0],   # aracin kabul edebildigi guc
    "onboard_mix": [0.30, 0.50, 0.20],
    "energy_min_kwh": 8.0,         # istenen enerji ~ U(8, 35) kWh
    "energy_max_kwh": 35.0,
    "release_prob": 0.50,          # SMART: bildirimden sonra aracini ceken surucu orani
    "release_delay_min": 10,       # ... ve kac dakika sonra cektigi
    "waitlist_accept_prob": 0.70,  # SMART: bekleme listesinden teklifi kabul eden oran
    "tariff": {"day": 1.00, "peak": 1.55},   # goreli elektrik fiyati
    "peak_start_hour": 17,
    "step_min": 5,
    "days": 30,
    "seed": 2026,
    # --- rezervasyon modulu ---
    "reservations": False,         # modul acik mi
    "reservation_share": 0.25,     # sarj isteyen EV'lerin %25'i rezervasyon yapar
    "hold_min": 15,                # cihaz rezervasyondan 15 dk once tutulur
    "grace_min": 5,                # 5 dk gecikme toleransi, sonra iptal
    "no_show_prob": 0.10,          # rezervasyon yapip hic gelmeyenler
    "late_mean_min": 1.0,          # gecikme ~ Normal(1, 6) dakika
    "late_sd_min": 6.0,
}

POLICIES = ["UNC", "FCFS", "EQ", "LLF", "SMART"]


# ---------------------------------------------------------------
# 2) Arac
# ---------------------------------------------------------------
@dataclass(eq=False)
class Car:
    cid: int
    arrival: int          # gelis adimi
    departure: int        # ayrilis adimi
    is_ev: bool
    wants_charge: bool
    max_kw: float = 0.0
    request_kwh: float = 0.0
    accept_draw: float = 1.0    # bekleme listesi teklifini kabul edecek mi
    release_draw: float = 1.0   # bildirimden sonra aracini cekecek mi
    # her politika calismasinda sifirlanan durum
    remaining: float = 0.0
    delivered: float = 0.0
    plugged: bool = False
    got_charger: bool = False
    plug_step: int = -1
    done_step: int = -1
    unplug_step: int = -1
    parked: bool = False
    charger: int = -1
    bay: int = -1         # normal park yeri (sadece animasyon icin)
    # rezervasyon bilgileri
    reserved: bool = False
    booked: int = -1      # rezervasyon saati (adim)
    no_show: bool = False


def steps_per_hour(P):
    return 60 // P["step_min"]


def n_steps(P):
    return (P["close_hour"] - P["open_hour"]) * steps_per_hour(P)


# ---------------------------------------------------------------
# 3) Bir gunun araclarini uret (Poisson gelis, log-normal kalis)
# ---------------------------------------------------------------
def generate_day(rng, P, day_index=0):
    sph = steps_per_hour(P)
    N = n_steps(P)
    weights = P["hourly_profile"]
    total_w = sum(weights)
    sigma = P["dwell_sigma"]
    mu = math.log(P["dwell_mean_h"]) - sigma ** 2 / 2
    cars, cid = [], 0
    for s in range(N):
        # bu 5 dakikada beklenen gelis sayisi
        lam = P["cars_per_day"] * weights[s // sph] / total_w / sph
        # Poisson(lam) sayi uret (Knuth yontemi)
        k, prod, L = 0, rng.random(), math.exp(-lam)
        while prod > L:
            k += 1
            prod *= rng.random()
        for _ in range(k):
            dwell_steps = max(1, round(rng.lognormvariate(mu, sigma) * sph))
            dep = min(s + dwell_steps, N)
            is_ev = rng.random() < P["ev_share"]
            wants = is_ev and rng.random() < P["charge_request_share"]
            car = Car(cid, s, dep, is_ev, wants)
            if wants:
                obc = rng.choices(P["onboard_kw"], weights=P["onboard_mix"])[0]
                car.max_kw = min(obc, P["charger_kw"])
                car.request_kwh = rng.uniform(P["energy_min_kwh"], P["energy_max_kwh"])
                car.accept_draw = rng.random()
                car.release_draw = rng.random()
            cars.append(car)
            cid += 1

    # Rezervasyonlar AYRI bir rastgele sayi akisiyla uretilir; boylece modul
    # kapaliyken gelisler raporla birebir ayni kalir.
    rrng = random.Random(P["seed"] * 7919 + day_index)
    for c in cars:
        c.booked = c.arrival
        r1, r2, r3 = rrng.random(), rrng.random(), rrng.gauss(P["late_mean_min"], P["late_sd_min"])
        if P["reservations"] and c.wants_charge and r1 < P["reservation_share"]:
            c.reserved = True
            c.no_show = r2 < P["no_show_prob"]
            # rezervasyon saati planlanan gelis; gercek gelis biraz gec/erken olabilir
            delay = round(r3 / P["step_min"])
            c.arrival = min(max(0, c.booked + delay), N - 1)
            c.departure = max(c.departure, c.arrival + 1)
    return cars, N


def generate_days(P):
    rng = random.Random(P["seed"])
    return [generate_day(rng, P, d) for d in range(P["days"])]


def price(step, P):
    hour = P["open_hour"] + step * P["step_min"] / 60
    return P["tariff"]["peak"] if hour >= P["peak_start_hour"] else P["tariff"]["day"]


# ---------------------------------------------------------------
# 4) Guc dagitimi (politikalarin kalbi)
# ---------------------------------------------------------------
def laxity(c, t, dt):
    """Bolluk = kalan sure - sarj icin gereken sure. Kucukse acil."""
    return (c.departure - t) * dt - c.remaining / c.max_kw


def allocate(policy, plugged, t, dt, limit):
    """Takili araclara {arac: guc_kW} dondurur."""
    need = [c for c in plugged if c.remaining > 1e-9]
    cap = {c: min(c.max_kw, c.remaining / dt) for c in need}

    if policy == "UNC":                       # limit yok, herkes tam guc
        return cap

    if policy == "EQ":                        # su doldurma: esit paylastir
        power, budget, active = {c: 0.0 for c in need}, limit, list(need)
        while active and budget > 1e-9:
            share = budget / len(active)
            nxt = []
            for c in active:
                give = min(share, cap[c] - power[c])
                power[c] += give
                budget -= give
                if cap[c] - power[c] > 1e-9:
                    nxt.append(c)
            if len(nxt) == len(active):
                break
            active = nxt
        return power

    if policy == "FCFS":                      # once takilan once alir
        order = sorted(need, key=lambda c: c.plug_step)
    else:                                     # LLF ve SMART: en acil once
        order = sorted(need, key=lambda c: laxity(c, t, dt))
    power, budget = {}, limit
    for c in order:
        power[c] = min(cap[c], budget)
        budget -= power[c]
    return power


# ---------------------------------------------------------------
# 5) Bir gunu simule et
# ---------------------------------------------------------------
def fmt_time(P, t):
    m = P["open_hour"] * 60 + t * P["step_min"]
    return f"{m // 60:02d}:{m % 60:02d}"


def simulate_day(cars, N, policy, P, record=False):
    """record=True ise canli gorunum icin her adimin durumunu da kaydeder."""
    dt = P["step_min"] / 60
    limit = float("inf") if policy == "UNC" else P["site_limit_kw"]
    smart = policy == "SMART"
    n_chg = P["chargers"]
    use_res = P["reservations"]
    hold_steps = math.ceil(P["hold_min"] / P["step_min"])
    grace_steps = P["grace_min"] // P["step_min"]

    for c in cars:                            # durumu sifirla
        c.remaining, c.delivered = c.request_kwh, 0.0
        c.plugged = c.got_charger = c.parked = False
        c.plug_step = c.done_step = c.unplug_step = -1
        c.charger = c.bay = -1

    by_arrival = {}
    for c in cars:
        if use_res and c.reserved and c.no_show:
            continue                          # rezervasyon yapti ama gelmiyor
        by_arrival.setdefault(c.arrival, []).append(c)

    # rezervasyon durumlari: pending -> queued -> holding -> honoured / cancelled
    bookings = sorted([c for c in cars if c.reserved], key=lambda c: c.booked) if use_res else []
    res_state = {c: "pending" for c in bookings}
    res_charger = {}                          # rezervasyon -> tutulan cihaz
    res_queue = []                            # cihaz tutulmayi bekleyen rezervasyonlar
    held_empty_steps = 0

    charger_car = [None] * n_chg              # her cihazda takili arac
    charger_hold = [None] * n_chg             # her cihazi tutan rezervasyon
    parked, waitlist = set(), []
    load, occupancy = [], []
    cost, idle_steps, turned_away = 0.0, 0, 0

    # --- canli gorunum icin: normal park yerleri ve olay gunlugu ---
    n_normal = max(0, P["spaces"] - n_chg)
    free_bays = list(range(n_normal))
    bay_rng = random.Random(P["seed"] + len(cars))   # sonuclari ETKILEMEZ
    timeline, events = [], []

    def log(t, msg):
        if record and len(events) < 600:
            events.append({"t": fmt_time(P, t), "msg": msg})

    def take_bay(c):
        if free_bays:
            k = bay_rng.randrange(len(free_bays))
            free_bays[k], free_bays[-1] = free_bays[-1], free_bays[k]
            c.bay = free_bays.pop()

    def free_bay(c):
        if c.bay >= 0:
            free_bays.append(c.bay)
        c.bay = -1

    def plug(c, idx, t, why=""):
        charger_car[idx] = c
        charger_hold[idx] = None
        c.plugged = c.got_charger = True
        c.plug_step, c.charger = t, idx
        free_bay(c)
        log(t, f"EV #{c.cid} plugged into charger C{idx + 1}{why}")

    def unplug(c):
        charger_car[c.charger] = None
        c.plugged = False
        c.charger = -1

    def free_chargers():
        # bos VE rezervasyon icin tutulmayan cihazlar
        return [i for i in range(n_chg) if charger_car[i] is None and charger_hold[i] is None]

    for t in range(N):
        # (i) ayrilan araclar
        for c in [c for c in parked if c.departure <= t]:
            parked.discard(c)
            c.parked = False
            if c.plugged:
                unplug(c)
            free_bay(c)
        waitlist = [c for c in waitlist if c.parked]
        # SMART: bildirime uyup aracini ceken suruculer cihazi bosaltir
        if smart:
            for i in range(n_chg):
                c = charger_car[i]
                if c is not None and c.unplug_step == t:
                    unplug(c)
                    take_bay(c)
                    log(t, f"EV #{c.cid} moved after notification, charger C{i + 1} is free")

        # (ii-a) rezervasyonlar: geciken iptal, zamani gelen icin cihaz tut
        if use_res:
            for b in bookings:
                st = res_state[b]
                if st in ("pending", "queued", "holding") and t > b.booked + grace_steps and not b.parked:
                    res_state[b] = "cancelled"
                    if b in res_queue:
                        res_queue.remove(b)
                    if b in res_charger:
                        charger_hold[res_charger.pop(b)] = None
                    log(t, f"Booking of EV #{b.cid} ({fmt_time(P, b.booked)}) cancelled: no arrival within grace period")
                elif st == "pending" and t >= b.booked - hold_steps:
                    res_state[b] = "queued"
                    res_queue.append(b)
            for b in list(res_queue):
                fc = free_chargers()
                if not fc:
                    break
                charger_hold[fc[0]] = b
                res_charger[b] = fc[0]
                res_state[b] = "holding"
                res_queue.remove(b)
                log(t, f"Charger C{fc[0] + 1} held for booking of EV #{b.cid} at {fmt_time(P, b.booked)}")

        # (ii-b) gelen araclar
        for c in by_arrival.get(t, []):
            if len(parked) >= P["spaces"]:
                turned_away += 1
                continue
            parked.add(c)
            c.parked = True
            if not c.wants_charge:
                take_bay(c)
                continue
            if use_res and c.reserved and res_state.get(c) in ("pending", "queued", "holding"):
                if c in res_charger:                       # cihazi hazir
                    plug(c, res_charger.pop(c), t, " (booked)")
                    res_state[c] = "honoured"
                    continue
                fc = free_chargers()
                if fc:
                    if c in res_queue:
                        res_queue.remove(c)
                    plug(c, fc[0], t, " (booked)")
                    res_state[c] = "honoured"
                    continue
                take_bay(c)                                # ilk bosalan cihaz onun
                res_state[c] = "queued"
                if c not in res_queue:
                    res_queue.insert(0, c)
                continue
            fc = free_chargers()
            if fc:
                plug(c, fc[0], t)
            else:
                take_bay(c)
                if smart:
                    waitlist.append(c)
                    log(t, f"EV #{c.cid} joined the waitlist (position {len(waitlist)})")
                else:
                    log(t, f"EV #{c.cid} found no free charger")

        # rezervasyonlu ve gelmis araclar ilk bosalan cihazi alir
        if use_res:
            for b in list(res_queue):
                if b.parked:
                    fc = free_chargers()
                    if not fc:
                        break
                    res_queue.remove(b)
                    plug(b, fc[0], t, " (booked)")
                    res_state[b] = "honoured"

        # (iii) SMART: bosalan cihazi bekleme listesindekine teklif et
        if smart:
            while waitlist:
                fc = free_chargers()
                if not fc:
                    break
                c = waitlist.pop(0)
                if c.accept_draw < P["waitlist_accept_prob"]:
                    plug(c, fc[0], t, " (from waitlist)")
                else:
                    log(t, f"EV #{c.cid} declined the waitlist offer")

        # (iv) guc dagitimi ve enerji aktarimi
        plugged = [c for c in charger_car if c is not None]
        power = allocate(policy, plugged, t, dt, limit)
        total = 0.0
        for c, p in power.items():
            e = p * dt
            c.remaining = max(0.0, c.remaining - e)
            c.delivered += e
            total += p
            if c.remaining <= 1e-9 and c.done_step < 0:
                c.done_step = t
                if smart:
                    log(t, f"'Charging complete' notification sent to EV #{c.cid}")
                    if c.release_draw < P["release_prob"]:
                        c.unplug_step = t + 1 + P["release_delay_min"] // P["step_min"]

        # (v) kayitlar
        idle_steps += sum(1 for c in plugged if c.remaining <= 1e-9)
        held_empty_steps += sum(1 for h in charger_hold if h is not None)
        cost += price(t, P) * total * dt
        load.append(round(total, 2))
        occupancy.append(len(parked))
        if record:
            # her cihaz: [durum, guc kW, sarj %]
            # F=bos, R=rezervasyon icin tutuluyor, C=sarj ediyor,
            # W=bekliyor (limit), I=bitti ama takili
            chg = []
            for i in range(n_chg):
                c = charger_car[i]
                if c is None:
                    chg.append(["R" if charger_hold[i] is not None else "F", 0, 0])
                else:
                    soc = 100 * c.delivered / c.request_kwh
                    state = "C" if power.get(c, 0) > 1e-6 else ("I" if c.remaining <= 1e-9 else "W")
                    chg.append([state, round(power.get(c, 0.0), 1), round(soc)])
            bays = bytearray(b"0" * n_normal)
            for c in parked:
                if c.bay >= 0:
                    bays[c.bay] = ord("1")
            timeline.append({"time": fmt_time(P, t), "chargers": chg, "bays": bays.decode(),
                             "load": round(total, 1), "parked": len(parked),
                             "waitlist": len(waitlist)})

    # gunun performans olcutleri
    req = [c for c in cars if c.wants_charge and not (use_res and c.reserved and c.no_show)]
    delivered = sum(c.delivered for c in req)
    walkins = [c for c in req if not c.reserved]    # rezervasyonsuz gelenler
    metrics = {
        "requests": len(req),
        "got_charger_pct": 100 * sum(c.got_charger for c in req) / max(1, len(req)),
        "fulfilment_pct": 100 * delivered / max(1e-9, sum(c.request_kwh for c in req)),
        "satisfied_pct": 100 * sum(c.delivered >= 0.99 * c.request_kwh for c in req) / max(1, len(req)),
        "delivered_kwh": delivered,
        "peak_kw": max(load),
        "minutes_above": P["step_min"] * sum(1 for x in load if x > P["site_limit_kw"] + 1e-6),
        "idle_hours": idle_steps * dt,
        "rel_cost": cost / max(1e-9, delivered),
        "turned_away": turned_away,
        "walkin_got_pct": 100 * sum(c.got_charger for c in walkins) / max(1, len(walkins)),
    }
    if use_res:
        nb = len(bookings)
        metrics.update({
            "bookings": nb,
            "booking_honoured_pct": 100 * sum(res_state[b] == "honoured" for b in bookings) / max(1, nb),
            "booking_cancelled": sum(res_state[b] == "cancelled" for b in bookings),
            "held_empty_hours": held_empty_steps * dt,
        })
    out = {"metrics": metrics, "load": load, "occupancy": occupancy}
    if record:
        out["timeline"] = timeline
        out["events"] = events
    return out


# ---------------------------------------------------------------
# 6) Tum politikalari N gun boyunca calistir, ortalamalari al
# ---------------------------------------------------------------
def run(P, policies=POLICIES):
    days = generate_days(P)      # tum politikalar AYNI gunleri gorur
    out = {}
    for pol in policies:
        per_day = [simulate_day(cars, N, pol, P) for cars, N in days]
        keys = per_day[0]["metrics"].keys()
        avg = {k: sum(r["metrics"][k] for r in per_day) / len(per_day) for k in keys}
        avg["max_peak_kw"] = max(r["metrics"]["peak_kw"] for r in per_day)
        steps = len(per_day[0]["load"])
        out[pol] = {
            "avg": avg,
            "load_avg": [sum(r["load"][s] for r in per_day) / len(per_day) for s in range(steps)],
            "occupancy_avg": [sum(r["occupancy"][s] for r in per_day) / len(per_day) for s in range(steps)],
        }
    return out


def merge_params(overrides):
    """Varsayilan parametrelerin uzerine sayfadan gelenleri yazar."""
    P = dict(DEFAULT_PARAMS)
    P["tariff"] = dict(DEFAULT_PARAMS["tariff"])
    for k, v in (overrides or {}).items():
        if k in P and k != "tariff":
            P[k] = v
    for k in ("chargers", "spaces", "days", "seed", "hold_min", "grace_min"):
        P[k] = int(P[k])
    P["reservations"] = bool(P["reservations"])
    return P


def time_labels(P):
    return [fmt_time(P, t) for t in range(n_steps(P))]


# Dosya tek basina calistirilirsa rapordaki tabloyu yazdir
if __name__ == "__main__":
    import time
    P = merge_params({})
    t0 = time.time()
    res = run(P)
    print(f"{P['days']} gun, {time.time() - t0:.2f} sn\n")
    print(f"{'Politika':8} {'Cihaz %':>8} {'Tam sarj %':>11} {'kWh/gun':>9} {'Tepe kW':>8} {'Limit ustu dk':>14}")
    for pol in POLICIES:
        a = res[pol]["avg"]
        print(f"{pol:8} {a['got_charger_pct']:8.1f} {a['satisfied_pct']:11.1f} "
              f"{a['delivered_kwh']:9.1f} {a['max_peak_kw']:8.1f} {a['minutes_above']:14.1f}")