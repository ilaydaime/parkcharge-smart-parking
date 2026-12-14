"""
Karma tamsayili dogrusal programlama (MILP) ile sarj cizelgeleme.

Gun oncesi (day-ahead), TAM BILGILI bir kiyas noktasi (benchmark): gunun butun
EV'lerini onceden bildigimizi varsayip hangi EV'lerin C cihazdan birini
alacagina ve her 15 dakikalik dilimde gucun nasil paylasilacagina karar verir.
Geleneksel otoparkta oldugu gibi cihaz alan EV, gelisinden ayrilisina kadar
cihazi tutar (bekleme listesi / bildirim YOK).

Kumeler ve parametreler
  V          sarj isteyen EV'ler,  K  zaman dilimleri (15 dk, dt = 0.25 saat)
  a_v, d_v   EV v'nin park ettigi ilk ve son+1 dilim
  E_v        istenen enerji (kWh),  pbar_v  maksimum sarj gucu (kW)
  C          cihaz sayisi,  Pmax  sebeke limiti (kW),  pi_k  k dilimindeki fiyat

Karar degiskenleri
  z_v  {0,1}   EV v bir cihaz aliyor mu
  p_vk >= 0    EV v'nin k dilimindeki sarj gucu (kW)
  s_v  {0,1}   EV v tam sarj oldu mu (sadece "satisfied" amacinda)

Kisitlar
  (1) sum_{k aninda parkta olan v} z_v <= C           her k icin
  (2) p_vk <= pbar_v * z_v                            her v, k icin
  (3) sum_v p_vk <= Pmax                              her k icin
  (4) dt * sum_k p_vk <= E_v                          her v icin
  (5) dt * sum_k p_vk >= 0.99 * E_v * s_v             her v icin ("satisfied")

Amaclar
  "energy":    max  10 * enerji - maliyet             (once enerji, sonra ucuzluk)
  "satisfied": max  1000 * sum s_v + enerji - 0.01 * maliyet   (once tam sarj olan surucu sayisi)

Park sureleri aralik oldugu icin (1) kisiti yeterli: secilen EV'ler sonradan
tek tek cihazlara atanabilir (aralik grafi boyama, assign_chargers).
"""
import time

import pulp

from .core import price

SLOT_STEPS = 3          # 5 dakikalik 3 simulator adimi = 15 dakikalik bir dilim


def build_and_solve(cars, n_steps, P, objective="energy", time_limit=30):
    dt = P["step_min"] * SLOT_STEPS / 60
    K = n_steps // SLOT_STEPS
    evs = [c for c in cars if c.wants_charge and c.request_kwh > 0
           and not (P.get("reservations") and c.reserved and c.no_show)]
    win = {}
    for c in evs:
        a = -(-c.arrival // SLOT_STEPS)                 # yukari yuvarla
        d = min(c.departure // SLOT_STEPS, K)
        win[c] = (a, d)
    slot_price = [price(k * SLOT_STEPS, P) for k in range(K)]

    m = pulp.LpProblem("ev_charging", pulp.LpMaximize)
    z = {c: pulp.LpVariable(f"z_{c.cid}", cat="Binary") for c in evs}
    p = {(c, k): pulp.LpVariable(f"p_{c.cid}_{k}", lowBound=0)
         for c in evs for k in range(*win[c])}
    energy = pulp.lpSum(dt * v for v in p.values())
    cost = pulp.lpSum(slot_price[k] * dt * p[c, k] for (c, k) in p)

    if objective == "satisfied":
        s = {c: pulp.LpVariable(f"s_{c.cid}", cat="Binary") for c in evs}
        m += 1000 * pulp.lpSum(s.values()) + energy - 0.01 * cost
        for c in evs:                                                    # (5)
            m += pulp.lpSum(dt * p[c, k] for k in range(*win[c])) >= 0.99 * c.request_kwh * s[c]
    else:
        m += 10 * energy - cost

    for k in range(K):                                                   # (1)
        parked_k = [z[c] for c in evs if win[c][0] <= k < win[c][1]]
        if len(parked_k) > P["chargers"]:
            m += pulp.lpSum(parked_k) <= P["chargers"]
    for (c, k), var in p.items():                                        # (2)
        m += var <= c.max_kw * z[c]
    for k in range(K):                                                   # (3)
        terms = [p[c, k] for c in evs if (c, k) in p]
        if terms:
            m += pulp.lpSum(terms) <= P["site_limit_kw"]
    for c in evs:                                                        # (4)
        m += pulp.lpSum(dt * p[c, k] for k in range(*win[c])) <= c.request_kwh

    t0 = time.time()
    status = m.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))   # CBC cozucu
    solve_s = time.time() - t0

    delivered = {c: sum(dt * (p[c, k].value() or 0) for k in range(*win[c])) for c in evs}
    got = {c: (z[c].value() or 0) > 0.5 for c in evs}
    load = [sum((p[c, k].value() or 0) for c in evs if (c, k) in p) for k in range(K)]
    total_cost = sum(slot_price[k] * dt * load[k] for k in range(K))
    tot = sum(delivered.values())
    metrics = {
        "requests": len(evs),
        "got_charger_pct": 100 * sum(got.values()) / max(1, len(evs)),
        "fulfilment_pct": 100 * tot / max(1e-9, sum(c.request_kwh for c in evs)),
        "satisfied_pct": 100 * sum(delivered[c] >= 0.99 * c.request_kwh for c in evs) / max(1, len(evs)),
        "delivered_kwh": tot,
        "peak_kw": max(load) if load else 0.0,
        "rel_cost": total_cost / max(1e-9, tot),
    }
    assignment = assign_chargers([c for c in evs if got[c]], win, P["chargers"])
    return {
        "status": pulp.LpStatus[status],
        "solve_seconds": round(solve_s, 3),
        "n_variables": len(m.variables()),
        "n_constraints": len(m.constraints),
        "metrics": metrics,
        "load_slots": [round(x, 2) for x in load],
        "slot_minutes": P["step_min"] * SLOT_STEPS,
        "schedule": [
            {"ev": c.cid, "charger": assignment.get(c),
             "arrival_slot": win[c][0], "departure_slot": win[c][1],
             "requested_kwh": round(c.request_kwh, 1), "delivered_kwh": round(delivered[c], 1)}
            for c in sorted(evs, key=lambda c: c.arrival) if got[c]
        ],
    }


def assign_chargers(chosen, win, n_chargers):
    """Aci gozlu aralik boyama: en erken gelen once, o ana kadar bosalmis herhangi bir cihaza."""
    free_at = [0] * n_chargers
    out = {}
    for c in sorted(chosen, key=lambda c: win[c][0]):
        for i in range(n_chargers):
            if free_at[i] <= win[c][0]:
                out[c] = i + 1
                free_at[i] = win[c][1]
                break
    return out