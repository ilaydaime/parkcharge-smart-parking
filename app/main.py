import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import vision
from app.sim import core, milp, queueing

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
MAX_DAYS = 60   # sunucuyu yormamak icin en fazla 60 gun

app = FastAPI(title="Smart Parking & EV Charging Demo")

# /static altindaki dosyalari (html, css, js) tarayiciya sunar
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    """Ana sayfa: index.html dosyasini dondurur."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    """Arka tarafin calistigini kontrol etmek icin basit bir uc nokta."""
    return {"status": "ok", "message": "Backend is running"}


@app.get("/api/defaults")
def defaults():
    """Sayfadaki kutulari doldurmak icin varsayilan parametreler."""
    return core.DEFAULT_PARAMS


@app.post("/api/simulate")
def simulate(params: dict):
    """Sayfadan gelen parametrelerle 5 politikayi calistirir."""
    P = core.merge_params(params)
    P["days"] = max(1, min(P["days"], MAX_DAYS))
    t0 = time.time()
    result = core.run(P)
    return {
        "params": P,
        "policies": core.POLICIES,
        "results": {pol: result[pol]["avg"] for pol in core.POLICIES},
        "load": {pol: result[pol]["load_avg"] for pol in core.POLICIES},
        "occupancy": result["FCFS"]["occupancy_avg"],
        "times": core.time_labels(P),
        "elapsed_s": round(time.time() - t0, 2),
    }


@app.post("/api/sensitivity")
def sensitivity(params: dict):
    """Sarj cihazi sayisi 6'dan 20'ye degisince FCFS ve SMART nasil etkileniyor?"""
    P = core.merge_params(params)
    P["days"] = max(1, min(P["days"], MAX_DAYS))
    t0 = time.time()
    counts = list(range(6, 21))
    rows = []
    for n in counts:
        Pn = dict(P, chargers=n)
        r = core.run(Pn, policies=["FCFS", "SMART"])
        rows.append({
            "chargers": n,
            "FCFS_got": r["FCFS"]["avg"]["got_charger_pct"],
            "SMART_got": r["SMART"]["avg"]["got_charger_pct"],
            "FCFS_kwh": r["FCFS"]["avg"]["delivered_kwh"],
            "SMART_kwh": r["SMART"]["avg"]["delivered_kwh"],
        })
    return {"rows": rows, "base_chargers": P["chargers"],
            "elapsed_s": round(time.time() - t0, 2)}


@app.post("/api/live")
def live(params: dict):
    """Tek bir gunu, tek bir politikayla, adim adim kaydederek calistirir."""
    policy = params.pop("policy", "SMART")
    day = int(params.pop("day", 1))           # 1..days
    P = core.merge_params(params)
    P["days"] = max(1, min(day, MAX_DAYS))     # sadece o gune kadar uret
    cars, N = core.generate_days(P)[-1]
    r = core.simulate_day(cars, N, policy, P, record=True)
    return {
        "policy": policy,
        "day": P["days"],
        "chargers": P["chargers"],
        "n_bays": max(0, P["spaces"] - P["chargers"]),
        "site_limit_kw": P["site_limit_kw"],
        "timeline": r["timeline"],
        "events": r["events"],
        "metrics": r["metrics"],
    }


RES_KEYS = ["got_charger_pct", "walkin_got_pct", "satisfied_pct", "delivered_kwh",
            "bookings", "booking_honoured_pct", "booking_cancelled", "held_empty_hours"]


@app.post("/api/reservations")
def reservations(params: dict):
    """Rezervasyon modulu: (1) acik/kapali karsilastirma, (2) tutma suresi x tolerans taramasi."""
    P = core.merge_params(params)
    P["days"] = max(1, min(P["days"], MAX_DAYS))
    t0 = time.time()

    # 1) ayni gunler, rezervasyon kapali ve acik
    off = core.run(dict(P, reservations=False), policies=["FCFS", "SMART"])
    on = core.run(dict(P, reservations=True), policies=["FCFS", "SMART"])
    compare = {}
    for pol in ["FCFS", "SMART"]:
        compare[pol] = {
            "off": {k: off[pol]["avg"].get(k) for k in RES_KEYS},
            "on": {k: on[pol]["avg"].get(k) for k in RES_KEYS},
        }

    # 2) SMART icin farkli tutma suresi / tolerans kombinasyonlari
    holds, graces = [0, 5, 10, 15, 20], [0, 5, 10]
    sweep = []
    for h in holds:
        for g in graces:
            r = core.run(dict(P, reservations=True, hold_min=h, grace_min=g), policies=["SMART"])
            a = r["SMART"]["avg"]
            sweep.append({"hold": h, "grace": g, **{k: a[k] for k in RES_KEYS}})

    return {"params": P, "compare": compare, "holds": holds, "graces": graces,
            "sweep": sweep, "elapsed_s": round(time.time() - t0, 2)}


# =================================================================
# Surucu uygulamasi (Driver App)
# Otopark durumu: SMART + rezervasyonlu simule edilmis bir gun.
# Rezervasyonlar sunucunun hafizasinda tutulur (sunucu kapaninca silinir).
# =================================================================
class Booking(BaseModel):
    plate: str
    start: str               # "HH:MM"
    duration_min: int = 60


class CheckIn(BaseModel):
    time: str                # aracin sensor tarafindan goruldugu saat


class EstimateRequest(BaseModel):
    now: str = "17:00"
    departure: str = "19:00"
    energy_kwh: float = 20.0
    onboard_kw: float = 11.0


DRIVER = {"day": None, "bookings": [], "next_id": 1}
RESERVABLE_CHARGERS = 3      # 10 cihazin 3'u rezervasyona acik, gerisi rezervasyonsuz gelenlere


def to_min(hhmm):
    """'18:05' -> 1085 dakika"""
    try:
        h, m = hhmm.split(":")
        h, m = int(h), int(m)
        assert 0 <= h < 24 and 0 <= m < 60
        return h * 60 + m
    except Exception:
        raise HTTPException(400, f"Invalid time '{hhmm}', use HH:MM")


def to_hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def driver_day():
    """Uygulamanin gosterdigi otopark durumu icin bir gunu bir kez simule et."""
    if DRIVER["day"] is None:
        P = core.merge_params({"reservations": True, "days": 1})
        cars, N = core.generate_days(P)[0]
        DRIVER["day"] = (P, core.simulate_day(cars, N, "SMART", P, record=True)["timeline"])
    return DRIVER["day"]


@app.get("/api/driver/status")
def driver_status(time: str = "17:00"):
    """Secilen saatte bos park yeri, bos sarj cihazi, bekleme listesi."""
    P, tl = driver_day()
    t = (to_min(time) - P["open_hour"] * 60) // P["step_min"]
    if t < 0 or t >= len(tl):
        return {"open": False,
                "message": f"The car park is open {P['open_hour']:02d}:00-{P['close_hour']:02d}:00"}
    s = tl[t]
    return {"open": True, "time": s["time"],
            "free_spaces": s["bays"].count("0"),
            "free_chargers": sum(1 for c in s["chargers"] if c[0] == "F"),
            "waitlist": s["waitlist"], "load_kw": s["load"],
            "site_limit_kw": P["site_limit_kw"]}


@app.post("/api/driver/estimate")
def driver_estimate(req: EstimateRequest):
    """Ayrilisa kadar ne kadar sarj olabilirim? (basit tahmin)"""
    P, tl = driver_day()
    now, dep = to_min(req.now), to_min(req.departure)
    hours = (dep - now) / 60
    if hours <= 0:
        raise HTTPException(400, "Departure must be after the current time.")
    t = max(0, min(len(tl) - 1, (now - P["open_hour"] * 60) // P["step_min"]))
    plugged = sum(1 for c in tl[t]["chargers"] if c[0] not in ("F", "R"))
    max_rate = min(req.onboard_kw, P["charger_kw"])
    share = P["site_limit_kw"] / (plugged + 1)        # limit, takili araclar + ben arasinda paylasilir
    rate = min(max_rate, share)
    kwh = min(req.energy_kwh, rate * hours)
    return {"max_rate_kw": max_rate, "expected_rate_kw": round(rate, 1), "hours": round(hours, 2),
            "expected_kwh": round(kwh, 1), "pct_of_request": round(100 * kwh / req.energy_kwh, 1),
            "full_charge_possible": kwh >= req.energy_kwh - 1e-6, "plugged_now": plugged}


@app.get("/api/driver/reservations")
def list_bookings():
    return DRIVER["bookings"]


@app.post("/api/driver/reservations", status_code=201)
def create_booking(b: Booking):
    P = core.merge_params({})
    start = to_min(b.start)
    end = start + max(15, b.duration_min)
    if start < P["open_hour"] * 60 or end > P["close_hour"] * 60:
        raise HTTPException(400, "Bookings must be within opening hours.")
    hold_from = start - P["hold_min"]                 # cihaz 15 dk once tutulur
    plate = b.plate.strip().upper()
    if not plate:
        raise HTTPException(400, "Plate is required.")

    def overlaps(x):
        return x["status"] in ("confirmed", "checked-in") and hold_from < x["end_m"] and x["hold_from_m"] < end

    if any(x["plate"] == plate and overlaps(x) for x in DRIVER["bookings"]):
        raise HTTPException(409, f"{plate} already has a booking at this time.")
    for ch in range(1, RESERVABLE_CHARGERS + 1):     # ilk musait rezervasyon cihazini ver
        if not any(x["charger"] == ch and overlaps(x) for x in DRIVER["bookings"]):
            bk = {"id": DRIVER["next_id"], "plate": plate, "charger": ch,
                  "start": to_hhmm(start), "end": to_hhmm(end), "hold_from": to_hhmm(hold_from),
                  "cancel_after": to_hhmm(start + P["grace_min"]), "status": "confirmed",
                  "start_m": start, "end_m": end, "hold_from_m": hold_from}
            DRIVER["next_id"] += 1
            DRIVER["bookings"].append(bk)
            return bk
    raise HTTPException(409, "All bookable chargers are taken at this time. "
                             "Try another time or join the waitlist on arrival.")


@app.post("/api/driver/reservations/{bid}/checkin")
def check_in(bid: int, req: CheckIn):
    """Doluluk sensoru araci gordu: tolerans icindeyse sarj baslar, degilse iptal."""
    P = core.merge_params({})
    bk = next((x for x in DRIVER["bookings"] if x["id"] == bid), None)
    if bk is None:
        raise HTTPException(404, "Booking not found.")
    if bk["status"] != "confirmed":
        raise HTTPException(400, f"Booking is already {bk['status']}.")
    t = to_min(req.time)
    if t > bk["start_m"] + P["grace_min"]:
        bk["status"] = "cancelled (late)"
        return {"booking": bk, "message": f"Arrived at {req.time}, after the {P['grace_min']}-minute grace period. "
                                          f"The booking was cancelled and charger C{bk['charger']} was released."}
    if t < bk["hold_from_m"]:
        return {"booking": bk, "message": f"Too early: charger C{bk['charger']} is held from {bk['hold_from']}. "
                                          "You can join the waitlist meanwhile."}
    bk["status"] = "checked-in"
    return {"booking": bk, "message": f"Sensor detected your car at {req.time}. "
                                      f"Charging on charger C{bk['charger']} has started."}


@app.delete("/api/driver/reservations/{bid}")
def delete_booking(bid: int):
    n = len(DRIVER["bookings"])
    DRIVER["bookings"] = [x for x in DRIVER["bookings"] if x["id"] != bid]
    if len(DRIVER["bookings"]) == n:
        raise HTTPException(404, "Booking not found.")
    return {"ok": True}


# =================================================================
# Kamera ile doluluk tespiti (YOLO)
# =================================================================
@app.get("/api/vision/status")
def vision_status():
    return {"available": vision.available()}


@app.post("/api/vision/detect")
async def vision_detect(file: UploadFile = File(...), conf: float = Form(0.25)):
    data = await file.read()
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(413, "Image too large (max 15 MB).")
    return vision.detect(data, file.filename or "upload.jpg", conf=max(0.05, min(conf, 0.95)))


# =================================================================
# Kapasite planlama (kuyruk modelleri)
# =================================================================
@app.post("/api/capacity")
def capacity(params: dict):
    """Kac sarj cihazi lazim? Erlang-B, zamana bagli Erlang-B, M/M/c/K ve simulasyon."""
    target = float(params.pop("target_block_pct", 5.0))       # hedef bloklanma %
    waiting = int(params.pop("waiting_places", 3))            # bekleme yeri (M/M/c/K)
    P = core.merge_params(params)
    P["days"] = max(1, min(P["days"], MAX_DAYS))
    t0 = time.time()

    days = core.generate_days(P)
    est = queueing.estimate_from_days(days, P)
    mu = 1 / est["mean_hold_h"]
    a = est["lambda_avg"] * est["mean_hold_h"]                # sunulan yuk (Erlang)

    rows = []
    for c in range(2, 26):
        mm = queueing.mmck(est["lambda_peak"], mu, c, c + max(0, waiting))
        row = {
            "chargers": c,
            "erlang_b_pct": 100 * queueing.erlang_b(c, a),
            "erlang_b_tv_pct": 100 * queueing.erlang_b_time_varying(c, est["arrivals_per_hour"], est["mean_hold_h"]),
            "mmck_block_pct": mm["block_pct"],
            "mmck_wait_min": mm["Wq_min"],
            "mmck_util_pct": mm["utilisation_pct"],
            "sim_block_pct": None,
        }
        if c % 2 == 0 and c <= 20:   # modeli dogrulamak icin simulasyon (FCFS = bekleme listesiz)
            r = core.run(dict(P, chargers=c), policies=["FCFS"])
            row["sim_block_pct"] = 100 - r["FCFS"]["avg"]["got_charger_pct"]
        rows.append(row)

    rec = next((r["chargers"] for r in rows if r["erlang_b_tv_pct"] <= target), None)
    rec_mm = next((r["chargers"] for r in rows if r["mmck_block_pct"] <= target), None)
    return {"estimates": est, "offered_load": a, "rows": rows,
            "recommended_conventional": rec, "recommended_waitlist": rec_mm,
            "target_block_pct": target, "waiting_places": waiting,
            "current_chargers": P["chargers"], "elapsed_s": round(time.time() - t0, 2)}


# =================================================================
# Optimizasyon (MILP): gunu onceden bilen en iyi plan ile politikalar
# =================================================================
@app.post("/api/milp")
def run_milp(params: dict):
    nd = int(params.pop("milp_days", 10))
    P = core.merge_params(params)
    nd = max(1, min(nd, 30))
    P["days"] = nd
    t0 = time.time()
    days = core.generate_days(P)
    keys = ["got_charger_pct", "fulfilment_pct", "satisfied_pct", "delivered_kwh", "peak_kw", "rel_cost"]
    names = ["FCFS", "LLF", "SMART", "MILP-energy", "MILP-satisfied"]
    rows = {n: {k: 0.0 for k in keys} for n in names}
    solve_s, day1 = [], {}
    for d, (cars, N) in enumerate(days):
        for pol in ("FCFS", "LLF", "SMART"):
            r = core.simulate_day(cars, N, pol, P)
            for k in keys:
                rows[pol][k] += r["metrics"][k] / nd
            if d == 0:
                day1[pol] = r["load"]
        for obj in ("energy", "satisfied"):
            r = milp.build_and_solve(cars, N, P, obj)
            solve_s.append(r["solve_seconds"])
            for k in keys:
                rows["MILP-" + obj][k] += r["metrics"][k] / nd
            if d == 0:
                day1["MILP-" + obj] = r
    return {
        "days": nd, "names": names, "rows": rows, "chargers": P["chargers"],
        "mean_solve_seconds": round(sum(solve_s) / len(solve_s), 3),
        "elapsed_s": round(time.time() - t0, 2),
        "times": core.time_labels(P),
        "open_hour": P["open_hour"], "close_hour": P["close_hour"],
        "site_limit_kw": P["site_limit_kw"],
        "day1": {
            "smart_load": day1["SMART"], "fcfs_load": day1["FCFS"],
            "milp": {obj: {k: day1["MILP-" + obj][k] for k in
                           ("status", "solve_seconds", "n_variables", "n_constraints",
                            "load_slots", "slot_minutes", "schedule")}
                     for obj in ("energy", "satisfied")},
        },
    }