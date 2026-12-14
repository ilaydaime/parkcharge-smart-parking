# ParkCharge: Smart Parking and EV Charging Management

A prototype management system for a shopping-mall car park with EV chargers. It guides drivers to free spaces, lets them book a charger and shares a limited grid connection (100 kW) among charging vehicles. Results come from a parametric simulation of a 400-space car park with 10 chargers.

**Key result:** with the same 10 chargers, the SMART policy (laxity-based power sharing + waitlist + "charging complete" notifications) raises the share of EVs that get a charger from **80.4 % to 91.5 %** and delivers **+84 kWh/day**.

## Features

- **Simulation** of a full day in 5-minute steps, comparing 5 charging policies (UNC, FCFS, EQ, LLF, SMART)
- **Live view** of the car park with charger states and an event log
- **Reservations** with a 15-minute hold and 5-minute grace period
- **Driver app** prototype: free spaces, charge estimate, booking and check-in
- **Occupancy detection** in car park photos with YOLO11n
- **Capacity planning** with Erlang-B and M/M/c/K, validated against the simulation
- **MILP benchmark** (PuLP + CBC) for the optimal day-ahead schedule

## Tech stack

Python · FastAPI · PuLP / CBC · Ultralytics YOLO11n · HTML / CSS / JavaScript · Chart.js

## Run (Windows)

Requires Python 3.10+. Double-click `run.bat`; the app opens at `http://127.0.0.1:8000`.

Optional, for the Detection page:

```
.venv\Scripts\python -m pip install -r requirements-vision.txt
```

## Project structure

```
app/
├── main.py           # FastAPI server and API
├── vision.py         # YOLO vehicle detection
├── sim/
│   ├── core.py       # simulator, policies, reservations
│   ├── queueing.py   # Erlang-B, M/M/c/K
│   └── milp.py       # MILP model
└── static/
    └── index.html    # web interface
```
