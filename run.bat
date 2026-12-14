@echo off
cd /d "%~dp0"

rem ---- 1) Sanal ortam (ilk calistirmada bir kez) ----
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Sanal ortam olusturuluyor...
    python -m venv .venv 2>nul || py -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo HATA: Python bulunamadi. Python 3.10 veya yenisini kurup tekrar deneyin.
    pause
    exit /b 1
)

rem ---- 2) Kutuphaneler (hata olursa ekranda gosterir ve durur) ----
echo [2/3] Kutuphaneler kontrol ediliyor...
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo.
    echo HATA: Kutuphaneler kurulamadi. Yukaridaki mesaja bakin.
    echo Internet baglantisini kontrol edip run.bat dosyasini tekrar calistirin.
    pause
    exit /b 1
)

rem ---- 3) Sunucu ----
echo [3/3] Sunucu baslatiliyor: http://127.0.0.1:8000
echo        Durdurmak icin bu pencerede Ctrl + C
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep 3; Start-Process http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir app

pause