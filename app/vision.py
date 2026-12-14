"""
Kamera ile doluluk tespiti (prototip).

Hazir egitilmis YOLO11n modeli (Ultralytics, COCO veri seti) yuklenen otopark
fotografindaki araclari bulur ve sayar. Bu, modulun ilk adimi; sonraki adim
modeli PKLot veri setiyle ince ayarlamak (fine-tuning) ve her park yerini
bos/dolu olarak siniflandirmak.

Agir kutuphane (ultralytics + PyTorch) istege bagli:
    pip install -r requirements-vision.txt
Uygulamanin geri kalani bu kutuphane olmadan da calisir.
"""
import base64
import io
import os
import tempfile

# COCO sinif numaralari: sadece araclari aliyoruz
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
_model = None


def available():
    """ultralytics kurulu mu?"""
    try:
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


def get_model():
    """Modeli ilk kullanimda bir kez yukle (agirliklar ilk seferde internetten iner, ~6 MB)."""
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO("yolo11n.pt")
    return _model


def detect(image_bytes, filename="upload.jpg", conf=0.25):
    if not available():
        return {"available": False,
                "message": "The vision module is not installed. Run: pip install -r requirements-vision.txt"}
    model = get_model()
    suffix = os.path.splitext(filename)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(image_bytes)
        path = f.name
    try:
        result = model.predict(path, conf=conf, classes=list(VEHICLE_CLASSES), verbose=False)[0]

        # kutulari cizilmis resmi JPEG'e cevir, tarayiciya base64 olarak gonder
        annotated = result.plot()                       # BGR numpy dizisi
        from PIL import Image
        img = Image.fromarray(annotated[..., ::-1])     # BGR -> RGB
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)

        boxes = []
        for b in result.boxes:
            x1, y1, x2, y2 = [round(float(v), 1) for v in b.xyxy[0]]
            boxes.append({"cls": VEHICLE_CLASSES.get(int(b.cls), "vehicle"),
                          "conf": round(float(b.conf), 2), "box": [x1, y1, x2, y2]})
        return {
            "available": True,
            "count": len(boxes),
            "by_class": {k: sum(1 for b in boxes if b["cls"] == k) for k in VEHICLE_CLASSES.values()},
            "boxes": boxes,
            "inference_ms": round(sum(result.speed.values()), 1),
            "image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
        }
    finally:
        os.unlink(path)