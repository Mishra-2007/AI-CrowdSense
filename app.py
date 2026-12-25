"""AI CrowdSense prototype.  Run:  python app.py  (webcam)  or  python app.py crowd.mp4"""
import sys, time, threading, sqlite3
from collections import deque
import cv2, numpy as np, uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse, Response
from ultralytics import YOLO

# Edit these for your camera view. Area = real floor area of each third, in m².
ZONES = [("Left", 20.0), ("Centre", 20.0), ("Right", 20.0)]
WARN, DANGER = 1.0, 2.0      # people per m² (demo values, not safety standards)
EVERY_N = 3                  # run AI on every 3rd frame to save compute
AHEAD = 30                   # forecast horizon in seconds

source = sys.argv[1] if len(sys.argv) > 1 else 0
model = YOLO("yolov8n.pt")   # downloads once on first run
db = sqlite3.connect("history.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS readings(time TEXT, zone TEXT, people INT, density REAL, level TEXT)")
lock = threading.Lock()
state = {"jpeg": None, "stats": {"status": "Starting", "zones": [], "alerts": []}}
alerts = deque(maxlen=10)
COLORS = {"Low": (80, 170, 60), "Moderate": (0, 190, 240), "High": (50, 50, 220)}

def level(d):
    return "High" if d >= DANGER else "Moderate" if d >= WARN else "Low"

def forecast(points):
    """Straight-line trend over recent totals. None until 10 s of data."""
    if len(points) < 2 or points[-1][0] - points[0][0] < 10:
        return None
    t, c = np.array(points).T
    slope, base = np.polyfit(t - t[-1], c, 1)
    return max(0, round(base + slope * AHEAD))

def worker():
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    history, previous, boxes, ms, n, last_save = deque(), {}, [], 0, 0, 0
    while True:
        start = time.time()
        ok, frame = cap.read()
        if not ok:
            if source != 0 and n:          # loop the video
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            with lock:
                state["stats"]["status"] = "Cannot read the camera or video"
            return
        h, w = frame.shape[:2]
        if n % EVERY_N == 0:
            t0 = time.time()
            result = model(frame, classes=[0], conf=0.3, verbose=False)[0]
            ms = round((time.time() - t0) * 1000)
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        n += 1
        counts = [0] * len(ZONES)
        for x1, y1, x2, y2 in boxes:       # the box centre decides the zone
            counts[min(int((x1 + x2) / 2 / w * len(ZONES)), len(ZONES) - 1)] += 1
        zones, overlay = [], frame.copy()
        for i, ((name, area), c) in enumerate(zip(ZONES, counts)):
            d = c / area
            lv = level(d)
            zones.append({"name": name, "people": c, "density": round(d, 2), "level": lv})
            cv2.rectangle(overlay, (i * w // len(ZONES), 0), ((i + 1) * w // len(ZONES), h), COLORS[lv], -1)
            if lv == "High" and previous.get(name) != "High":
                alerts.appendleft(f"{time.strftime('%H:%M:%S')}  {name}: {c} people. Check entry flow.")
            previous[name] = lv
        frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        total, now = sum(counts), time.time()
        history.append((now, total))
        while now - history[0][0] > 60:
            history.popleft()
        if now - last_save >= 5:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            db.executemany("INSERT INTO readings VALUES(?,?,?,?,?)",
                           [(stamp, z["name"], z["people"], z["density"], z["level"]) for z in zones])
            db.commit()
            last_save = now
        jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
        with lock:
            state["jpeg"] = jpeg
            state["stats"] = {"status": "Live", "total": total, "zones": zones,
                              "forecast": forecast(history), "ms": ms, "alerts": list(alerts)}
        time.sleep(max(0, 1 / fps - (time.time() - start)))

app = FastAPI()

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.get("/stats")
def stats():
    with lock:
        return state["stats"]

@app.get("/video")
def video():
    def frames():
        while True:
            with lock:
                jpeg = state["jpeg"]
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(0.07)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/history.csv")
def export():
    rows = db.execute("SELECT * FROM readings").fetchall()
    text = "time,zone,people,density,level\n" + "".join(",".join(map(str, r)) + "\n" for r in rows)
    return Response(text, media_type="text/csv")

if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
