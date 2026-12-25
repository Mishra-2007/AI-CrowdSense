# AI CrowdSense (prototype)
1. Install Python 3.10-3.12.
2. In this folder:  pip install -r requirements.txt
3. Run:  python app.py            (webcam)
   or:   python app.py crowd.mp4  (video file)
4. Open http://127.0.0.1:8000

Set each zone's real floor area in ZONES at the top of app.py.
To test alerts with few people, set ZONES areas to 1.0.

Not included yet: Sarvam AI, login, maps, multiple cameras.
Limits: dense crowds are under-counted; the forecast is a simple trend line, not validated.
