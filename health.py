import json
from urllib.request import urlopen
with urlopen("http://127.0.0.1:8000/health",timeout=4) as response:
    data = json.load(response)
    if data["status"] != "ok" or not all(data["capabilities"][k] for k in ("api_key_required","aruco","opencv","pdf")):
        raise SystemExit(1)
