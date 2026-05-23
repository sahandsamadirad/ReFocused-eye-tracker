"""Flask server — serves the frontend, exposes gaze state + (optional) preview."""

import time

from flask import Flask, Response, jsonify, send_from_directory

from backend.main import get_gaze_service

app = Flask(__name__, static_folder="frontend", static_url_path="/static")
gaze = get_gaze_service()


@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/api/gaze/state")
def gaze_state():
    return jsonify(gaze.snapshot())


@app.route("/api/gaze/stream")
def gaze_stream():
    def gen():
        last = None
        while True:
            jpeg = gaze.latest_jpeg()
            if jpeg is not None and jpeg is not last:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                last = jpeg
            time.sleep(1 / 30)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    gaze.start()
    try:
        app.run(host="127.0.0.1", port=5050, debug=False, use_reloader=False)
    finally:
        gaze.stop()
