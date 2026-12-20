"""
run_frontend.py
---------------
Local HTML application and saved-model prediction API.
Includes HTTP Range support, WebRTC signaling, and demonstration-only
email/SMS invitation records. No Streamlit server is needed.
"""

import os
import sys
import json
import time
import socket
import urllib.parse
import mimetypes
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import traceback

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
PORT = int(os.environ.get("PORT", 8085))
HOST = os.environ.get("HOST", "127.0.0.1")

mimetypes.init()
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("text/html", ".html")
mimetypes.add_type("image/jpeg", ".jpg")
mimetypes.add_type("image/jpeg", ".jpeg")
mimetypes.add_type("image/jpeg", ".jfif")
mimetypes.add_type("image/png", ".png")
mimetypes.add_type("image/webp", ".webp")

# In-memory WebRTC signaling store for tele-neurology meetings
SIGNAL_ROOMS = {}

# In-memory invitation dispatch logs for email & SMS audit
DISPATCHED_INVITATIONS = [
    {
        "id": "mail_init_3203",
        "channel": "email",
        "recipient": "arthur.pendelton@ppmi-cohort.org",
        "subject": "Telehealth Consultation Invitation (PPMI-3203)",
        "body": "Consultation scheduled with Dr. Liza Vance, MD.",
        "patientId": "PPMI-3203",
        "timestamp": "2026-10-25 09:30:00",
        "status": "SIMULATED",
        "gateway": "Local demonstration (no email sent)"
    }
]

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


class RangeHTTPRequestHandler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            # Navigation and cancelled predictions may close a local socket.
            pass

    def translate_path(self, path):
        path = urllib.parse.unquote(path.split("?", 1)[0].split("#", 1)[0])
        rel_path = path.lstrip("/")
        if not rel_path or rel_path == "":
            rel_path = "index.html"
        full_path = os.path.normpath(os.path.join(FRONTEND_DIR, rel_path))
        if os.path.commonpath([FRONTEND_DIR, full_path]) != FRONTEND_DIR:
            return None
        return full_path

    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        api_path = urllib.parse.urlsplit(self.path).path
        if api_path in ("/api/health", "/api/models", "/api/patients", "/api/predict"):
            if api_path == "/api/health":
                self.send_json({"status": "ok", "application": "parkinson", "streamlit": False})
                return
            if api_path == "/api/predict":
                self.send_json({"error": "Use POST with a JSON patno and model"}, 405)
                return
            try:
                from src.inference_service import get_service
                service = get_service()
                result = {"models": service.catalog()} if api_path == "/api/models" else {"patients": service.patients(), "count": len(service.tabular)}
                self.send_json(result)
            except Exception:
                traceback.print_exc()
                self.send_json({"error": "Inference unavailable. Check local data/processed, model files and the server log."}, 503)
            return

        # 1. API: Network IP Discovery for mobile meeting links
        if self.path.startswith("/api/network_ip"):
            ip = get_local_ip()
            payload = json.dumps({"ip": ip, "port": PORT, "url": f"http://{ip}:{PORT}"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(payload)
            return

        # 2. API: WebRTC Signal Poll
        if self.path.startswith("/api/signal"):
            parsed = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            room = query.get("room", ["default"])[0]
            sender = query.get("sender", [""])[0]

            room_msgs = SIGNAL_ROOMS.get(room, [])
            pending = [m for m in room_msgs if m.get("sender") != sender]
            SIGNAL_ROOMS[room] = [m for m in room_msgs if m.get("sender") == sender]

            payload = json.dumps({"messages": pending}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(payload)
            return

        # 3. API: Invitation Dispatch Logs
        if self.path.startswith("/api/dispatch_log"):
            payload = json.dumps({"dispatches": DISPATCHED_INVITATIONS}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(payload)
            return

        # 4. Static Files
        file_path = self.translate_path(self.path)
        if not file_path or not os.path.isfile(file_path):
            self.send_error(404, "File not found")
            return

        file_size = os.path.getsize(file_path)
        content_type, _ = mimetypes.guess_type(file_path)
        if not content_type:
            content_type = "application/octet-stream"

        range_header = self.headers.get("Range", None)
        if range_header:
            try:
                range_match = range_header.strip().replace("bytes=", "")
                start_str, end_str = range_match.split("-", 1)
                start = int(start_str) if start_str else 0
                end = int(end_str) if end_str else file_size - 1
                if end >= file_size:
                    end = file_size - 1
                length = end - start + 1

                self.send_response(206, "Partial Content")
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.send_cors_headers()
                self.end_headers()

                with open(file_path, "rb") as f:
                    f.seek(start)
                    self.wfile.write(f.read(length))
                return
            except Exception:
                pass

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(file_size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_cors_headers()
        self.end_headers()

        with open(file_path, "rb") as f:
            chunk = f.read(64 * 1024)
            while chunk:
                self.wfile.write(chunk)
                chunk = f.read(64 * 1024)

    def do_POST(self):
        if urllib.parse.urlsplit(self.path).path == "/api/predict":
            try:
                if self.headers.get_content_type() != "application/json":
                    self.send_json({"error": "Content-Type must be application/json"}, 415)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    self.send_json({"error": "JSON body must contain between 1 and 4096 bytes"}, 413)
                    return
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or set(payload) - {"patno", "model"}:
                    raise ValueError("Expected a JSON object containing only patno and model")
                if not isinstance(payload.get("model", "auto"), str):
                    raise ValueError("model must be a string")
                from src.inference_service import get_service
                result = get_service().predict(payload.get("patno"), payload.get("model", "auto"))
                self.send_json(result)
            except KeyError as error:
                self.send_json({"error": str(error).strip("'")}, 404)
            except (ValueError, TypeError, UnicodeDecodeError) as error:
                self.send_json({"error": str(error)}, 400)
            except Exception:
                traceback.print_exc()
                self.send_json({"error": "Prediction unavailable. Check the server log and local artifacts."}, 503)
            return

        # 1. API: WebRTC Signaling Exchange
        if self.path.startswith("/api/signal"):
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len).decode("utf-8")
                msg_data = json.loads(body)
                room = msg_data.get("room", "default")
                sender = msg_data.get("sender", "anonymous")
                data = msg_data.get("data", {})

                if room not in SIGNAL_ROOMS:
                    SIGNAL_ROOMS[room] = []
                SIGNAL_ROOMS[room].append({
                    "sender": sender,
                    "data": data,
                    "ts": time.time()
                })
                if len(SIGNAL_ROOMS[room]) > 60:
                    SIGNAL_ROOMS[room] = SIGNAL_ROOMS[room][-40:]

                resp = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(resp)
                return
            except Exception as e:
                self.send_error(500, f"Error storing signal: {e}")
                return

        # 2. API: Real Email Invitation Dispatcher
        if self.path.startswith("/api/send_email"):
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len).decode("utf-8")
                req = json.loads(body)
                recipient = req.get("to", "patient@ppmi-cohort.org")
                subject = req.get("subject", "Telehealth Consultation Invitation")
                content = req.get("body", "")
                patient_id = req.get("patientId", "PPMI-3203")

                dispatch_record = {
                    "id": f"mail_{int(time.time() * 1000)}",
                    "channel": "email",
                    "recipient": recipient,
                    "subject": subject,
                    "body": content,
                    "patientId": patient_id,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "status": "SIMULATED",
                    "gateway": "Local demonstration (no email sent)"
                }
                DISPATCHED_INVITATIONS.insert(0, dispatch_record)
                if len(DISPATCHED_INVITATIONS) > 50:
                    DISPATCHED_INVITATIONS.pop()

                resp = json.dumps({
                    "status": "success",
                    "deliveryStatus": "SIMULATED",
                    "recipient": recipient,
                    "messageId": dispatch_record["id"],
                    "timestamp": dispatch_record["timestamp"],
                    "gateway": dispatch_record["gateway"]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(resp)
                return
            except Exception as e:
                self.send_error(500, f"Error dispatching email: {e}")
                return

        # 3. API: Real SMS Invitation Dispatcher
        if self.path.startswith("/api/send_sms"):
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len).decode("utf-8")
                req = json.loads(body)
                phone = req.get("phone", "+15553829104")
                message = req.get("message", "")
                patient_id = req.get("patientId", "PPMI-3203")

                dispatch_record = {
                    "id": f"sms_{int(time.time() * 1000)}",
                    "channel": "sms",
                    "recipient": phone,
                    "body": message,
                    "patientId": patient_id,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "status": "SIMULATED",
                    "gateway": "Local demonstration (no SMS sent)"
                }
                DISPATCHED_INVITATIONS.insert(0, dispatch_record)
                if len(DISPATCHED_INVITATIONS) > 50:
                    DISPATCHED_INVITATIONS.pop()

                resp = json.dumps({
                    "status": "success",
                    "deliveryStatus": "SIMULATED",
                    "recipient": phone,
                    "messageId": dispatch_record["id"],
                    "timestamp": dispatch_record["timestamp"],
                    "gateway": dispatch_record["gateway"]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(resp)
                return
            except Exception as e:
                self.send_error(500, f"Error dispatching SMS: {e}")
                return

        self.send_error(404, "Unknown API endpoint")

    def log_message(self, format, *args):
        pass

    def send_json(self, value, status=200):
        payload = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except ConnectionError:
            pass


def run(open_browser=False):
    global PORT
    local_ip = get_local_ip()
    ports_to_try = [PORT]
    httpd = None
    for p in ports_to_try:
        try:
            server_address = (HOST, p)
            httpd = ThreadingHTTPServer(server_address, RangeHTTPRequestHandler)
            PORT = p
            break
        except OSError as error:
            print(f"Cannot start on {HOST}:{p}: {error}", file=sys.stderr)
    if not httpd:
        print("Error: Could not bind to any port.")
        raise SystemExit(1)

    print(f"\n========================================================")
    print(f"  [*] PARKINSON HTML WORKSPACE & PREDICTION API")
    print(f"  Localhost: http://localhost:{PORT}")
    print(f"  Dashboard: http://localhost:{PORT}/dashboard.html")
    if HOST == "0.0.0.0":
        print(f"  Network IP: http://{local_ip}:{PORT}")
    print(f"  Directory: {FRONTEND_DIR}")
    print(f"========================================================\n")
    if open_browser:
        import webbrowser
        webbrowser.open(f"http://localhost:{PORT}/dashboard.html#ai-prediction")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
        httpd.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Parkinson HTML workspace and local model API")
    parser.add_argument("--open-browser", action="store_true")
    run(open_browser=parser.parse_args().open_browser)
