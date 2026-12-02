from __future__ import annotations

import json
import queue
import socket
import sys
import threading
import time
import tkinter as tk
from typing import Dict, List, Tuple

HOST = "127.0.0.1"
PORT = 8765


# ---------------------------
# Server (TCP + newline JSON)
# ---------------------------
state_lock = threading.Lock()
clients_lock = threading.Lock()

STATE: Dict[str, bool] = {"led1": False, "led2": False, "led3": False}
CLIENTS: List[socket.socket] = []

# Events for the HMI's event list: (time, kind, client port, text). kind is "info" or "error".
EVENTS: "queue.Queue[Tuple[str, str, int, str]]" = queue.Queue()
SERVER_ERROR: List[str] = []


def _event(kind: str, addr: Tuple[str, int], text: str) -> None:
    EVENTS.put((time.strftime("%H:%M:%S"), kind, addr[1], text))


def _send_json(sock: socket.socket, obj: dict) -> None:
    sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))


def _broadcast_state() -> None:
    with state_lock:
        msg = {"type": "state", **STATE}

    dead: List[socket.socket] = []
    with clients_lock:
        for c in CLIENTS:
            try:
                _send_json(c, msg)
            except OSError:
                dead.append(c)

        for d in dead:
            try:
                CLIENTS.remove(d)
            except ValueError:
                pass
            try:
                d.close()
            except OSError:
                pass


def _reject(conn: socket.socket, addr: Tuple[str, int], message: str) -> None:
    _event("error", addr, "REJECTED: " + message)
    _send_json(conn, {"type": "error", "message": message})


def _handle_client(conn: socket.socket, addr: Tuple[str, int]) -> None:
    with clients_lock:
        CLIENTS.append(conn)
    _event("connect", addr, "connected")

    # send initial state
    try:
        _broadcast_state()
    except Exception:
        pass

    f = conn.makefile("r", encoding="utf-8", newline="\n")
    try:
        for line in f:
            line = line.strip()
            if not line:
                continue
            _event("rx", addr, "")

            try:
                msg = json.loads(line)
                if not isinstance(msg, dict):
                    raise ValueError("Message must be a JSON object")
            except Exception as e:
                try:
                    _reject(conn, addr, f"Bad JSON: {e}")
                except OSError:
                    break
                continue

            mtype = msg.get("type")
            if mtype == "get":
                with state_lock:
                    _send_json(conn, {"type": "state", **STATE})

            elif mtype == "set":
                # require all keys for simplicity
                if not all(k in msg for k in ("led1", "led2", "led3")):
                    _reject(conn, addr, "set requires led1, led2, led3")
                    continue
                if not all(isinstance(msg[k], bool) for k in ("led1", "led2", "led3")):
                    _reject(conn, addr, "led1/2/3 must be booleans")
                    continue

                with state_lock:
                    STATE["led1"] = msg["led1"]
                    STATE["led2"] = msg["led2"]
                    STATE["led3"] = msg["led3"]
                _event("info", addr, "set  " + "   ".join(
                    "%s=%s" % (k.upper(), "ON" if msg[k] else "OFF") for k in ("led1", "led2", "led3")))

                _broadcast_state()

            else:
                _reject(conn, addr, f"Unknown type: {mtype!r}")

    except Exception:
        pass
    finally:
        try:
            f.close()
        except Exception:
            pass

        with clients_lock:
            if conn in CLIENTS:
                CLIENTS.remove(conn)

        try:
            conn.close()
        except OSError:
            pass
        _event("disconnect", addr, "disconnected")


def start_server(stop_event: threading.Event, server_ready: threading.Event) -> None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if sys.platform.startswith("win"):
                # SO_REUSEADDR on Windows would let two lamp boards share the port silently
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((HOST, PORT))
            s.listen()

            server_ready.set()  # signal that we're listening

            print(f"LED Server running on {HOST}:{PORT}")
            s.settimeout(0.5)

            while not stop_event.is_set():
                try:
                    conn, addr = s.accept()
                except socket.timeout:
                    continue
                t = threading.Thread(target=_handle_client, args=(conn, addr), daemon=True)
                t.start()

    except OSError as e:
        # Common: [Errno 98] Address already in use (Linux/macOS) or WinError 10048 (Windows)
        print(f"[SERVER ERROR] Could not start server on {HOST}:{PORT}: {e}")
        SERVER_ERROR.append(str(e))
        server_ready.set()  # unblock main so it can exit gracefully


# ---------------------------
# Tkinter HMI
# ---------------------------
def _client_send(sock: socket.socket, lock: threading.Lock, obj: dict) -> None:
    with lock:
        _send_json(sock, obj)


# Everything is drawn on one canvas in a fixed 900 x 620 layout that scales
# with the window, so the panel looks the same on Windows, macOS and Linux.
VW, VH = 900, 620
C = {
    "bezel": "#25292d", "bezel_edge": "#3a3f45", "bezel_text": "#aab2ba",
    "screen": "#d5d8db", "header": "#3b4652", "header_text": "#f1f3f5",
    "plate": "#e7e9eb", "plate_edge": "#9aa2aa", "plate_head": "#c5cad0",
    "text": "#1f2429", "dim": "#5d666f", "field": "#f7f8f9", "field_edge": "#8a939c",
    "lamp_on": "#27d466", "lamp_on_dark": "#12813b", "lamp_off": "#474e55",
    "ring_outer": "#7f878f", "ring_inner": "#c9ced3",
    "btn_on": "#2f9e44", "btn_off": "#c92a2a", "alarm": "#c92a2a", "alarm_bg": "#fbe1e1",
    "ok": "#2f9e44",
}
LAMPS = (("led1", "H1", "LED 1"), ("led2", "H2", "LED 2"), ("led3", "H3", "LED 3"))


def blend(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(x + (y - x) * t) for x, y in zip(a, b))


class LampServerHMI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Lamp Board (Server + HMI)")
        self.geometry("900x620")
        self.minsize(600, 420)
        self.configure(bg=C["bezel"])

        self.sock = socket.create_connection((HOST, PORT), timeout=5)
        self.sock.settimeout(None)  # important: make reads block forever (no TimeoutError)
        self.sock_lock = threading.Lock()
        self.hmi_port = self.sock.getsockname()[1]

        self.in_q: "queue.Queue[dict]" = queue.Queue()
        self.state = {"led1": False, "led2": False, "led3": False}
        self.connected = True
        self.events: List[Tuple[str, str, str, str]] = []   # time, kind, source, text
        self.clients = 0
        self.rx = 0
        self.last_rx = 0.0
        self.last_error = 0.0
        self.pressed = None
        self.hot: List[Tuple[float, float, float, float, str, bool]] = []

        self.canvas = tk.Canvas(self, bg=C["bezel"], highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Configure>", lambda e: self._draw())

        if SERVER_ERROR:
            self._add_event("error", "Server", "Could not start server: " + SERVER_ERROR[0])

        threading.Thread(target=self._reader_thread, daemon=True).start()

        # request initial state
        _client_send(self.sock, self.sock_lock, {"type": "get"})

        self.after(50, self._ui_tick)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _reader_thread(self) -> None:
        f = self.sock.makefile("r", encoding="utf-8", newline="\n")
        try:
            while True:
                try:
                    line = f.readline()
                except TimeoutError:
                    continue  # just try again

                if not line:
                    break

                line = line.strip()
                if not line:
                    continue

                try:
                    msg = json.loads(line)
                    if isinstance(msg, dict):
                        self.in_q.put(msg)
                except Exception:
                    pass
        finally:
            self.in_q.put({"type": "_closed"})
            try:
                f.close()
            except Exception:
                pass

    def _set_led(self, key: str, value: bool) -> None:
        self.state[key] = value
        try:
            _client_send(self.sock, self.sock_lock, {"type": "set", **self.state})
        except OSError:
            self.connected = False

    def _add_event(self, kind: str, source: str, text: str) -> None:
        self.events.append((time.strftime("%H:%M:%S"), kind, source, text))
        del self.events[:-50]

    def _ui_tick(self) -> None:
        while True:
            try:
                msg = self.in_q.get_nowait()
            except queue.Empty:
                break

            if msg.get("type") == "state":
                for key, _, _ in LAMPS:
                    self.state[key] = bool(msg.get(key, False))
            elif msg.get("type") == "_closed":
                self.connected = False
                self._add_event("error", "HMI", "Connection to the server lost")

        while True:
            try:
                stamp, kind, port, text = EVENTS.get_nowait()
            except queue.Empty:
                break
            own = port == self.hmi_port
            source = "HMI panel" if own else "Client :%d" % port
            if kind == "connect":
                if not own:
                    self.clients += 1
                    self._add_event("info", source, "Client connected")
            elif kind == "disconnect":
                if not own:
                    self.clients = max(0, self.clients - 1)
                    self._add_event("info", source, "Client disconnected")
            elif kind == "rx":
                if not own:
                    self.rx += 1
                    self.last_rx = time.monotonic()
            else:
                if kind == "error":
                    self.last_error = time.monotonic()
                self.events.append((stamp, kind, source, text))
                del self.events[:-50]

        self._draw()
        self.after(100, self._ui_tick)

    # -- drawing -------------------------------------------------------------

    def _draw(self) -> None:
        c = self.canvas
        W, H = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        s = min(W / VW, H / VH)
        ox, oy = (W - VW * s) / 2, (H - VH * s) / 2
        self.tf = (s, ox, oy)
        c.delete("all")
        self.hot = []

        def R(x0, y0, x1, y1, **kw):
            kw.setdefault("width", 0)
            return c.create_rectangle(ox + x0 * s, oy + y0 * s, ox + x1 * s, oy + y1 * s, **kw)

        def O(cx, cy, r, **kw):
            kw.setdefault("width", 0)
            return c.create_oval(ox + (cx - r) * s, oy + (cy - r) * s, ox + (cx + r) * s, oy + (cy + r) * s, **kw)

        def T(x, y, text, size=11, bold=False, mono=False, **kw):
            family = "Courier" if mono else "Helvetica"
            font = (family, -max(8, int(size * s)), "bold" if bold else "normal")
            return c.create_text(ox + x * s, oy + y * s, text=text, font=font, **kw)

        now = time.monotonic()

        # device bezel with module status LEDs
        R(4, 4, VW - 4, VH - 4, fill=C["bezel"], outline=C["bezel_edge"], width=max(1, int(2 * s)))
        T(34, 27, "LAMP BOARD", 13, True, fill=C["bezel_text"], anchor="w")
        T(162, 27, "HMI  /  JSON SERVER", 10, fill="#6f7880", anchor="w")
        leds = (("RUN", C["ok"] if self.connected and not SERVER_ERROR else "#3a3f45"),
                ("COMM", "#f2b705" if now - self.last_rx < 0.25 else "#3a3f45"),
                ("ERR", C["alarm"] if (now - self.last_error < 3 or SERVER_ERROR or not self.connected)
                 else "#3a3f45"))
        for i, (label, colour) in enumerate(leds):
            x = 690 + i * 64
            O(x, 27, 6, fill=colour, outline="#15181b", width=1)
            T(x + 12, 27, label, 9, True, fill=C["bezel_text"], anchor="w")

        # screen
        R(30, 50, VW - 30, VH - 30, fill=C["screen"], outline="#111417", width=max(1, int(3 * s)))
        R(30, 50, VW - 30, 92, fill=C["header"])
        T(48, 71, "Lamp Board", 15, True, fill=C["header_text"], anchor="w")
        T(170, 71, "|   Overview", 12, fill="#b7c0c8", anchor="w")
        if self.connected and not SERVER_ERROR:
            status, colour = "ONLINE  %s:%d" % (HOST, PORT), "#8ce99a"
        else:
            status, colour = "OFFLINE", "#ff8787"
        T(560, 71, status, 11, True, mono=True, fill=colour, anchor="e")
        T(VW - 48, 71, time.strftime("%Y-%m-%d  %H:%M:%S"), 11, mono=True, fill=C["header_text"], anchor="e")

        # one faceplate per lamp
        for i, (key, tag, name) in enumerate(LAMPS):
            self._faceplate(56 + i * 272, 108, key, tag, name, R, O, T)

        # event list
        x0, y0, x1, y1 = 56, 420, VW - 56, 560
        R(x0, y0, x1, y1, fill=C["plate"], outline=C["plate_edge"], width=1)
        R(x0, y0, x1, y0 + 24, fill=C["plate_head"])
        T(x0 + 12, y0 + 12, "EVENTS", 10, True, fill=C["text"], anchor="w")
        T(x0 + 110, y0 + 12, "TIME", 9, True, fill=C["dim"], anchor="w")
        T(x0 + 200, y0 + 12, "SOURCE", 9, True, fill=C["dim"], anchor="w")
        T(x0 + 330, y0 + 12, "MESSAGE", 9, True, fill=C["dim"], anchor="w")
        rows = self.events[-5:]
        for j, (stamp, kind, source, text) in enumerate(reversed(rows)):
            ry = y0 + 24 + j * 22
            if kind == "error":
                R(x0 + 1, ry + 1, x1 - 1, ry + 21, fill=C["alarm_bg"])
            colour = C["alarm"] if kind == "error" else C["text"]
            T(x0 + 12, ry + 11, "ALARM" if kind == "error" else "", 9, True, fill=C["alarm"], anchor="w")
            T(x0 + 110, ry + 11, stamp, 10, mono=True, fill=colour, anchor="w")
            T(x0 + 200, ry + 11, source, 10, fill=colour, anchor="w")
            T(x0 + 330, ry + 11, text[:70], 10, mono=True, fill=colour, anchor="w")
        if not rows:
            T(x0 + 330, y0 + 46, "No events yet", 10, fill=C["dim"], anchor="w")

        # footer
        T(56, 575, "Protocol: newline-delimited JSON   {\"type\": \"get\"}   {\"type\": \"set\", "
                   "\"led1\": true, \"led2\": false, \"led3\": true}", 9, mono=True, fill=C["dim"], anchor="w")
        T(VW - 56, 575, "Clients %d     Messages received %d" % (self.clients, self.rx), 10, True,
          fill=C["text"], anchor="e")

    def _faceplate(self, x, y, key, tag, name, R, O, T) -> None:
        on = self.state[key]
        w, h = 244, 296
        R(x, y, x + w, y + h, fill=C["plate"], outline=C["plate_edge"], width=1)
        R(x, y, x + w, y + 32, fill=C["plate_head"])
        T(x + 12, y + 16, tag, 13, True, fill=C["text"], anchor="w")
        T(x + 46, y + 16, name, 12, fill=C["text"], anchor="w")
        T(x + w - 12, y + 16, key, 10, mono=True, fill=C["dim"], anchor="e")

        # pilot light: metal ring, lens, glow when on, highlight
        cx, cy = x + w / 2, y + 108
        if on:
            for r, t in ((74, 0.82), (68, 0.62)):
                O(cx, cy, r, fill=blend(C["lamp_on"], C["plate"], t))
        O(cx, cy, 60, fill=C["ring_outer"])
        O(cx, cy, 55, fill=C["ring_inner"])
        O(cx, cy, 47, fill=C["lamp_on_dark"] if on else "#2c3136")
        O(cx, cy, 43, fill=C["lamp_on"] if on else C["lamp_off"])
        O(cx - 14, cy - 15, 12, fill=blend(C["lamp_on"] if on else C["lamp_off"], "#ffffff", 0.55 if on else 0.18))

        # state readout
        R(x + 72, y + 186, x + w - 72, y + 214, fill=C["field"], outline=C["field_edge"], width=1)
        T(cx, y + 200, "ON" if on else "OFF", 13, True, mono=True,
          fill=C["lamp_on_dark"] if on else C["dim"])

        # pushbuttons
        self._pushbutton(x + 18, y + 230, x + 114, y + 280, "I", "ON", C["btn_on"], (key, True), R, T)
        self._pushbutton(x + 130, y + 230, x + 226, y + 280, "O", "OFF", C["btn_off"], (key, False), R, T)

    def _pushbutton(self, x0, y0, x1, y1, symbol, label, colour, action, R, T) -> None:
        pressed = self.pressed == action
        d = 2 if pressed else 0
        R(x0 + 3, y0 + 4, x1 + 3, y1 + 4, fill="#9aa2aa")          # shadow
        face = blend(colour, "#000000", 0.18) if pressed else colour
        R(x0 + d, y0 + d, x1 + d, y1 + d, fill=face, outline=blend(colour, "#000000", 0.4), width=1)
        R(x0 + d + 3, y0 + d + 3, x1 + d - 3, y0 + d + 7, fill=blend(face, "#ffffff", 0.25))
        T((x0 + x1) / 2 + d - 16, (y0 + y1) / 2 + d, symbol, 17, True, fill="white")
        T((x0 + x1) / 2 + d + 14, (y0 + y1) / 2 + d, label, 11, True, fill="white")
        s, ox, oy = self.tf
        self.hot.append((ox + x0 * s, oy + y0 * s, ox + x1 * s, oy + y1 * s, action[0], action[1]))

    # -- input ---------------------------------------------------------------

    def _hit(self, ex, ey):
        for x0, y0, x1, y1, key, value in self.hot:
            if x0 <= ex <= x1 and y0 <= ey <= y1:
                return key, value
        return None

    def _on_motion(self, e) -> None:
        self.canvas.configure(cursor="hand2" if self._hit(e.x, e.y) else "")

    def _on_press(self, e) -> None:
        hit = self._hit(e.x, e.y)
        if hit:
            self.pressed = hit
            self._set_led(*hit)
            self._draw()

    def _on_release(self, e) -> None:
        if self.pressed:
            self.pressed = None
            self._draw()

    def _on_close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass
        self.destroy()


def main() -> None:
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    stop_event = threading.Event()
    server_ready = threading.Event()

    server_thread = threading.Thread(
        target=start_server,
        args=(stop_event, server_ready),
        daemon=True
    )
    server_thread.start()

    # Wait until server has bound+listened (or failed)
    server_ready.wait()

    # Now start HMI (connects to server)
    try:
        try:
            app = LampServerHMI()
        except OSError as e:
            print(f"[HMI ERROR] Could not connect to {HOST}:{PORT}: {e}")
            try:
                from tkinter import messagebox
                root = tk.Tk()
                root.withdraw()
                messagebox.showerror("Lamp Board", f"Could not start the lamp board on {HOST}:{PORT}.\n\n{e}")
                root.destroy()
            except Exception:
                pass
            return
        app.mainloop()
    finally:
        stop_event.set()


if __name__ == "__main__":
    main()
