"""MusicAI control surface: a loopback socket server inside Ableton Live.

Protocol: one JSON object per line, both ways.
  request  {"id": 1, "command": "create_clip", "params": {...}}
  reply    {"id": 1, "ok": true, "result": {...}}   or   {"id": 1, "ok": false, "error": "..."}

Threading: Live's API may only be touched from Live's main thread. The socket
threads never call it: they put requests on a queue, and update_display()
(called by Live on the main thread about every 100 ms) runs them and hands
the replies back.
"""

import json
import queue
import socket
import threading

from _Framework.ControlSurface import ControlSurface

from . import commands

HOST = "127.0.0.1"   # loopback only: nothing outside this computer can connect
PORT = 9878
REPLY_TIMEOUT = 30.0     # browser searches (load_device) can take a few seconds


class MusicAI(ControlSurface):
    def __init__(self, c_instance):
        ControlSurface.__init__(self, c_instance)
        self._requests = queue.Queue()
        self._running = True
        self._server = None
        self._thread = threading.Thread(target=self._serve, name="MusicAI-server")
        self._thread.daemon = True
        self._thread.start()
        self.log_message("MusicAI: listening on %s:%d" % (HOST, PORT))
        self.show_message("MusicAI ready")

    # ---------------------------------------------------------- main thread
    def update_display(self):
        ControlSurface.update_display(self)
        for _ in range(50):                       # bounded work per tick
            try:
                request, reply_box = self._requests.get_nowait()
            except queue.Empty:
                break
            try:
                reply = commands.execute(self.song(), request)
            except Exception as e:                # never let an error kill the surface
                self.log_message("MusicAI error: %r" % (e,))
                reply = {"ok": False, "error": "internal error: %r" % (e,)}
            reply_box.put(reply)

    def disconnect(self):
        self._running = False
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
        ControlSurface.disconnect(self)

    # ---------------------------------------------------------- socket threads
    def _serve(self):
        try:
            self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._server.bind((HOST, PORT))
            self._server.listen(4)
        except OSError as e:
            self.log_message("MusicAI: cannot listen on port %d: %r" % (PORT, e))
            return
        while self._running:
            try:
                conn, _ = self._server.accept()
            except OSError:
                break
            t = threading.Thread(target=self._client, args=(conn,), name="MusicAI-client")
            t.daemon = True
            t.start()

    def _client(self, conn):
        buf = b""
        with conn:
            while self._running:
                try:
                    data = conn.recv(65536)
                except OSError:
                    return
                if not data:
                    return
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    reply = self._handle_line(line)
                    try:
                        conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
                    except OSError:
                        return

    def _handle_line(self, line):
        try:
            request = json.loads(line.decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
        except ValueError as e:
            return {"ok": False, "error": "invalid JSON: %s" % e}
        box = queue.Queue(maxsize=1)
        self._requests.put((request, box))
        try:
            reply = box.get(timeout=REPLY_TIMEOUT)
        except queue.Empty:
            reply = {"ok": False, "error": "Live did not answer in %.0f s" % REPLY_TIMEOUT}
        reply["id"] = request.get("id")
        return reply
