"""Small local JSON socket; Kit and ROS keep their own Python interpreters."""
from contextlib import contextmanager
from concurrent.futures import Future
import json
import os
from pathlib import Path
from queue import Queue, Full
import socket
import socketserver
import threading


class ControllerBusy(ValueError):
    """The simulator command queue is temporarily full."""


def socket_path():
    return os.environ.get("ISAAC_ENGINEER_SOCKET", f"/tmp/isaac-engineer-{os.getuid()}.sock")


def request(path, message, timeout=2.):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(path))
        client.sendall(json.dumps(message, allow_nan=False).encode() + b"\n")
        with client.makefile("rb") as stream:
            result = json.loads(stream.readline(65537))
            if "bytes" in result:
                size = result["bytes"]
                if message.get("op") != "rgbd" or not 0 < size <= 4 * 1024**2:
                    raise ValueError("Invalid RGB-D payload")
                data = stream.read(size)
                if len(data) != size:
                    raise ValueError("Truncated RGB-D payload")
                return data
        if not result["ok"]:
            if result.get("busy"):
                raise ControllerBusy(result["error"])
            raise ValueError(result["error"])
        return result["result"]


class Exchange:
    def __init__(self, model, camera=False):
        self.model = model
        self.captures = Queue(maxsize=1) if camera else None
        self.queue = Queue(maxsize=32)
        self.lock = threading.Lock()
        self.state = {"ready": False, "demo": "idle", "time": 0.}

    def handle(self, message):
        operation = message.get("op")
        with self.lock:
            state = self.state.copy()
        if operation == "state":
            return state
        if not state["ready"]:
            raise ValueError("Simulation is not ready")
        if operation == "rgbd":
            if self.captures is None:
                raise ValueError("Start the world with camera:=true")
            future = Future()
            self.captures.put_nowait(future)
            return future.result(timeout=15.)
        if operation in ("command", "gripper"):
            if state["demo"] == "running":
                raise ValueError("Stop the demo before external control")
            if operation == "command" and not self.model.valid(message.get("q", [])):
                raise ValueError("Expected six finite joint positions within URDF limits")
            grip = message.get("grip", 0. if operation == "command" else None)
            if isinstance(grip, bool) or not isinstance(grip, (int, float)) or not -.03 <= grip <= 0.:
                raise ValueError("grip must be in [-0.03, 0] m")
        elif operation == "demo":
            if state["demo"] == "running":
                raise ValueError("Demo already running")
        elif operation != "stop":
            raise ValueError(f"Unknown operation: {operation}")
        try:
            self.queue.put_nowait(message)
        except Full as exc:
            raise ControllerBusy("Controller queue is full") from exc
        # This acknowledges enqueueing only; actual state always comes from physics.
        return {"accepted": True}


@contextmanager
def serve(path, exchange):
    path = Path(path)
    if path.exists():
        if not path.is_socket():
            raise ValueError(f"Refusing to replace non-socket path: {path}")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise ValueError(f"Another simulation is listening on {path}")

    class Handler(socketserver.StreamRequestHandler):
        timeout = 2.

        def handle(self):
            try:
                line = self.rfile.readline(65537)
                if len(line) > 65536 or not line.endswith(b"\n"):
                    raise ValueError("Expected a JSON line up to 64 KiB")
                value = exchange.handle(json.loads(line))
                if isinstance(value, bytes):
                    self.wfile.write(json.dumps({"bytes": len(value)}).encode() + b"\n")
                    self.wfile.write(value)
                    return
                result = {"ok": True, "result": value}
            except Exception as exc:
                result = {"ok": False, "error": str(exc)}
                if isinstance(exc, ControllerBusy):
                    result["busy"] = True
            try:
                self.wfile.write(json.dumps(result, allow_nan=False).encode() + b"\n")
            except OSError:
                pass

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    server = Server(str(path), Handler)
    identity = path.stat().st_ino
    os.chmod(path, 0o600)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        if path.exists() and path.stat().st_ino == identity:
            path.unlink()
