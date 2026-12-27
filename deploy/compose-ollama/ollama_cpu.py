"""Expose CPU seconds from the shared Ollama PID namespace. No Docker socket required."""

import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

TICKS = os.sysconf("SC_CLK_TCK")


def metrics():
    yield "# HELP ollama_process_cpu_seconds_total CPU seconds spent by each Ollama process."
    yield "# TYPE ollama_process_cpu_seconds_total counter"
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            raw = stat.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue  # a model runner may exit during a scrape
        command, _, rest = raw.rpartition(")")
        if command.partition("(")[2] not in {"ollama", "llama-server", "ollama_llama_se"}:
            continue
        fields = rest.split()  # starts at field 3; utime and stime are fields 14 and 15
        seconds = (int(fields[11]) + int(fields[12])) / TICKS
        yield f'ollama_process_cpu_seconds_total{{pid="{stat.parent.name}"}} {seconds:.4f}'


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        data = ("\n".join(metrics()) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", 9811), Handler).serve_forever()  # private Docker network only
