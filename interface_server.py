from __future__ import annotations

import csv
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
OUTPUTS_DIR = ROOT / "outputs"
SIM_DIR = OUTPUTS_DIR / "simulation_results"
PRED_DIR = OUTPUTS_DIR / "predictions"


def read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size <= 2:
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def coerce_rows(rows: list[dict]) -> list[dict]:
    pct_cols = {"r32_pct", "r16_pct", "qf_pct", "sf_pct", "final_pct", "winner_pct"}
    coerced = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if key in pct_cols:
                try:
                    item[key] = float(value)
                except (TypeError, ValueError):
                    item[key] = 0.0
            else:
                item[key] = value
        coerced.append(item)
    return coerced


def api_payload() -> dict:
    live_path = SIM_DIR / "wc2026_sim_live.csv"
    pre_path = SIM_DIR / "wc2026_sim_pretournament.csv"
    upcoming_paths = [
        PRED_DIR / "upcoming_r32_matches.csv",
        PRED_DIR / "upcoming_matches.csv",
    ]
    predictions = []
    for path in upcoming_paths:
        predictions.extend(read_csv(path))

    live = coerce_rows(read_csv(live_path))
    pre = coerce_rows(read_csv(pre_path))
    return {
        "live": live,
        "pretournament": pre,
        "predictions": predictions,
        "meta": {
            "live_updated": live_path.stat().st_mtime if live_path.exists() else None,
            "pretournament_updated": pre_path.stat().st_mtime if pre_path.exists() else None,
            "team_count": len(live) or len(pre),
        },
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/dashboard":
            self.send_json(api_payload())
            return

        rel = "index.html" if parsed.path in {"/", ""} else unquote(parsed.path).lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.exists() or target.is_dir():
            self.send_error(404)
            return

        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    host = "127.0.0.1"
    port = 8765
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"WC 2026 Predictor interface running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()