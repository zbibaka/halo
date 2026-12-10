"""Dashboard for eval runs: live counters while one runs, a wall of question tiles, a calibration chart, every
reply one click away, and the analyze.py tables (per question type, confidence histogram, think-again vs random).
Standard library only; serves on 127.0.0.1 only. One port for every run: the page has a run picker.

python dashboard.py runs                         # every run under runs/ (found again on each page load)
python dashboard.py runs/local-smoke-v2          # one run
python evaluate.py ... --dashboard               # the same page, live while the run goes
"""
import argparse
import glob
import json
import os
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from scorer import is_correct, weighted_vote

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")


def _jsonl(path):
    """Rows of a JSONL file; a half-written last line (the eval is still appending) is skipped."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def _row(raw, item):
    samples = [{**s, "correct": is_correct(s["answer"], item["answer"])} for s in raw["samples"]]
    vote, share = weighted_vote([(s["answer"], s["confidence"]) for s in samples])
    return {"seed": raw["seed"], "id": item["id"], "kind": item["kind"], "difficulty": item["difficulty"],
            "question": item["question"], "gold": item["answer"], "t": raw.get("t"), "samples": samples,
            "vote": {"answer": vote, "share": share, "correct": is_correct(vote, item["answer"])}}


def load(folder):
    """(meta, rows): one row per (seed, item) answered so far. Live runs read live.jsonl, older runs the responses."""
    items = {i["id"]: i for i in _jsonl(os.path.join(folder, "items.jsonl"))}
    meta_path, report_path = os.path.join(folder, "live_meta.json"), os.path.join(folder, "report.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        raw = _jsonl(os.path.join(folder, "live.jsonl"))
        # finished = a report newer than the meta, or a report and every answer in (downloads reset file times)
        running = not (os.path.exists(report_path) and (os.path.getmtime(report_path) >= os.path.getmtime(meta_path)
                                                        or len(raw) >= len(items) * len(meta["seeds"])))
    else:
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
        meta = {"model": report["model"], "k": report["k"], "seeds": [int(s) for s in report["seeds"]], "started": None}
        raw = [{"seed": int(os.path.basename(p)[len("responses_seed"):-len(".jsonl")]), **r}
               for p in sorted(glob.glob(os.path.join(folder, "responses_seed*.jsonl"))) for r in _jsonl(p)]
        running = False
    rows = [_row(r, items[r["id"]]) for r in raw]
    last_t = rows[-1]["t"] if rows else None
    elapsed = time.time() - meta["started"] if running and meta.get("started") else last_t
    meta = {**meta, "name": os.path.basename(os.path.normpath(folder)), "running": running, "elapsed": elapsed,
            "total": len(items) * len(meta["seeds"]), "done": len(rows)}
    return meta, rows


def runs(root):
    """{name: folder} of the eval runs in `root`: root itself, or its sub-folders up to two levels down. Newest first."""
    def is_run(f):
        return os.path.exists(os.path.join(f, "items.jsonl")) and (
            os.path.exists(os.path.join(f, "report.json")) or os.path.exists(os.path.join(f, "live_meta.json")))
    if is_run(root):
        return {os.path.basename(os.path.normpath(root)): root}
    found = [f for pattern in ("*", "*/*") for f in glob.glob(os.path.join(root, pattern)) if is_run(f)]
    found.sort(key=lambda f: os.path.getmtime(os.path.join(f, "items.jsonl")), reverse=True)
    return {os.path.relpath(f, root).replace(os.sep, "/"): f for f in found}


_analysis = {}  # folder -> (file times, result): analyze() reads every reply, so it runs once per finished run


def analysis(folder):
    """analyze.py's tables for a finished run, or None while it is still running."""
    from analyze import analyze  # imports evaluate, which imports this module: import here, not at the top
    files = glob.glob(os.path.join(folder, "responses_seed*.jsonl")) + [os.path.join(folder, "items.jsonl")]
    if not glob.glob(os.path.join(folder, "responses_seed*.jsonl")) or load(folder)[0]["running"]:
        return None
    stamp = tuple(os.path.getmtime(f) for f in sorted(files))
    if _analysis.get(folder, (None,))[0] != stamp:
        _analysis[folder] = (stamp, analyze(folder))
    return _analysis[folder][1]


def serve(folder, port=8800, open_browser=True):
    """A started-but-not-running server for `folder` (one run, or a folder of runs; call serve_forever), its URL."""
    def pick(query):  # only names runs() found: the query never becomes a path
        found = runs(folder)
        return found[query.get("run", [next(iter(found))])[0]]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keeps the eval's progress line clean
            pass

        def _send(self, body, kind):
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url, query = urlparse(self.path), parse_qs(urlparse(self.path).query)
            try:
                if url.path == "/":
                    with open(PAGE, encoding="utf-8") as f:
                        return self._send(f.read(), "text/html; charset=utf-8")
                if url.path == "/runs.json":
                    return self._send(json.dumps(list(runs(folder))), "application/json")
                if url.path == "/data.json":  # new rows only, without the long reply texts
                    meta, rows = load(pick(query))
                    since = int(query.get("since", ["0"])[0])
                    light = [{**r, "samples": [{k: v for k, v in s.items() if k != "response"} for s in r["samples"]]}
                             for r in rows[since:]]
                    return self._send(json.dumps({**meta, "rows": light}), "application/json")
                if url.path == "/reply.json":  # full replies of one row, when its tile is clicked
                    return self._send(json.dumps(load(pick(query))[1][int(query["i"][0])]["samples"]), "application/json")
                if url.path == "/analysis.json":
                    return self._send(json.dumps(analysis(pick(query))), "application/json")
            except (KeyError, IndexError, ValueError, OSError, StopIteration):
                pass
            self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.handle_error = lambda request, address: None  # a browser dropping a request is not worth a traceback
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    if open_browser:
        webbrowser.open(url)
    return server, url


def main():
    p = argparse.ArgumentParser(description="Open the dashboard for one eval folder, or a folder of them.")
    p.add_argument("folder", help="a run folder, or a folder holding runs (e.g. runs/)")
    p.add_argument("--port", type=int, default=8800)
    a = p.parse_args()
    server, url = serve(a.folder, a.port)
    print(f"dashboard: {url}  (Ctrl+C to close)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
