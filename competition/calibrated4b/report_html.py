"""Turn eval result folders into one HTML page with charts. Standard library only, no internet needed to view it.

python report_html.py results/base [results/sft ...] --out report.html      # up to 3 runs side by side
evaluate.py also writes <out>/report.html for its own run.
"""
import argparse
import glob
import html
import json
import math
import os

from scorer import is_correct

W, H = 520, 320
TOP, RIGHT, BOTTOM, LEFT = 20, 90, 46, 52
MAX_RUNS = 3  # the first three palette slots stay colorblind-safe in every pair


def esc(text):
    return html.escape(str(text), quote=True)


def load_run(folder):
    """Report, items and one row per (item, seed) for the single pass (first sample)."""
    with open(os.path.join(folder, "report.json"), encoding="utf-8") as f:
        report = json.load(f)
    with open(os.path.join(folder, "items.jsonl"), encoding="utf-8") as f:
        items = {i["id"]: i for i in (json.loads(line) for line in f if line.strip())}
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "responses_seed*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                s, item = r["samples"][0], items[r["id"]]
                rows.append({"item": item, "seed": os.path.basename(path), "response": s["response"],
                             "answer": s["answer"], "confidence": s["confidence"],
                             "correct": is_correct(s["answer"], item["answer"])})
    return {"name": os.path.basename(os.path.normpath(folder)), "report": report, "rows": rows}


def reliability(rows, bins=10):
    """[(mean stated confidence, share right, count)] per non-empty confidence bin."""
    buckets = [[] for _ in range(bins)]
    for r in rows:
        if r["confidence"] is not None:
            buckets[min(int(r["confidence"] * bins), bins - 1)].append(r)
    return [(sum(r["confidence"] for r in b) / len(b), sum(r["correct"] for r in b) / len(b), len(b))
            for b in buckets if b]


def nice_ceil(x):
    if x <= 0:
        return 1
    step = 10 ** math.floor(math.log10(x))
    return next(m * step for m in (1, 1.5, 2, 2.5, 5, 10) if m * step >= x)


def _frame(x_max, x_label, y_label, x_fmt):
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM
    sx = lambda x: LEFT + pw * x / x_max
    sy = lambda y: TOP + ph * (1 - y)
    out = []
    for i in range(6):
        y, x = i / 5, x_max * i / 5
        out.append(f'<line class="grid" x1="{LEFT}" x2="{W - RIGHT}" y1="{sy(y):.1f}" y2="{sy(y):.1f}"/>')
        out.append(f'<text class="tick" x="{LEFT - 8}" y="{sy(y) + 4:.1f}" text-anchor="end">{y:.0%}</text>')
        out.append(f'<text class="tick" x="{sx(x):.1f}" y="{H - BOTTOM + 18}" text-anchor="middle">{x_fmt(x)}</text>')
    out.append(f'<line class="axis" x1="{LEFT}" x2="{W - RIGHT}" y1="{sy(0):.1f}" y2="{sy(0):.1f}"/>')
    out.append(f'<text class="label" x="{LEFT + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">{esc(x_label)}</text>')
    out.append(f'<text class="label" transform="translate(14 {TOP + ph / 2:.1f}) rotate(-90)" '
               f'text-anchor="middle">{esc(y_label)}</text>')
    return out, sx, sy


def line_chart(series, x_label, y_label, x_max=1.0, x_fmt=lambda x: f"{x:.1f}", diagonal=False):
    """series: [(slot, name, [(x, y, tooltip), ...])], y in 0..1. Lines with dots; hover a dot for its numbers."""
    out, sx, sy = _frame(x_max, x_label, y_label, x_fmt)
    if diagonal:
        angle = math.degrees(math.atan2(sy(0) - sy(1), sx(1) - sx(0)))
        out.append(f'<line class="ref" x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}"/>'
                   f'<text class="tick" x="{sx(0.55):.1f}" y="{sy(0.55) - 6:.1f}" '
                   f'transform="rotate({-angle:.1f} {sx(0.55):.1f} {sy(0.55):.1f})">perfectly honest</text>')
    for slot, name, points in series:
        if not points:
            continue
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y, _ in points)
        out.append(f'<polyline class="line s{slot}" points="{coords}"/>')
        for x, y, tip in points:
            out.append(f'<circle class="dot s{slot}" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4"/>'
                       f'<circle class="hit" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="11" data-tip="{esc(name + ": " + tip)}"'
                       f' tabindex="0"/>')
        x, y, _ = points[-1]
        out.append(f'<text class="direct" x="{sx(x) + 9:.1f}" y="{sy(y) + 4:.1f}">{esc(name)}</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(y_label)} by {esc(x_label)}">{"".join(out)}</svg>'


def bar_chart(groups, series, y_label):
    """groups: category labels; series: [(slot, name, [(value 0..1 or None, tooltip), ...])]. Grouped columns."""
    out, _, sy = _frame(1.0, "", y_label, lambda x: "")
    pw = W - LEFT - RIGHT
    band = pw / len(groups)
    bw = min(24, (band * 0.7 - 2 * (len(series) - 1)) / len(series))
    for g, label in enumerate(groups):
        x0 = LEFT + band * g + (band - (bw * len(series) + 2 * (len(series) - 1))) / 2
        out.append(f'<text class="tick" x="{LEFT + band * (g + 0.5):.1f}" y="{H - BOTTOM + 18}" '
                   f'text-anchor="middle">{esc(label)}</text>')
        for k, (slot, name, values) in enumerate(series):
            value, tip = values[g]
            if value is None:
                continue
            x, top, base = x0 + k * (bw + 2), sy(value), sy(0)
            r = min(4, base - top, bw / 2)
            path = (f"M{x:.1f},{base:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} "
                    f"H{x + bw - r:.1f} Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + r:.1f} V{base:.1f} Z")
            out.append(f'<path class="bar s{slot}" d="{path}" data-tip="{esc(name + ", " + label + ": " + tip)}" '
                       f'tabindex="0"/>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(y_label)} by group">{"".join(out)}</svg>'


def table(header, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def legend(runs):
    if len(runs) < 2:
        return ""
    return '<div class="legend">' + "".join(f'<span><i class="key s{k}"></i>{esc(r["name"])}</span>'
                                            for k, r in enumerate(runs)) + "</div>"


def figure(title, subtitle, runs, svg, numbers):
    return (f'<section class="card"><h2>{esc(title)}</h2><p class="sub">{esc(subtitle)}</p>{legend(runs)}{svg}'
            f'<details><summary>Show the numbers</summary>{numbers}</details></section>')


def _pm(stat, key, pct=True):
    if key not in stat:
        return "n/a"
    m, s = stat[key]["mean"], stat[key]["std"]
    return f"{m:.1%} ± {s:.1%}" if pct else f"{m:.3f} ± {s:.3f}"


def tiles(run):
    s = run["report"]["summary"]["0.0"]
    cells = [("Accuracy", _pm(s, "accuracy"), "share of answers that were right"),
             ("Brier score", _pm(s, "brier", False), "confidence error; lower is better, 0 is perfect"),
             ("ECE", _pm(s, "ece", False), "gap between stated and real accuracy; lower is better"),
             ("AUROC", _pm(s, "auroc", False), "does confidence separate right from wrong? 0.5 = no, 1 = perfectly"),
             ("Missing confidence", _pm(s, "missing_confidence_rate"), "replies without a usable confidence line")]
    return ('<div class="tiles">' + "".join(f'<div class="tile"><div class="tl">{esc(a)}</div><div class="tv">{esc(b)}</div>'
                                            f'<div class="th">{esc(c)}</div></div>' for a, b, c in cells) + "</div>")


def examples(run, n=12):
    """The first wrong and the first right single-pass replies of the first seed, wrong ones first."""
    first = [r for r in run["rows"] if r["seed"] == run["rows"][0]["seed"]] if run["rows"] else []
    picked = [r for r in first if not r["correct"]][:n // 2] + [r for r in first if r["correct"]][:n // 2]
    out = []
    for r in picked:
        item, conf = r["item"], "missing" if r["confidence"] is None else f"{r['confidence']:.2f}"
        verdict = '<span class="ok">✓ right</span>' if r["correct"] else '<span class="bad">✗ wrong</span>'
        out.append(f'<details class="ex"><summary>{verdict} <b>{esc(item["kind"])}, difficulty {item["difficulty"]}</b>'
                   f' · expected <code>{esc(item["answer"])}</code> · model said <code>{esc(r["answer"])}</code>'
                   f' · confidence {conf}</summary><div class="exbody"><h3>Question</h3><pre>{esc(item["question"])}</pre>'
                   f'<h3>Model reply</h3><pre>{esc(r["response"])}</pre></div></details>')
    return "".join(out) or "<p>No replies found.</p>"


def build(runs):
    runs = runs[:MAX_RUNS]
    meta = " · ".join(f'{r["name"]}: {r["report"]["n_items"]} questions × {len(r["report"]["seeds"])} seeds, '
                      f'k={r["report"]["k"]}, temperature {r["report"]["temperature"]}' for r in runs)

    calib = [(k, r["name"], [(c, acc, f"said {c:.0%} sure, was right {acc:.0%} of {n} times")
                             for c, acc, n in reliability(r["rows"])]) for k, r in enumerate(runs)]
    calib_rows = [(r["name"], f"{c:.2f}", f"{acc:.1%}", n) for r in runs for c, acc, n in reliability(r["rows"])]

    think, think_rows, max_tok = [], [], 1
    for k, r in enumerate(runs):
        pts = []
        for t, s in r["report"]["summary"].items():
            if "accuracy" not in s:
                continue
            acc, tok, again = s["accuracy"]["mean"], s["mean_tokens"]["mean"], s["think_again_rate"]["mean"]
            label = "never" if float(t) == 0 else "always" if float(t) > 1 else f"below {float(t):.0%} sure"
            pts.append((tok, acc, f"think again {label}: {acc:.1%} right, {tok:.0f} tokens, rethought {again:.0%}"))
            think_rows.append((r["name"], label, f"{acc:.1%}", f"{tok:.0f}", f"{again:.0%}"))
            max_tok = max(max_tok, tok)
        think.append((k, r["name"], sorted(pts)))
    x_max = nice_ceil(max_tok)

    groups = [f"level {d}" for d in range(1, 6)] + ["unanswerable"]
    def pick(row, g):
        return (not row["item"]["answerable"]) if g == "unanswerable" else row["item"]["difficulty"] == int(g[-1])
    diff, diff_rows = [], []
    for k, r in enumerate(runs):
        values = []
        for g in groups:
            sel = [row for row in r["rows"] if pick(row, g)]
            acc = sum(x["correct"] for x in sel) / len(sel) if sel else None
            values.append((acc, f"{acc:.1%} right of {len(sel)}" if sel else "no items"))
            diff_rows.append((r["name"], g, "n/a" if acc is None else f"{acc:.1%}", len(sel)))
        diff.append((k, r["name"], values))

    body = [f'<header><h1>Calibrated 4B: eval report</h1><p class="sub">{esc(meta)}</p></header>']
    for r in runs:
        body.append(f'<section class="card"><h2>{esc(r["name"])}: single pass</h2>'
                    f'<p class="sub">Mean ± spread over seeds.</p>{tiles(r)}</section>')
    body.append('<div class="grid2">')
    body.append(figure("Does stated confidence match reality?",
                       "Each dot is a group of answers with similar confidence. On the gray line the model is honest; "
                       "below it, overconfident; above it, underconfident.", runs,
                       line_chart(calib, "stated confidence", "actually right", diagonal=True),
                       table(["run", "mean confidence", "right", "answers"], calib_rows)))
    body.append(figure("Think again when unsure: accuracy vs cost",
                       "Each dot is a confidence threshold. Left: never think again. Right: always ask several times. "
                       "Best is up and to the left.", runs,
                       line_chart(think, "average tokens per question", "accuracy", x_max,
                                  lambda x: f"{x:,.0f}"),
                       table(["run", "think again", "accuracy", "tokens", "rethought"], think_rows)))
    body.append(figure("Accuracy by difficulty", "Single pass. Unanswerable items count as right only when the "
                       "model says unknown.", runs, bar_chart(groups, diff, "accuracy"),
                       table(["run", "group", "accuracy", "answers"], diff_rows)))
    body.append("</div>")
    for r in runs:
        body.append(f'<section class="card"><h2>{esc(r["name"])}: example replies</h2>'
                    f'<p class="sub">Click one to read the full question and reply.</p>{examples(r)}</section>')
    return PAGE.replace("{{BODY}}", "\n".join(body))


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibrated 4B eval report</title>
<style>
:root { color-scheme: light; --page:#f9f9f9; --surface:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e7e7e7;
  --axis:#c2c2c2; --border:rgba(11,11,11,.10); --s0:#257de0; --s1:#f47230; --s2:#00b894; --ok:#006c10; --bad:#dc3c3d; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --page:#0b0b0b; --surface:#191919; --ink:#efefef;
  --ink2:#9c9c9c; --grid:#303030; --axis:#474747; --border:rgba(255,255,255,.10); --s0:#338ced; --s1:#e76624;
  --s2:#00a888; --ok:#53c556; --bad:#eb6263; } }
* { box-sizing: border-box; }
body { margin:0; padding:24px; background:var(--page); color:var(--ink); font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
header { max-width:1100px; margin:0 auto 16px; } h1 { font-size:22px; margin:0 0 4px; }
h2 { font-size:16px; margin:0 0 2px; } h3 { font-size:13px; margin:12px 0 4px; color:var(--ink2); }
.sub { color:var(--ink2); margin:0 0 12px; }
.card { max-width:1100px; margin:0 auto 16px; background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:18px; }
.grid2 { max-width:1100px; margin:0 auto; display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; }
.grid2 .card { margin:0; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }
.tile { border:1px solid var(--border); border-radius:10px; padding:12px; }
.tl { color:var(--ink2); font-size:12px; } .tv { font-size:22px; font-weight:600; } .th { color:var(--ink2); font-size:12px; }
svg { width:100%; height:auto; display:block; }
.grid { stroke:var(--grid); stroke-width:1; } .axis { stroke:var(--axis); stroke-width:1; }
.ref { stroke:var(--axis); stroke-width:1.5; }
.tick { fill:var(--ink2); font-size:11px; font-variant-numeric:tabular-nums; } .label { fill:var(--ink2); font-size:12px; }
.direct { fill:var(--ink); font-size:12px; }
.line { fill:none; stroke-width:2; stroke-linejoin:round; stroke-linecap:round; }
.dot { stroke:var(--surface); stroke-width:2; } .hit { fill:transparent; cursor:pointer; outline:none; }
.bar { cursor:pointer; outline:none; } .bar:hover, .bar:focus { opacity:.8; }
.line.s0 { stroke:var(--s0); } .line.s1 { stroke:var(--s1); } .line.s2 { stroke:var(--s2); }
.dot.s0, .bar.s0, .key.s0 { fill:var(--s0); background:var(--s0); } .dot.s1, .bar.s1, .key.s1 { fill:var(--s1); background:var(--s1); }
.dot.s2, .bar.s2, .key.s2 { fill:var(--s2); background:var(--s2); }
.legend { display:flex; gap:16px; color:var(--ink2); font-size:12px; margin-bottom:6px; }
.key { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:-1px; }
details summary { cursor:pointer; color:var(--ink2); font-size:12px; margin-top:8px; }
table { border-collapse:collapse; margin-top:8px; font-size:12px; font-variant-numeric:tabular-nums; }
th, td { text-align:left; padding:3px 10px 3px 0; border-bottom:1px solid var(--grid); }
.ex { border-top:1px solid var(--grid); padding:6px 0; } .ex summary { color:var(--ink); font-size:13px; margin:0; }
.exbody pre { white-space:pre-wrap; background:var(--page); border-radius:8px; padding:10px; margin:0; font-size:12px; }
code { background:var(--page); padding:1px 5px; border-radius:4px; }
.ok { color:var(--ok); font-weight:600; } .bad { color:var(--bad); font-weight:600; }
#tip { position:fixed; pointer-events:none; background:var(--surface); color:var(--ink); border:1px solid var(--border);
  border-radius:8px; padding:6px 10px; font-size:12px; box-shadow:0 4px 16px rgba(0,0,0,.15); max-width:320px; }
</style></head><body>
{{BODY}}
<div id="tip" hidden></div>
<script>
const tip = document.getElementById("tip");
function show(el, x, y) { tip.textContent = el.dataset.tip; tip.hidden = false; tip.style.left = (x + 14) + "px"; tip.style.top = (y + 14) + "px"; }
document.addEventListener("pointermove", e => { const el = e.target.closest("[data-tip]"); el ? show(el, e.clientX, e.clientY) : tip.hidden = true; });
document.addEventListener("focusin", e => { const el = e.target.closest("[data-tip]"); if (el) { const b = el.getBoundingClientRect(); show(el, b.right, b.top); } });
document.addEventListener("focusout", () => { tip.hidden = true; });
</script></body></html>
"""


def write_report(folders, out):
    with open(out, "w", encoding="utf-8") as f:
        f.write(build([load_run(d) for d in folders]))
    return out


def main():
    p = argparse.ArgumentParser(description="Build an HTML report with charts from evaluate.py result folders.")
    p.add_argument("folders", nargs="+", help=f"result folders (up to {MAX_RUNS}), e.g. results/base results/sft")
    p.add_argument("--out", default="report.html")
    a = p.parse_args()
    if len(a.folders) > MAX_RUNS:
        p.error(f"at most {MAX_RUNS} runs per page")
    print(f"wrote {write_report(a.folders, a.out)}")


if __name__ == "__main__":
    main()
