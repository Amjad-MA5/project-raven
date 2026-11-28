#!/usr/bin/env python
"""Trace road edges on top-down point-cloud renders with an OpenAI vision model.

Input : margin-free top-down renders of one window (RGB, optionally relief) + its meta json (from piece_tools.py)
Output: <prefix>_trace.json (raw model output, 1000-px frame), <prefix>_world.csv (vertices in E,N), <prefix>_overlay.png,
        and, with --hint-bearing, the centre of the next window along the road.

Modes
  trace : the model returns left edge / right edge / centreline polylines for the whole window (optionally --rounds N of self-check)
  scan  : one parallel call per horizontal scanline, the model reads west/east pavement edge x from a ruler
          (in our tests with another model, direct whole-window polylines drifted off the road; compare both modes)

Auth  : OPENAI_API_KEY from the environment (never put a key in this file). OPENAI_BASE_URL is honoured by the SDK.
Model : always passed with --model (no default on purpose: model ids change). `--list-models` prints what your key can use.
Setup : uv venv .venv && uv pip install --python .venv/bin/python openai pillow numpy
Try   : python vlm_trace_openai.py trace --model <id> --rgb p01_rgb_raw.png --relief p01_relief_raw.png --meta p01_meta.json \
            --hint-bearing 180 --dry-run
"""
import argparse, base64, concurrent.futures as cf, csv, io, json, math, os, sys
from PIL import Image, ImageDraw, ImageFont

MAX_OUT = 16000   # output-token cap; reasoning models count hidden reasoning tokens in it, so keep it generous
S = 1000   # all model-facing images are S x S px with a labelled grid; model coordinates are in this frame

# ----------------------------------------------------------------------------- schemas (strict-mode friendly: objects, no minItems)
def _pt():
    return {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["x", "y"], "additionalProperties": False}
_CONF = {"type": "string", "enum": ["high", "medium", "low"]}
_POLY = {"type": "array", "items": _pt()}
TRACE_SCHEMA = {"type": "object", "additionalProperties": False,
                "properties": {"left_edge": _POLY, "right_edge": _POLY, "centerline": _POLY, "exit_point": _pt(),
                               "confidence": _CONF, "notes": {"type": "string"}},
                "required": ["left_edge", "right_edge", "centerline", "exit_point", "confidence", "notes"]}
SCAN_SCHEMA = {"type": "object", "additionalProperties": False,
               "properties": {"west_edge_x": {"type": "number"}, "east_edge_x": {"type": "number"},
                              "confidence": _CONF, "note": {"type": "string"}},
               "required": ["west_edge_x", "east_edge_x", "confidence", "note"]}

# ----------------------------------------------------------------------------- image helpers
def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        try: return ImageFont.truetype(name, size)
        except Exception: pass
    try: return ImageFont.load_default(size=size)
    except TypeError: return ImageFont.load_default()

def gridify(path, step=100):
    """Resize to SxS and draw a thin grid labelled in image pixels on all four edges (no margins)."""
    im = Image.open(path).convert("RGB").resize((S, S), Image.LANCZOS).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    for v in range(0, S + 1, step):
        d.line([(v, 0), (v, S)], fill=(255, 255, 255, 70)); d.line([(0, v), (S, v)], fill=(255, 255, 255, 70))
    im = Image.alpha_composite(im, ov); d = ImageDraw.Draw(im); f = _font(15)
    def lab(xy, t, a): d.text(xy, t, fill="white", font=f, anchor=a, stroke_width=2, stroke_fill="black")
    for v in range(0, S + 1, step):
        lab((v, 2), str(v), "mt" if 0 < v < S else ("lt" if v == 0 else "rt")); lab((v, S - 2), str(v), "mb" if 0 < v < S else ("lb" if v == 0 else "rb"))
        lab((2, v), str(v), "lm" if 0 < v < S else ("lt" if v == 0 else "lb")); lab((S - 2, v), str(v), "rm" if 0 < v < S else ("rt" if v == 0 else "rb"))
    return im.convert("RGB")

def band(path, yc, half=70, scale=1.5):
    """Horizontal strip around row yc with an x ruler (top and bottom) and a red scanline."""
    im = Image.open(path).convert("RGB").resize((S, S), Image.LANCZOS)
    y0, y1 = max(0, yc - half), min(S, yc + half)
    b = im.crop((0, y0, S, y1)).resize((int(S * scale), int((y1 - y0) * scale)), Image.LANCZOS)
    pad = 34; cv = Image.new("RGB", (b.width, b.height + 2 * pad), (20, 20, 20)); cv.paste(b, (0, pad))
    d = ImageDraw.Draw(cv); f = _font(13); cy = pad + (yc - y0) * scale
    d.line([(0, cy), (cv.width, cy)], fill=(255, 0, 0), width=1)
    for x in range(0, S + 1, 10):
        X = x * scale; L = 14 if x % 50 == 0 else 6
        d.line([(X, pad - L), (X, pad)], fill="white"); d.line([(X, pad + b.height), (X, pad + b.height + L)], fill="white")
        if x % 50 == 0:
            d.text((X, 2), str(x), fill="white", font=f, anchor="mt"); d.text((X, cv.height - 2), str(x), fill="white", font=f, anchor="mb")
    return cv

def b64png(im):
    buf = io.BytesIO(); im.save(buf, "PNG"); return base64.b64encode(buf.getvalue()).decode()

def draw(im, polys):
    im = im.copy(); d = ImageDraw.Draw(im)
    for pts, col in polys:
        xy = [(p["x"], p["y"]) for p in pts]
        if len(xy) > 1: d.line(xy, fill=col, width=3)
        for x, y in xy: d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=col, width=2)
    return im

# ----------------------------------------------------------------------------- model call
def bearing_text(b):
    return (f"towards compass bearing {b:.0f} deg (0=north=up in the image, 90=east=right, 180=south=down, 270=west=left)"
            if b is not None else "along the road in the most plausible direction")

def call_model(client, model, prompt, images_b64, schema, name, max_output_tokens=None):
    """One Responses-API call with image inputs and a strict JSON schema. Returns the parsed dict."""
    content = [{"type": "input_text", "text": prompt}] + [
        {"type": "input_image", "image_url": f"data:image/png;base64,{b}", "detail": "high"} for b in images_b64]
    r = client.responses.create(model=model, input=[{"role": "user", "content": content}],
                                text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}},
                                max_output_tokens=max_output_tokens or MAX_OUT)
    return json.loads(r.output_text)

def get_client():
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set (export it in your shell or add it as a credential); not sending anything.")
    from openai import OpenAI
    return OpenAI(max_retries=4, timeout=180)

# ----------------------------------------------------------------------------- geometry
def to_world(p, meta):
    return (meta["xmin"] + p["x"] / S * meta["size"], meta["ymax"] - p["y"] / S * meta["size"])

def heading_from(centre_pts, meta, hint_bearing):
    (e0, n0), (e1, n1) = to_world(centre_pts[0], meta), to_world(centre_pts[-1], meta)
    dE, dN = e1 - e0, n1 - n0
    if hint_bearing is not None:      # orient along the hinted travel direction
        hE, hN = math.sin(math.radians(hint_bearing)), math.cos(math.radians(hint_bearing))
        if dE * hE + dN * hN < 0: dE, dN = -dE, -dN
    L = math.hypot(dE, dN) or 1.0
    return (math.degrees(math.atan2(dE, dN)) + 360) % 360, dE / L, dN / L

def write_outputs(prefix, meta, polys, extra, grid_im, step_m, hint_bearing):
    named = {k: v for k, v in polys.items() if v}
    with open(f"{prefix}_world.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["kind", "idx", "x_px", "y_px", "E", "N"])
        for k, pts in named.items():
            for i, p in enumerate(pts):
                e, n = to_world(p, meta); w.writerow([k, i, round(p["x"], 1), round(p["y"], 1), round(e, 3), round(n, 3)])
    cols = {"left_edge": (0, 255, 255), "right_edge": (255, 0, 255), "centerline": (255, 255, 0), "west_edge": (0, 255, 255), "east_edge": (255, 0, 255)}
    draw(grid_im, [(v, cols.get(k, (255, 255, 255))) for k, v in named.items()]).save(f"{prefix}_overlay.png")
    out = dict(extra)
    cl = named.get("centerline")
    if cl and len(cl) >= 2:
        brg, uE, uN = heading_from(cl, meta, hint_bearing)
        out["heading_bearing_deg"] = round(brg, 1)
        out["next_centre_E"] = round(meta["cx"] + step_m * uE, 2); out["next_centre_N"] = round(meta["cy"] + step_m * uN, 2)
        out["step_m"] = step_m
    json.dump(out, open(f"{prefix}_summary.json", "w"), indent=1)
    return out

# ----------------------------------------------------------------------------- modes
def run_trace(a, meta, client):
    grid_rgb = gridify(a.rgb); imgs = [grid_rgb] + ([gridify(a.relief)] if a.relief else [])
    base = (f"{'Two top-down renders (true-colour RGB, then relief = hillshade with height tint)' if a.relief else 'A top-down true-colour render'} "
            f"of the SAME {meta['size']:.0f} m x {meta['size']:.0f} m window of a drone-photogrammetry point cloud. North is up. "
            f"Each image is exactly {S}x{S} px with NO margins; white grid lines every 100 px are labelled on all four edges. "
            f"ALL coordinates you return are x,y in this {S}x{S} pixel frame (x right, y down, top-left = 0,0). 1 px = {meta['size']/S:.2f} m. Black = no data.\n"
            f"Task: trace the MAIN PAVED CARRIAGEWAY (asphalt with lane markings) using the OUTER EDGES of the pavement; exclude grass verges, "
            f"separate cycle/foot paths, gravel tracks, ditches and yards. Travel direction: {a.hint or bearing_text(a.hint_bearing)}; left/right are relative to travel. "
            f"Each polyline has 8-14 points ordered from where the road enters the window to where it leaves. exit_point = where the centreline reaches the window border.")
    b64 = [b64png(i) for i in imgs]
    if a.dry_run:
        print(f"[dry-run] model={a.model} images={len(b64)} ({S}x{S}) prompt chars={len(base)}\n{base}\n"); return None
    tr = call_model(client, a.model, base, b64, TRACE_SCHEMA, "road_trace"); hist = [tr]
    for k in range(a.rounds):
        ov = draw(grid_rgb, [(tr["left_edge"], (0, 255, 255)), (tr["right_edge"], (255, 0, 255)), (tr["centerline"], (255, 255, 0))])
        chk = (base + "\n\nThe FIRST image is an OVERLAY of a first attempt (cyan=left edge, magenta=right edge, yellow=centreline); the others are the clean renders. "
               "Check whether each line sits on the outer pavement edge along its whole length and on the correct road; fix anything off and return the full corrected polylines.")
        tr = call_model(client, a.model, chk, [b64png(ov)] + b64, TRACE_SCHEMA, "road_trace"); hist.append(tr)
    json.dump(hist, open(f"{a.out_prefix}_trace.json", "w"), indent=1)
    polys = {k: tr[k] for k in ("left_edge", "right_edge", "centerline")}
    return write_outputs(a.out_prefix, meta, polys, dict(model=a.model, mode="trace", rounds=a.rounds, confidence=tr["confidence"], notes=tr["notes"], exit_point=tr["exit_point"]),
                         grid_rgb, a.step_m, a.hint_bearing)

def run_scan(a, meta, client):
    rows = [int(v) for v in a.rows.split(",")]
    reqs = []
    for yc in rows:
        ims = [band(a.rgb, yc)] + ([band(a.relief, yc)] if a.relief else [])
        prompt = (f"{'Two horizontal strips (true-colour RGB, then relief)' if a.relief else 'A horizontal strip (true-colour RGB)'} cut from a top-down view of a road "
                  f"in a point-cloud render, north up. The ruler on the top and bottom edges gives the x coordinate in a {S}-px-wide frame (labels every 50, ticks every 10; 100 px = {meta['size']/10:.0f} m). "
                  f"The thin RED horizontal line is the scanline. The main road runs roughly {a.hint or bearing_text(a.hint_bearing)}. "
                  f"Read from the ruler the x where the red line crosses the WEST (smaller x) and EAST (larger x) OUTER edges of the MAIN ASPHALT CARRIAGEWAY "
                  f"(grey asphalt with lane markings). Exclude grass verges, the narrow separate cycle/foot path, dirt tracks, ditches and yards. Be precise to ~5 px.")
        reqs.append((yc, prompt, [b64png(i) for i in ims]))
    if a.dry_run:
        print(f"[dry-run] model={a.model} scanlines={rows} images/call={len(reqs[0][2])}\n{reqs[0][1]}\n"); return None
    def one(r):
        yc, prompt, b64 = r
        try: return yc, call_model(client, a.model, prompt, b64, SCAN_SCHEMA, "road_edges")
        except Exception as e: return yc, {"error": str(e)}
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(one, reqs))
    json.dump(res, open(f"{a.out_prefix}_trace.json", "w"), indent=1)
    west = [{"x": r["west_edge_x"], "y": yc} for yc, r in res if "error" not in r]
    east = [{"x": r["east_edge_x"], "y": yc} for yc, r in res if "error" not in r]
    mid = [{"x": (w["x"] + e["x"]) / 2, "y": w["y"]} for w, e in zip(west, east)]
    failed = [yc for yc, r in res if "error" in r]
    return write_outputs(a.out_prefix, meta, {"west_edge": west, "east_edge": east, "centerline": mid},
                         dict(model=a.model, mode="scan", rows=rows, failed_rows=failed, confidences=[r.get("confidence") for _, r in res]),
                         gridify(a.rgb), a.step_m, a.hint_bearing)

def main():
    global MAX_OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["trace", "scan"], nargs="?")
    ap.add_argument("--model", help="OpenAI model id (required for trace/scan; see --list-models)")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--rgb"); ap.add_argument("--relief"); ap.add_argument("--meta", help="<piece>_meta.json from piece_tools.py")
    ap.add_argument("--hint-bearing", type=float, help="travel direction, compass degrees (0=N,90=E,180=S,270=W)")
    ap.add_argument("--hint", help="free-text travel direction (overrides the bearing wording in the prompt)")
    ap.add_argument("--rounds", type=int, default=0, help="trace mode: self-check rounds (default 0)")
    ap.add_argument("--rows", default="60,170,280,390,500,610,720,830,940", help="scan mode: scanline rows in the 1000-px frame")
    ap.add_argument("--max-output-tokens", type=int, default=MAX_OUT); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--step-m", type=float, default=100.0)
    ap.add_argument("--out-prefix", default="vlm_openai"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.list_models:
        for m in sorted(x.id for x in get_client().models.list()): print(m)
        return
    if not (a.mode and a.model and a.rgb and a.meta): ap.error("mode, --model, --rgb and --meta are required")
    MAX_OUT = a.max_output_tokens
    meta = json.load(open(a.meta)); client = None if a.dry_run else get_client()
    out = run_trace(a, meta, client) if a.mode == "trace" else run_scan(a, meta, client)
    if out is not None: print(json.dumps(out, indent=1)); print(f"wrote {a.out_prefix}_trace.json, _world.csv, _overlay.png, _summary.json")

if __name__ == "__main__":
    main()
