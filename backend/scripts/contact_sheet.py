"""Serve a static HTML contact sheet of extracted keyframes and blur scores on localhost:8001."""

from __future__ import annotations

import argparse
import html
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from measurescan.config import get_settings
from measurescan.frames import FrameInfo, extract_keyframes


def build_contact_sheet_html(
    frames: list[FrameInfo],
    video_name: str,
    blur_threshold: float,
) -> str:
    """Generate a self-contained static HTML contact sheet for the kept keyframes."""
    blurs = [f.blur_score for f in frames]
    min_blur = min(blurs) if blurs else 0.0
    max_blur = max(blurs) if blurs else 0.0
    med_blur = sorted(blurs)[len(blurs) // 2] if blurs else 0.0
    t_start = frames[0].timestamp if frames else 0.0
    t_end = frames[-1].timestamp if frames else 0.0

    cards = []
    for seq_idx, frame in enumerate(frames, start=1):
        fname = html.escape(frame.path.name)
        cards.append(
            f"""
            <article class="card">
              <img src="frames/{fname}" alt="Frame {seq_idx:04d}" loading="lazy" />
              <div class="meta">
                <span class="badge">#{seq_idx:04d}</span>
                <span class="blur">Blur: <strong>{frame.blur_score:.1f}</strong></span>
              </div>
              <div class="sub">
                <span>idx {frame.index}</span>
                <span>t = {frame.timestamp:.2f}s</span>
              </div>
            </article>
            """.strip()
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MeasureScan — Keyframe Contact Sheet ({html.escape(video_name)})</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #34d399;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding: 16px 20px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      margin-bottom: 20px;
    }}
    h1 {{ margin: 0; font-size: 1.25rem; }}
    .stats {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 0.875rem;
      color: var(--muted);
    }}
    .stat {{
      background: rgba(15, 23, 42, 0.7);
      border: 1px solid var(--border);
      padding: 6px 10px;
      border-radius: 8px;
    }}
    .stat strong {{ color: var(--text); }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
      gap: 14px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .card img {{
      width: 100%;
      aspect-ratio: 9 / 16;
      max-height: 240px;
      object-fit: cover;
      display: block;
      background: #020617;
    }}
    .meta {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 8px 10px 2px;
      font-size: 0.82rem;
    }}
    .badge {{
      color: var(--accent);
      font-weight: 600;
    }}
    .blur strong {{
      color: var(--ok);
    }}
    .sub {{
      display: flex;
      justify-content: space-between;
      padding: 2px 10px 8px;
      font-size: 0.75rem;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>MeasureScan Keyframe Contact Sheet</h1>
      <div style="color: var(--muted); font-size: 0.85rem; margin-top: 4px;">
        Source: <code>{html.escape(video_name)}</code>
      </div>
    </div>
    <div class="stats">
      <div class="stat">Kept: <strong>{len(frames)}</strong></div>
      <div class="stat">Blur threshold: <strong>{blur_threshold:.1f}</strong></div>
      <div class="stat">Min / Med / Max blur: <strong>{min_blur:.1f} / {med_blur:.1f} / {max_blur:.1f}</strong></div>
      <div class="stat">Span: <strong>{t_start:.2f}s &ndash; {t_end:.2f}s</strong></div>
    </div>
  </header>
  <main class="grid">
    {"".join(cards)}
  </main>
</body>
</html>
"""


def prepare_contact_sheet(video_path: Path, out_dir: Path, refresh: bool = False) -> Path:
    """Extract keyframes if needed and write static index.html into out_dir."""
    settings = get_settings()
    frames_dir = out_dir / "frames"
    meta_file = out_dir / "frames_meta.json"

    if refresh or not meta_file.is_file() or not list(frames_dir.glob("*.jpg")):
        frames = extract_keyframes(video_path, frames_dir, target=(50, 100), max_frames=100)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(
            json.dumps(
                [
                    {
                        "filename": f.path.name,
                        "index": f.index,
                        "timestamp": f.timestamp,
                        "blur_score": f.blur_score,
                    }
                    for f in frames
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        frames = [
            FrameInfo(
                path=frames_dir / item["filename"],
                index=int(item["index"]),
                timestamp=float(item["timestamp"]),
                blur_score=float(item["blur_score"]),
            )
            for item in raw
        ]

    html_content = build_contact_sheet_html(frames, video_path.name, settings.blur_threshold)
    index_path = out_dir / "index.html"
    index_path.write_text(html_content, encoding="utf-8")
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve MeasureScan keyframe contact sheet.")
    parser.add_argument(
        "--video",
        type=Path,
        default=REPO_ROOT / "data" / "samples" / "sample.mp4",
        help="Path to input video.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "jobs" / "contact_sheet",
        help="Directory to store extracted frames and static HTML.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--refresh", action="store_true", help="Re-extract keyframes before serving.")
    args = parser.parse_args()

    prepare_contact_sheet(args.video, args.out_dir, refresh=args.refresh)
    handler = partial(SimpleHTTPRequestHandler, directory=str(args.out_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving contact sheet at http://{args.host}:{args.port}/ (dir: {args.out_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
