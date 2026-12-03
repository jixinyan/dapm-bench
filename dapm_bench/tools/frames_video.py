"""An episode's recorded frames (the server's ``--record-hz``: ``frames/<cam>/<sim time>.npz``) as one mp4, the
cameras side by side, the simulated time written in the corner.

    python -m dapm_bench.tools.frames_video SERVER_OUT_DIR [--cams head left_wrist right_wrist] [--fps 4]
        [--out video.mp4]

Needs ffmpeg on PATH (H.264, so a browser plays it) and OpenCV (to write the time).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

CAMS = ("head", "left_wrist", "right_wrist")


def frame_times(folder: Path) -> list[tuple[float, Path]]:
    out = []
    for path in Path(folder).glob("*.npz"):
        try:
            out.append((float(path.stem), path))
        except ValueError:
            continue
    return sorted(out)


def tile(frames: list[np.ndarray]) -> np.ndarray:
    """Frames side by side, each scaled to the first one's height."""
    h = frames[0].shape[0]
    parts = []
    for f in frames:
        f = np.asarray(f, np.uint8)[..., :3]
        if f.shape[0] != h:   # nearest neighbour: enough for pictures shown side by side
            w = round(f.shape[1] * h / f.shape[0])
            rows = (np.arange(h) * f.shape[0] / h).astype(int)
            cols = (np.arange(w) * f.shape[1] / w).astype(int)
            f = f[rows][:, cols]
        parts.append(f)
    return np.concatenate(parts, axis=1)


def scale_to_width(img: np.ndarray, width: int | None) -> np.ndarray:
    """The picture scaled to ``width`` columns, aspect kept (OpenCV area filter); None: unchanged."""
    if width is None or img.shape[1] == width:
        return img
    import cv2

    return cv2.resize(img, (width, max(1, round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)


def write_video(server_dir: Path, out: Path, cams=CAMS, fps: float = 4.0, width: int | None = None) -> Path:
    import cv2

    frames_dir = Path(server_dir) / "frames"
    cams = [c for c in cams if (frames_dir / c).is_dir()]
    if not cams:
        raise FileNotFoundError(f"no recorded frames under {frames_dir}")
    times = {c: dict(frame_times(frames_dir / c)) for c in cams}
    common = sorted(set.intersection(*(set(t) for t in times.values())))
    if not common:
        raise FileNotFoundError(f"no frame time shared by {cams}")
    first = scale_to_width(tile([np.load(times[c][common[0]])["rgb"] for c in cams]), width)
    h, w = first.shape[:2]
    h, w = h - h % 2, w - w % 2
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                             str(out)], stdin=subprocess.PIPE)
    for t in common:
        img = np.ascontiguousarray(scale_to_width(tile([np.load(times[c][t])["rgb"] for c in cams]), width)[:h, :w])
        cv2.putText(img, f"t = {t:6.1f} s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out}")
    return Path(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("server_dir", type=Path)
    ap.add_argument("--cams", nargs="+", default=list(CAMS))
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--width", type=int, default=None, help="scale the tiled frame to this width")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    print(write_video(args.server_dir, args.out or args.server_dir / "video.mp4", args.cams, args.fps, args.width))


if __name__ == "__main__":
    main()
