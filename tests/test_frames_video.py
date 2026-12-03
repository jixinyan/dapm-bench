"""Tiling recorded camera frames into one video frame (dapm_bench/tools/frames_video.py)."""

import numpy as np

from dapm_bench.tools.frames_video import frame_times, tile


def test_tile_puts_cameras_side_by_side_at_common_height():
    head = np.zeros((240, 320, 3), np.uint8)
    wrist = np.full((120, 160, 3), 255, np.uint8)
    out = tile([head, wrist])
    assert out.shape == (240, 320 + 320, 3)          # the wrist frame scaled to the head's height
    assert out[:, 320:].min() == 255 and out[:, :320].max() == 0


def test_frame_times_from_file_names(tmp_path):
    for t in (2.0, 0.5, 10.25):
        np.savez_compressed(tmp_path / f"{t:09.3f}.npz", rgb=np.zeros((2, 2, 3), np.uint8))
    assert [t for t, _ in frame_times(tmp_path)] == [0.5, 2.0, 10.25]


def test_scale_to_width_keeps_aspect_and_even_size():
    import pytest

    pytest.importorskip("cv2")
    from dapm_bench.tools.frames_video import scale_to_width

    out = scale_to_width(np.full((240, 960, 3), 7, np.uint8), 480)
    assert out.shape == (120, 480, 3) and (out == 7).all()
    assert scale_to_width(np.zeros((10, 20, 3), np.uint8), None).shape == (10, 20, 3)


def test_write_video_width(tmp_path):
    import shutil
    import subprocess

    import pytest

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg not installed")
    pytest.importorskip("cv2")
    from dapm_bench.tools.frames_video import write_video

    for cam in ("head", "left_wrist"):
        (tmp_path / "frames" / cam).mkdir(parents=True)
        for t in (0.0, 0.5, 1.0):
            np.savez_compressed(tmp_path / "frames" / cam / f"{t:09.3f}.npz", rgb=np.zeros((120, 160, 3), np.uint8))
    out = write_video(tmp_path, tmp_path / "v.mp4", cams=("head", "left_wrist"), fps=8, width=200)
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout
    assert size.strip() == "200,74"
