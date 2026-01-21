from __future__ import annotations

from pathlib import Path
from typing import Optional, List

import imageio
import numpy as np


def save_frames_as_mp4(
    frames: List[np.ndarray],
    output_path: Path,
    fps: int = 30,
) -> None:
    """
    Save list of RGB frames to MP4 video using imageio.

    frames: list of numpy arrays shape (H, W, 3)
    output_path: output mp4 file path
    fps: frames per second
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # imageio expects uint8 frames
    frames_uint8 = [frame.astype(np.uint8) for frame in frames]

    # Save MP4
    imageio.mimsave(str(output_path), frames_uint8, fps=fps)
