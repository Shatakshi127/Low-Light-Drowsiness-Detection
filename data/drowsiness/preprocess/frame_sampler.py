import numpy as np


def uniform_sample(frames, num_frames: int):
    if len(frames) <= num_frames:
        return frames

    indices = np.linspace(0, len(frames) - 1, num_frames).astype(int)
    return [frames[i] for i in indices]


def sliding_window(frames, window_size: int, stride: int):
    windows = []
    for i in range(0, len(frames) - window_size + 1, stride):
        windows.append(frames[i : i + window_size])
    return windows
