#!/usr/bin/env python3
"""Velocity-intensity spectrogram from exported ULM tracks.

X axis: time (frame index, moving window)
Y axis: velocity (speed in mm/frame)
Color: summed intensity of detections in each (time, velocity) bin

Usage:
    python velocity_spectrum.py [--input data/tracks.bin] [--window 480] [--step 120] [--bins 100]
"""

import argparse
import struct
import numpy as np
import matplotlib.pyplot as plt


def load_tracks_bin(path):
    """Load point data from tracks.bin (version 3: 6 floats per point)."""
    with open(path, "rb") as f:
        header = f.read(64)
        magic, version, n_tracks, total_points, max_speed = struct.unpack(
            "<IIIIf", header[:20]
        )
        if version >= 3:
            fpp = 6
        else:
            fpp = 5

        # Skip track table
        f.read(n_tracks * 8)

        # Read all point data
        raw = np.frombuffer(f.read(total_points * fpp * 4), dtype=np.float32)
        points = raw.reshape(-1, fpp)

    return points, max_speed


def build_spectrogram(points, window, step, n_velocity_bins, max_speed):
    """Build velocity-intensity spectrogram with moving window.

    Args:
        points: (N, 6) array [x, y, z, frame, speed, intensity]
        window: window width in frames
        step: step size in frames
        n_velocity_bins: number of velocity bins
        max_speed: max speed for binning

    Returns:
        spectrogram: (n_velocity_bins, n_time_bins) intensity sums
        time_centers: center frame of each time bin
        vel_edges: velocity bin edges
    """
    frames = points[:, 3]
    speeds = points[:, 4]
    intensities = points[:, 5] if points.shape[1] >= 6 else np.ones(len(points))

    frame_min, frame_max = frames.min(), frames.max()

    # Velocity bins
    vel_edges = np.linspace(0, max_speed, n_velocity_bins + 1)

    # Time windows
    starts = np.arange(frame_min, frame_max - window + 1, step)
    n_time_bins = len(starts)
    time_centers = starts + window / 2

    spectrogram = np.zeros((n_velocity_bins, n_time_bins), dtype=np.float64)

    # Sort by frame for efficient windowing
    order = np.argsort(frames)
    frames_sorted = frames[order]
    speeds_sorted = speeds[order]
    intensities_sorted = intensities[order]

    for ti, t_start in enumerate(starts):
        t_end = t_start + window
        # Binary search for window bounds
        lo = np.searchsorted(frames_sorted, t_start, side="left")
        hi = np.searchsorted(frames_sorted, t_end, side="left")

        if lo >= hi:
            continue

        win_speeds = speeds_sorted[lo:hi]
        win_intensities = intensities_sorted[lo:hi]

        # Weighted histogram: sum intensities per velocity bin
        hist, _ = np.histogram(
            win_speeds, bins=vel_edges, weights=win_intensities
        )
        spectrogram[:, ti] = hist

    return spectrogram, time_centers, vel_edges


def main():
    parser = argparse.ArgumentParser(description="Velocity-intensity spectrogram")
    parser.add_argument("--input", default="data/tracks.bin", help="tracks.bin path")
    parser.add_argument(
        "--window", type=int, default=480, help="Moving window width (frames)"
    )
    parser.add_argument(
        "--step", type=int, default=120, help="Window step size (frames)"
    )
    parser.add_argument(
        "--bins", type=int, default=80, help="Number of velocity bins"
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=None,
        help="Max speed for Y axis (default: from data)",
    )
    parser.add_argument(
        "--fps", type=float, default=240.0, help="Frame rate in Hz (for axis labels)"
    )
    parser.add_argument("--log", action="store_true", help="Log-scale color")
    parser.add_argument("--output", type=str, default=None, help="Save to file")
    args = parser.parse_args()

    print(f"Loading {args.input}...")
    points, data_max_speed = load_tracks_bin(args.input)
    print(f"  {len(points)} points, max_speed={data_max_speed:.4f} mm/frame")

    max_speed = args.max_speed if args.max_speed is not None else data_max_speed
    print(
        f"Building spectrogram: window={args.window}, step={args.step}, "
        f"bins={args.bins}, max_speed={max_speed:.4f}"
    )

    spectrogram, time_centers, vel_edges = build_spectrogram(
        points, args.window, args.step, args.bins, max_speed
    )

    fps = args.fps
    vel_centers_mms = 0.5 * (vel_edges[:-1] + vel_edges[1:]) * fps  # mm/s
    time_centers_s = time_centers / fps  # seconds

    print(f"  Spectrogram shape: {spectrogram.shape} (velocity x time)")
    print(f"  Max intensity sum: {spectrogram.max():.1f}")
    print(f"  Non-zero bins: {(spectrogram > 0).sum()} / {spectrogram.size}")

    # Plot
    fig, ax = plt.subplots(figsize=(14, 2.5))

    data = spectrogram
    if args.log:
        data = np.log1p(data)

    im = ax.pcolormesh(
        time_centers_s,
        vel_centers_mms,
        data,
        shading="nearest",
        cmap="inferno",
        rasterized=True,
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (mm/s)")
    ax.set_title("Velocity-Intensity Spectrogram")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("log(1 + summed intensity)" if args.log else "Summed intensity")

    fig.tight_layout()

    if args.output:
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
