#!/usr/bin/env python3
"""Export ULM tracks from pkl to compact binary format for the web viewer.

Usage:
    python export_tracks.py --input <pkl> --output-dir ulm-tracks/data/ --min-length 35
    python export_tracks.py --input <pkl> --h5 <file.h5> --output-dir data/ --min-length 15

Binary format (tracks.bin):
    Header (64 bytes):
        0:  uint32  magic         0x554C4D54 ("ULMT")
        4:  uint32  version       3
        8:  uint32  n_tracks
        12: uint32  total_points
        16: float32 max_speed     (mm/frame, after smoothing)
        20: 3xf32   bounds_min    (x_min, y_min, z_min) mm
        32: 3xf32   bounds_max    (x_max, y_max, z_max) mm
        44: padding to 64 bytes

    Track Table (n_tracks x 8 bytes):
        Per track: uint32 point_offset, uint32 length

    Point Data (total_points x 24 bytes):
        Per point: float32 x, float32 y, float32 z, float32 frame_index, float32 speed, float32 intensity
"""

import argparse
import pickle
import struct
import os
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates


def smooth_track_speeds(positions, frames, sigma=3.0):
    """Compute Gaussian-smoothed speed (mm/frame) at each point along a track.

    Velocity is computed from finite differences, then each component is
    smoothed with a 1D Gaussian, and the speed is taken as the magnitude.
    """
    n = len(positions)
    if n < 2:
        return np.zeros(n, dtype=np.float32)

    # Finite-difference velocity at each segment midpoint
    dp = np.diff(positions, axis=0)  # (N-1, 3)
    df = np.diff(frames).astype(np.float64)  # (N-1,)
    df[df == 0] = 1.0

    vel = dp / df[:, np.newaxis]  # (N-1, 3) mm/frame

    # Extend to N points by duplicating endpoints
    vel_full = np.empty((n, 3), dtype=np.float64)
    vel_full[0] = vel[0]
    vel_full[-1] = vel[-1]
    # Average adjacent segments for interior points
    vel_full[1:-1] = 0.5 * (vel[:-1] + vel[1:])

    # Gaussian smooth each velocity component independently
    if n > 2 * sigma:
        for axis in range(3):
            vel_full[:, axis] = gaussian_filter1d(vel_full[:, axis], sigma=sigma)

    # Speed = magnitude
    speeds = np.linalg.norm(vel_full, axis=1).astype(np.float32)
    return speeds


def lookup_intensities(
    tracks,
    all_speeds,
    h5_path,
    grid_x,
    grid_y,
    grid_z,
    pkl_n_acquisitions=None,
    svd_cutoff=0.0,
):
    """Look up B-mode intensity at each track point from compound images in H5.

    Args:
        tracks: list of track dicts with 'positions' (N,3) mm and 'frames' (N,)
        all_speeds: list of speed arrays (not used, just for length reference)
        h5_path: path to H5 file with compound images
        grid_x, grid_y, grid_z: coordinate grids (elev, z, x) in mm
        pkl_n_acquisitions: number of acquisitions the pkl was generated from
            (used to detect subset mismatch and pick the right acqs from H5)
        svd_cutoff: SVD low cutoff fraction (0-1). If > 0, applies SVD filtering
            per acquisition before sampling intensity (removes tissue signal).

    Returns:
        list of intensity arrays, one per track, normalized to [0, 1]
    """
    import h5py
    import torch
    from caterpillar.imaging.doppler import svd_filter_fast

    n_elev, n_z, n_x = grid_x.shape

    # Grid bounds for mm -> fractional index conversion
    x_min, x_max = float(grid_x[0, 0, 0]), float(grid_x[0, 0, -1])
    y_min, y_max = float(grid_y[0, 0, 0]), float(grid_y[-1, 0, 0])
    z_min, z_max = float(grid_z[0, 0, 0]), float(grid_z[0, -1, 0])

    print(f"  Grid shape: ({n_elev}, {n_z}, {n_x})")
    print(f"  X range: [{x_min:.2f}, {x_max:.2f}] mm")
    print(f"  Y range: [{y_min:.2f}, {y_max:.2f}] mm")
    print(f"  Z range: [{z_min:.2f}, {z_max:.2f}] mm")

    # Find max global frame index across all tracks
    max_track_frame = max(int(t["frames"].max()) for t in tracks)

    # Build per-track arrays of (global_frame, x, y, z)
    # Collect all points with their track/point indices for batch processing
    all_intensities = [np.ones(len(s), dtype=np.float32) for s in all_speeds]

    with h5py.File(h5_path, "r") as f:
        all_acq_ids = sorted(int(k) for k in f["acquisitions"].keys())
        n_h5_acqs = len(all_acq_ids)

        # Determine which acquisitions to use
        # If the pkl was generated from fewer acqs than the H5 has, the pkl
        # used the LAST pkl_n_acquisitions acqs (streaming pipeline typically
        # uses --acq-start). We match by taking the last N acqs from the H5.
        if pkl_n_acquisitions is not None and pkl_n_acquisitions < n_h5_acqs:
            # Take the last pkl_n_acquisitions from the sorted list
            acq_ids = all_acq_ids[-pkl_n_acquisitions:]
            print(
                f"  H5 has {n_h5_acqs} acquisitions, pkl used {pkl_n_acquisitions}"
                f" -- using last {pkl_n_acquisitions} (acq IDs {acq_ids[0]}..{acq_ids[-1]})"
            )
        else:
            acq_ids = all_acq_ids

        print(f"  Using {len(acq_ids)} acquisitions from H5")

        # Build cumulative frame mapping: for each acq, what's the global frame offset?
        acq_frame_offsets = []  # (acq_id, global_start, n_frames)
        global_offset = 0
        for acq_id in acq_ids:
            compound_ds = f[f"acquisitions/{acq_id}/meta/compound_image"]
            n_frames = compound_ds.shape[0]
            acq_frame_offsets.append((acq_id, global_offset, n_frames))
            global_offset += n_frames
        total_global_frames = global_offset
        print(f"  Total global frames: {total_global_frames}")

        # Validate: max track frame should be < total_global_frames
        if max_track_frame >= total_global_frames:
            print(
                f"  WARNING: max track frame ({max_track_frame}) >= total H5 frames "
                f"({total_global_frames}). Frame-to-acquisition mapping may be wrong!"
            )
        else:
            print(f"  Max track frame: {max_track_frame} (OK, < {total_global_frames})")

        # Group track points by acquisition for efficient loading
        # Build a flat list of all points with their track/point index
        point_records = []  # (track_idx, point_idx, global_frame, x_mm, y_mm, z_mm)
        for ti, t in enumerate(tracks):
            pos = t["positions"]
            frames = t["frames"]
            for pi in range(len(frames)):
                point_records.append((
                    ti, pi, int(frames[pi]),
                    float(pos[pi, 0]), float(pos[pi, 1]), float(pos[pi, 2])
                ))

        # Sort by global frame to group by acquisition
        point_records.sort(key=lambda r: r[2])

        # Process one acquisition at a time
        rec_idx = 0
        for acq_id, acq_start, acq_n_frames in acq_frame_offsets:
            acq_end = acq_start + acq_n_frames

            # Collect points belonging to this acquisition
            acq_points = []
            while rec_idx < len(point_records) and point_records[rec_idx][2] < acq_end:
                rec = point_records[rec_idx]
                if rec[2] >= acq_start:
                    acq_points.append(rec)
                rec_idx += 1

            if not acq_points:
                continue

            # Load compound image for this acquisition
            compound_raw = np.array(
                f[f"acquisitions/{acq_id}/meta/compound_image"]
            )  # (frames, elev, z, x) complex64

            # SVD filter to isolate blood/bubble signal (GPU-accelerated)
            if svd_cutoff > 0:
                compound_torch = torch.from_numpy(compound_raw).cuda()
                filtered = svd_filter_fast(compound_torch, low_cutoff=svd_cutoff)
                compound = filtered.abs().cpu().numpy()
                del compound_torch, filtered
            else:
                compound = np.abs(compound_raw)

            for ti, pi, gframe, x_mm, y_mm, z_mm in acq_points:
                frame_in_acq = gframe - acq_start

                # Convert mm -> fractional pixel indices
                if n_x > 1:
                    x_idx = (x_mm - x_min) / (x_max - x_min) * (n_x - 1)
                else:
                    x_idx = 0.0
                if n_elev > 1:
                    elev_idx = (y_mm - y_min) / (y_max - y_min) * (n_elev - 1)
                else:
                    elev_idx = 0.0
                if n_z > 1:
                    z_idx = (z_mm - z_min) / (z_max - z_min) * (n_z - 1)
                else:
                    z_idx = 0.0

                # Sample compound[frame_in_acq] at (elev_idx, z_idx, x_idx)
                coords = np.array([[elev_idx], [z_idx], [x_idx]])
                val = map_coordinates(
                    compound[frame_in_acq], coords, order=1, mode="nearest"
                )[0]
                all_intensities[ti][pi] = val

    # Normalize to [0, 1] using 1st-99th percentile
    all_vals = np.concatenate(all_intensities)
    p1, p99 = np.percentile(all_vals, [1, 99])
    print(f"  Intensity range: [{all_vals.min():.4f}, {all_vals.max():.4f}]")
    print(f"  Normalization percentiles: p1={p1:.4f}, p99={p99:.4f}")

    if p99 > p1:
        for i in range(len(all_intensities)):
            all_intensities[i] = np.clip(
                (all_intensities[i] - p1) / (p99 - p1), 0.0, 1.0
            ).astype(np.float32)
    else:
        for i in range(len(all_intensities)):
            all_intensities[i] = np.ones_like(all_intensities[i])

    return all_intensities


def export_tracks(
    input_path,
    output_dir,
    min_length=35,
    use_smoothed=True,
    sigma=3.0,
    h5_path=None,
    svd_cutoff=0.0,
):
    print(f"Loading {input_path}...")
    with open(input_path, "rb") as f:
        data = pickle.load(f)

    key = "tracks_smoothed" if use_smoothed and "tracks_smoothed" in data else "tracks"
    all_tracks = data[key]
    print(f"Total tracks ({key}): {len(all_tracks)}")

    # Filter by minimum length
    tracks = [t for t in all_tracks if t["length"] >= min_length]
    print(f"Tracks with length >= {min_length}: {len(tracks)}")

    if len(tracks) == 0:
        print("No tracks pass the filter. Try a lower --min-length.")
        return

    n_tracks = len(tracks)
    total_points = sum(t["length"] for t in tracks)

    # Pre-compute smoothed speeds for all tracks
    max_speed = 0.0
    all_mins = []
    all_maxs = []
    all_speeds = []

    for t in tracks:
        pos = t["positions"]  # (N, 3) in mm
        frames = t["frames"]  # (N,)
        all_mins.append(pos.min(axis=0))
        all_maxs.append(pos.max(axis=0))

        speeds = smooth_track_speeds(pos, frames, sigma=sigma)
        all_speeds.append(speeds)
        if len(speeds) > 0:
            track_max = speeds.max()
            if track_max > max_speed:
                max_speed = float(track_max)

    bounds_min = np.min(all_mins, axis=0).astype(np.float32)
    bounds_max = np.max(all_maxs, axis=0).astype(np.float32)

    # Look up B-mode intensities if H5 provided
    if h5_path is not None:
        print(f"Looking up B-mode intensities from {h5_path}...")
        grid_x = data["grid_x"]  # (elev, z, x) in mm
        grid_y = data["grid_y"]
        grid_z = data["grid_z"]
        pkl_n_acquisitions = data.get("n_acquisitions")
        all_intensities = lookup_intensities(
            tracks, all_speeds, h5_path, grid_x, grid_y, grid_z,
            pkl_n_acquisitions=pkl_n_acquisitions,
            svd_cutoff=svd_cutoff,
        )
    else:
        # Default: all intensities = 1.0
        all_intensities = [np.ones(len(s), dtype=np.float32) for s in all_speeds]

    bytes_per_point = 24  # 6 floats
    print(f"Total points: {total_points}")
    print(f"Max speed (smoothed, sigma={sigma}): {max_speed:.4f} mm/frame")
    print(f"Bounds min: {bounds_min}")
    print(f"Bounds max: {bounds_max}")
    print(
        f"Estimated file size: {(64 + n_tracks * 8 + total_points * bytes_per_point) / 1e6:.1f} MB"
    )

    # Build binary
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "tracks.bin")

    with open(output_path, "wb") as f:
        # Header (64 bytes)
        header = struct.pack(
            "<IIIIf3f3f",
            0x554C4D54,  # magic "ULMT"
            3,  # version
            n_tracks,
            total_points,
            max_speed,
            *bounds_min.tolist(),
            *bounds_max.tolist(),
        )
        header += b"\x00" * (64 - len(header))
        f.write(header)

        # Track table
        offset = 0
        for t in tracks:
            length = t["length"]
            f.write(struct.pack("<II", offset, length))
            offset += length

        # Point data: x, y, z, frame, speed, intensity per point (24 bytes each)
        for t, speeds, intensities in zip(tracks, all_speeds, all_intensities):
            pos = t["positions"].astype(np.float32)  # (N, 3)
            frames = t["frames"].astype(np.float32)  # (N,)
            point_data = np.column_stack(
                [
                    pos,
                    frames[:, np.newaxis],
                    speeds[:, np.newaxis],
                    intensities[:, np.newaxis],
                ]
            )  # (N, 6)
            f.write(point_data.tobytes())

    print(f"Written: {output_path} ({os.path.getsize(output_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export ULM tracks to binary format")
    parser.add_argument("--input", required=True, help="Path to .pkl file")
    parser.add_argument("--output-dir", default="data/", help="Output directory")
    parser.add_argument(
        "--min-length", type=int, default=35, help="Minimum track length"
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=10.0,
        help="Gaussian smoothing sigma for velocity",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Use raw tracks instead of smoothed",
    )
    parser.add_argument(
        "--h5",
        type=str,
        default=None,
        help="Path to H5 file for B-mode intensity lookup",
    )
    parser.add_argument(
        "--svd-cutoff",
        type=float,
        default=0.0,
        help="SVD low cutoff for intensity lookup (0 = raw, 0.1 = remove 10%% tissue)",
    )
    args = parser.parse_args()

    export_tracks(
        args.input,
        args.output_dir,
        args.min_length,
        use_smoothed=not args.raw,
        sigma=args.sigma,
        h5_path=args.h5,
        svd_cutoff=args.svd_cutoff,
    )
