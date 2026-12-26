from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from ultralytics import YOLO
import csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "yolov8s-pose.pt"

JOINTS = [
    "right_elbow", "left_elbow",
    "right_shoulder", "left_shoulder",
    "right_hip", "left_hip",
    "right_knee", "left_knee",
    "right_shoulder_2", "left_shoulder_2",
    "right_hip_2", "left_hip_2",
]

ALL_JOINTS = {
    "right_elbow": [10, 8, 6],
    "right_shoulder": [8, 6, 12],
    "left_elbow": [9, 7, 5],
    "left_shoulder": [7, 5, 11],
    "right_hip": [6, 12, 14],
    "right_knee": [12, 14, 16],
    "left_hip": [5, 11, 13],
    "left_knee": [11, 13, 15],
    "right_shoulder_2": [8, 6, 5],
    "left_shoulder_2": [7, 5, 6],
    "right_hip_2": [14, 12, 11],
    "left_hip_2": [13, 11, 12],
}

BAD_VIDEOS = [
    "football_bad_form_11.mp4",
    "football_bad_form_12.mp4",
]

GOOD_VIDEOS = [
     "football_good_form_11.mp4",
    "football_good_form_12.mp4",
    "football_good_form_13.mp4",
    "football_good_form_14.mp4",
    "football_good_form_15.mp4",
    "football_good_form_16.mp4",
]

PROGRESS_GRID = np.linspace(0, 100, 101)


def _csv_columns():
    cols = [
        "video_label",
        "video_path",
        "swing_progress_pct",
        "frame_index",
        "timestamp_s",
    ]
    for joint_name in ALL_JOINTS:
        cols.extend([
            f"{joint_name}_angle",
            f"{joint_name}_min_confidence",
        ])
    return cols


def _build_video_csv_rows(video_name, resampled_data):
    """Build standardized CSV rows for a single video using resampled joint data.
    `resampled_data` is a dict with angle, min_confidence, frame_index, timestamp_s arrays."""
    video_path = PROJECT_DIR / video_name
    rows = []

    for i, progress_pct in enumerate(PROGRESS_GRID):
        row = {
            "video_label": Path(video_name).stem,
            "video_path": str(video_path),
            "swing_progress_pct": float(progress_pct),
            "frame_index": float(resampled_data["frame_index"][i]),
            "timestamp_s": float(resampled_data["timestamp_s"][i]),
        }

        for joint_name in ALL_JOINTS:
            angle_key = f"{joint_name}_angle"
            c_key = f"{joint_name}_min_confidence"

            if joint_name in resampled_data:
                row[angle_key] = float(resampled_data[joint_name]["angle"][i])
                row[c_key] = float(resampled_data[joint_name]["min_confidence"][i])
            else:
                row[angle_key] = -1
                row[c_key] = -1

        rows.append(row)

    return rows


def _write_video_csv(video_name, resampled_data):
    out_path = PROJECT_DIR / f"{Path(video_name).stem}_pose.csv"
    rows = _build_video_csv_rows(video_name, resampled_data)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_csv_columns())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved CSV export: {out_path}")
    return rows


def _write_group_summary_csv(group_name, grouped_results, video_names):
    out_path = PROJECT_DIR / f"{group_name}_summary.csv"
    rows = []

    for i, progress_pct in enumerate(PROGRESS_GRID):
        row = {
            "video_label": f"{group_name}_average",
            "video_path": "multiple_videos",
            "swing_progress_pct": float(progress_pct),
            "frame_index": float(np.mean([grouped_results[video_name]["frame_index"][i] for video_name in video_names])),
            "timestamp_s": float(np.mean([grouped_results[video_name]["timestamp_s"][i] for video_name in video_names])),
        }

        for joint_name in ALL_JOINTS:
            angle_stack = np.vstack([grouped_results[video_name][joint_name]["angle"] for video_name in video_names])
            confidence_stack = np.vstack([grouped_results[video_name][joint_name]["min_confidence"] for video_name in video_names])
            row[f"{joint_name}_angle"] = float(np.mean(angle_stack[:, i]))
            row[f"{joint_name}_min_confidence"] = float(np.mean(confidence_stack[:, i]))

        rows.append(row)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_csv_columns())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved CSV export: {out_path}")


def select_torch_device():
    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass

    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass

    return "cpu"


def compute_angle(start, mid, end):
    vector1 = mid - start
    vector2 = end - mid
    mag_v1 = np.linalg.norm(vector1)
    mag_v2 = np.linalg.norm(vector2)
    if mag_v1 == 0 or mag_v2 == 0:
        return 0.0

    cos_angle = np.dot(vector1, vector2) / (mag_v1 * mag_v2)
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


def analyze_video(model, device, video_name, inf_size=640):
    video_path = PROJECT_DIR / video_name
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30

    frame_count = 0
    times = []
    frame_indices = []
    timestamps = []
    angle_data = {joint: [] for joint in JOINTS}
    confidence_data = {joint: [] for joint in JOINTS}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        results = model(frame, verbose=False, imgsz=inf_size,
                        device=device, conf=0.5, iou=0.7, max_det=5)

        try:
            all_keypoints = results[0].keypoints.xy.cpu().numpy()
            all_keypoint_conf = None
            if getattr(results[0].keypoints, "conf", None) is not None:
                all_keypoint_conf = results[0].keypoints.conf.cpu().numpy()
            all_boxes = results[0].boxes.xyxy.cpu().numpy()
            if len(all_keypoints) == 0:
                continue

            box_areas = (all_boxes[:, 2] - all_boxes[:, 0]) * (all_boxes[:, 3] - all_boxes[:, 1])
            target_idx = int(np.argmax(box_areas))
            keypoints = all_keypoints[target_idx]

            current_angles = []
            for joint_name in JOINTS:
                joint_keypoints = ALL_JOINTS[joint_name]
                current_angles.append(compute_angle(
                    keypoints[joint_keypoints[0]],
                    keypoints[joint_keypoints[1]],
                    keypoints[joint_keypoints[2]],
                ))

                if all_keypoint_conf is not None:
                    joint_conf_values = [float(all_keypoint_conf[target_idx][point_idx]) for point_idx in joint_keypoints]
                    confidence_data[joint_name].append(float(min(joint_conf_values)))
                else:
                    confidence_data[joint_name].append(-1)

            times.append(frame_count / fps)
            frame_indices.append(frame_count)
            timestamps.append(frame_count / fps)
            for joint_name, angle in zip(JOINTS, current_angles):
                angle_data[joint_name].append(angle)
        except Exception:
            continue

    cap.release()
    if len(times) < 2:
        raise RuntimeError(f"Not enough pose data found for {video_name}")

    times = np.array(times)
    source_progress = (times - times[0]) / (times[-1] - times[0]) * 100
    result = {
        "frame_index": np.interp(PROGRESS_GRID, source_progress, np.array(frame_indices)),
        "timestamp_s": np.interp(PROGRESS_GRID, source_progress, np.array(timestamps)),
    }
    for joint in JOINTS:
        result[joint] = {
            "angle": np.interp(PROGRESS_GRID, source_progress, np.array(angle_data[joint])),
            "min_confidence": np.interp(PROGRESS_GRID, source_progress, np.array(confidence_data[joint])),
        }
    return result


def readable_joint_name(joint_name):
    return joint_name.replace("_", " ").title()


def set_joint_ylim(ax, series_list):
    values = np.concatenate([series for series in series_list if len(series) > 0])
    y_min = float(np.nanmin(values))
    y_max = float(np.nanmax(values))
    if y_max - y_min < 10:
        center = (y_max + y_min) / 2
        y_min, y_max = center - 5, center + 5
    else:
        padding = (y_max - y_min) * 0.12
        y_min -= padding
        y_max += padding
    ax.set_ylim(max(0, y_min), min(180, y_max))


def plot_layered(group_results, title, output_name):
    ncols = 3
    nrows = int(np.ceil(len(JOINTS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.1 * nrows), dpi=160)
    axes = np.array(axes).reshape(-1)
    fig.suptitle(title, fontsize=14)

    for idx, joint in enumerate(JOINTS):
        ax = axes[idx]
        joint_series = []
        for video_name, results in group_results.items():
            series = results[joint]["angle"]
            joint_series.append(series)
            ax.plot(PROGRESS_GRID, series, linewidth=1.7, alpha=0.78, label=Path(video_name).stem)

        mean_series = np.mean(np.vstack(joint_series), axis=0)
        ax.plot(PROGRESS_GRID, mean_series, color="black", linewidth=2.5, label="group mean")
        ax.set_title(readable_joint_name(joint), fontsize=10)
        ax.set_xlabel("Swing progress (%)", fontsize=9)
        ax.set_ylabel("Angle (degrees)", fontsize=9)
        ax.grid(True, alpha=0.35)
        ax.set_xlim(0, 100)
        set_joint_ylim(ax, joint_series)

    for idx in range(len(JOINTS), len(axes)):
        axes[idx].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), fontsize=9)
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(PROJECT_DIR / output_name, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_name}")


def plot_good_vs_bad_average(bad_results, good_results):
    ncols = 3
    nrows = int(np.ceil(len(JOINTS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.1 * nrows), dpi=160)
    axes = np.array(axes).reshape(-1)
    fig.suptitle("Average Good vs Bad Golf Swing Joint Angles", fontsize=14)

    for idx, joint in enumerate(JOINTS):
        ax = axes[idx]
        bad_stack = np.vstack([results[joint]["angle"] for results in bad_results.values()])
        good_stack = np.vstack([results[joint]["angle"] for results in good_results.values()])
        bad_mean = np.mean(bad_stack, axis=0)
        good_mean = np.mean(good_stack, axis=0)
        bad_std = np.std(bad_stack, axis=0)
        good_std = np.std(good_stack, axis=0)

        ax.plot(PROGRESS_GRID, bad_mean, color="#d62728", linewidth=2.4, label="bad average")
        ax.fill_between(PROGRESS_GRID, bad_mean - bad_std, bad_mean + bad_std,
                        color="#d62728", alpha=0.14)
        ax.plot(PROGRESS_GRID, good_mean, color="#2ca02c", linewidth=2.4, label="good average")
        ax.fill_between(PROGRESS_GRID, good_mean - good_std, good_mean + good_std,
                        color="#2ca02c", alpha=0.14)

        ax.set_title(readable_joint_name(joint), fontsize=10)
        ax.set_xlabel("Swing progress (%)", fontsize=9)
        ax.set_ylabel("Angle (degrees)", fontsize=9)
        ax.grid(True, alpha=0.35)
        ax.set_xlim(0, 100)
        set_joint_ylim(ax, [bad_mean - bad_std, bad_mean + bad_std, good_mean - good_std, good_mean + good_std])

    for idx in range(len(JOINTS), len(axes)):
        axes[idx].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    output_name = "good_vs_bad_average_output.png"
    fig.savefig(PROJECT_DIR / output_name, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_name}")


def main():
    device = select_torch_device()
    model = YOLO(str(MODEL_PATH))
    try:
        model.fuse()
    except Exception:
        pass

    bad_results = {}
    for video in BAD_VIDEOS:
        print(f"Analyzing {video}")
        bad_results[video] = analyze_video(model, device, video)
        try:
            _write_video_csv(video, bad_results[video])
        except Exception:
            print(f"Warning: failed to write CSV for {video}")

    good_results = {}
    for video in GOOD_VIDEOS:
        print(f"Analyzing {video}")
        good_results[video] = analyze_video(model, device, video)
        try:
            _write_video_csv(video, good_results[video])
        except Exception:
            print(f"Warning: failed to write CSV for {video}")

    if bad_results:
        _write_group_summary_csv("bad_swings", bad_results, list(bad_results.keys()))
    if good_results:
        _write_group_summary_csv("good_swings", good_results, list(good_results.keys()))

    plot_layered(bad_results, "All Bad Golf Swings - Joint Angle Variation", "all_bad_swings_output.png")
    plot_layered(good_results, "All Good Golf Swings - Joint Angle Variation", "all_good_swings_output.png")
    plot_good_vs_bad_average(bad_results, good_results)


if __name__ == "__main__":
    main()
