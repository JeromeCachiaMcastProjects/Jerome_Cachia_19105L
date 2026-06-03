#!/usr/bin/env python3
import os
import cv2
import json
import numpy as np
import base64
import requests
from collections import defaultdict, deque
from ultralytics import YOLO

VEHICLE_CLASSES = {"bus", "car", "motorcycle", "truck"}

CONF_THRES = 0.60
IOU_THRES = 0.45
IMG_SIZE = 1080

ROI_SCALE_W = 1.30
ROI_SCALE_H = 1.50
ROI_DOWN_BIAS = 0.20
LOWER_PORTION_START = 0.45
MIN_BLOB_AREA = 80
MAX_BLOB_AREA = 5000
ANOMALY_CONFIRM_FRAMES = 2
MIN_DOWNWARD_STEP = 2
MAX_HORIZONTAL_SHIFT = 18
MAX_BLOB_MATCH_DISTANCE_FACTOR = 1.25
MIN_ORIGIN_OVERLAP = 0.10
MAX_OUTSIDE_OVERLAP = 0.05

FRAME_BUFFER_SIZE = 5
POST_EVENT_FRAMES = 5
EVENT_COOLDOWN_FRAMES = 20

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen3.5:9b"
OLLAMA_IMAGE_SOURCE = "crops"
OLLAMA_MAX_IMAGES = 10
OLLAMA_MAX_IMAGE_SIDE = 768
OLLAMA_JPEG_QUALITY = 85

class VehicleState:
    def __init__(self):
        self.prev_roi = None
        self.prev_roi_box = None
        self.candidates = []
        self.hit_count = 0
        self.last_blob_box = None
        self.event_cooldown = 0
        self.origin_seen = False
        self.entered_outer_zone = False

class PendingEvent:
    def __init__(
        self,
        event_id,
        trigger_frame_idx,
        trigger_time_sec,
        track_id,
        class_name,
        vehicle_box,
        anomaly_box,
        pre_raw_frames,
        pre_annotated_frames,
        trigger_raw_frame,
        trigger_annotated_frame,
    ):
        self.event_id = event_id
        self.trigger_frame_idx = trigger_frame_idx
        self.trigger_time_sec = trigger_time_sec
        self.track_id = track_id
        self.class_name = class_name
        self.vehicle_box = list(map(int, vehicle_box))
        self.anomaly_box = list(map(int, anomaly_box))

        self.pre_raw_frames = [f.copy() for f in pre_raw_frames]
        self.pre_annotated_frames = [f.copy() for f in pre_annotated_frames]

        self.trigger_raw_frame = trigger_raw_frame.copy()
        self.trigger_annotated_frame = trigger_annotated_frame.copy()

        self.post_raw_frames = []
        self.post_annotated_frames = []

        self.done = False

    def add_post_frame(self, raw_frame, annotated_frame):
        if len(self.post_raw_frames) < POST_EVENT_FRAMES:
            self.post_raw_frames.append(raw_frame.copy())
            self.post_annotated_frames.append(annotated_frame.copy())

        if len(self.post_raw_frames) >= POST_EVENT_FRAMES:
            self.done = True

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter <= 0:
        return 0.0

    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return inter / float(areaA + areaB - inter)

def intersection_area(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    return max(0, xB - xA) * max(0, yB - yA)

def expand_box(box, frame_shape, scale_w=ROI_SCALE_W, scale_h=ROI_SCALE_H, down_bias=ROI_DOWN_BIAS):
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0 + down_bias * bh

    nw = bw * scale_w
    nh = bh * scale_h

    nx1 = int(max(0, cx - nw / 2))
    ny1 = int(max(0, cy - nh / 2))
    nx2 = int(min(w, cx + nw / 2))
    ny2 = int(min(h, cy + nh / 2))
    return [nx1, ny1, nx2, ny2]

def lower_region(box):
    x1, y1, x2, y2 = box
    split_y = int(y1 + LOWER_PORTION_START * (y2 - y1))
    return [x1, split_y, x2, y2]

def crop(frame, box):
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]

def clean_mask(mask):
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k2)
    return mask

def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

def distance(p1, p2):
    return np.hypot(p1[0] - p2[0], p1[1] - p2[1])

def reset_blob_state(state):
    state.hit_count = 0
    state.last_blob_box = None
    state.origin_seen = False
    state.entered_outer_zone = False

def contour_box(cnt, offset_x, offset_y):
    x, y, w, h = cv2.boundingRect(cnt)
    return [x + offset_x, y + offset_y, x + offset_x + w, y + offset_y + h]

def stabilize_roi(prev_roi, curr_roi):
    """
    Align curr_roi to prev_roi.
    Returns aligned_curr_roi or None if alignment fails.
    """
    if prev_roi is None or curr_roi is None:
        return None

    if prev_roi.shape[:2] != curr_roi.shape[:2]:
        curr_roi = cv2.resize(curr_roi, (prev_roi.shape[1], prev_roi.shape[0]))

    prev_gray = cv2.cvtColor(prev_roi, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_roi, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(500)
    kp1, des1 = orb.detectAndCompute(prev_gray, None)
    kp2, des2 = orb.detectAndCompute(curr_gray, None)

    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des2, des1)

    if len(matches) < 8:
        return None

    matches = sorted(matches, key=lambda m: m.distance)[:50]
    src_pts = np.float32([kp2[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)
    if M is None:
        return None

    aligned = cv2.warpAffine(curr_roi, M, (prev_roi.shape[1], prev_roi.shape[0]))
    return aligned

def detect_blob(prev_roi, curr_roi_aligned):
    diff = cv2.absdiff(prev_roi, curr_roi_aligned)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    mask = clean_mask(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours, mask

def overlaps_any_vehicle(blob_box, vehicle_boxes, iou_thresh=0.20):
    return any(iou(blob_box, vb) > iou_thresh for vb in vehicle_boxes)

def overlap_ratio(inner_box, outer_box):
    inner_area = max(1, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return intersection_area(inner_box, outer_box) / float(inner_area)

def blob_originates_in_vehicle(blob_box, vehicle_box):
    bx, by = center(blob_box)
    inside_center = vehicle_box[0] <= bx <= vehicle_box[2] and vehicle_box[1] <= by <= vehicle_box[3]
    return inside_center and overlap_ratio(blob_box, vehicle_box) >= MIN_ORIGIN_OVERLAP

def blob_entered_outer_zone(blob_box, vehicle_box, roi_box):
    bx, by = center(blob_box)
    in_roi = roi_box[0] <= bx <= roi_box[2] and roi_box[1] <= by <= roi_box[3]
    mostly_outside_vehicle = overlap_ratio(blob_box, vehicle_box) <= MAX_OUTSIDE_OVERLAP
    below_vehicle = by >= vehicle_box[3]
    return in_roi and mostly_outside_vehicle and below_vehicle

def near_vehicle_bottom(blob_box, vehicle_box):
    bx, by = center(blob_box)
    vx = (vehicle_box[0] + vehicle_box[2]) / 2.0
    vy = vehicle_box[3]
    d = np.hypot(bx - vx, by - vy)
    vh = vehicle_box[3] - vehicle_box[1]
    return d < 1.2 * vh

def moving_away(blob_box, prev_blob_box, vehicle_box):
    if prev_blob_box is None:
        return False
    vehicle_anchor = ((vehicle_box[0] + vehicle_box[2]) / 2.0, vehicle_box[3])
    d_prev = distance(center(prev_blob_box), vehicle_anchor)
    d_curr = distance(center(blob_box), vehicle_anchor)
    return d_curr > d_prev + 3.0

def same_blob_track(blob_box, prev_blob_box, vehicle_box):
    if prev_blob_box is None:
        return False
    vh = max(1.0, vehicle_box[3] - vehicle_box[1])
    return distance(center(blob_box), center(prev_blob_box)) <= MAX_BLOB_MATCH_DISTANCE_FACTOR * vh

def moving_top_to_bottom(blob_box, prev_blob_box):
    if prev_blob_box is None:
        return False
    prev_x, prev_y = center(prev_blob_box)
    curr_x, curr_y = center(blob_box)
    dx = curr_x - prev_x
    dy = curr_y - prev_y
    return dy >= MIN_DOWNWARD_STEP and abs(dx) <= max(MAX_HORIZONTAL_SHIFT, dy)

def draw_box(img, box, label, color=(0, 255, 0)):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, label, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def get_video_info(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps and fps > 0 else 0.0
    cap.release()

    return {
        "total_frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": duration,
    }

def save_video(frames, out_path, fps, width, height):
    if not frames:
        return False

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps if fps > 0 else 30.0, (width, height))

    if not writer.isOpened():
        return False

    for frame in frames:
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))
        writer.write(frame)

    writer.release()
    return True

def finalize_event(event, events_root, fps, width, height):
    event_folder = os.path.join(events_root, f"event_{event.event_id:04d}")
    os.makedirs(event_folder, exist_ok=True)

    # Save trigger frames
    trigger_raw_path = os.path.join(event_folder, "trigger_raw.jpg")
    trigger_annotated_path = os.path.join(event_folder, "trigger_annotated.jpg")
    cv2.imwrite(trigger_raw_path, event.trigger_raw_frame)
    cv2.imwrite(trigger_annotated_path, event.trigger_annotated_frame)

    # Combine pre + trigger + post
    raw_frames = event.pre_raw_frames + [event.trigger_raw_frame] + event.post_raw_frames
    annotated_frames = event.pre_annotated_frames + [event.trigger_annotated_frame] + event.post_annotated_frames

    # Save videos
    raw_video_path = os.path.join(event_folder, "event_raw.mp4")
    annotated_video_path = os.path.join(event_folder, "event_annotated.mp4")

    save_video(raw_frames, raw_video_path, fps, width, height)
    save_video(annotated_frames, annotated_video_path, fps, width, height)

    # Save still frames for later Ollama use
    frames_dir = os.path.join(event_folder, "frames")
    crops_dir = os.path.join(event_folder, "crops")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(crops_dir, exist_ok=True)

    total_event_frames = len(raw_frames)

    # expand vehicle bbox by 10%
    vx1, vy1, vx2, vy2 = event.vehicle_box
    vw = vx2 - vx1
    vh = vy2 - vy1
    pad_w = int(vw * 0.50)
    pad_h = int(vh * 0.50)

    for idx, frame in enumerate(raw_frames):
        frame_path = os.path.join(frames_dir, f"frame_{idx:03d}.jpg")
        cv2.imwrite(frame_path, frame)

        h, w = frame.shape[:2]
        cx1 = max(0, vx1 - pad_w)
        cy1 = max(0, vy1 - pad_h)
        cx2 = min(w, vx2 + pad_w)
        cy2 = min(h, vy2 + pad_h)

        crop_img = frame[cy1:cy2, cx1:cx2]
        if crop_img.size > 0:
            crop_path = os.path.join(crops_dir, f"crop_{idx:03d}.jpg")
            cv2.imwrite(crop_path, crop_img)

    keyframes_dir = os.path.join(event_folder, "keyframes")
    os.makedirs(keyframes_dir, exist_ok=True)

    if total_event_frames > 0:
        key_indices = sorted(set([
            0,
            max(0, len(event.pre_raw_frames) - 1),
            len(event.pre_raw_frames),
            min(total_event_frames - 1, len(event.pre_raw_frames) + 10),
            total_event_frames - 1
        ]))

        keyframe_files = []
        for i, idx in enumerate(key_indices):
            key_path = os.path.join(keyframes_dir, f"keyframe_{i:02d}_idx_{idx:03d}.jpg")
            cv2.imwrite(key_path, raw_frames[idx])
            keyframe_files.append(os.path.basename(key_path))
    else:
        key_indices = []
        keyframe_files = []

    # Metadata
    metadata = {
        "event_id": event.event_id,
        "trigger_frame_idx": event.trigger_frame_idx,
        "trigger_time_sec": event.trigger_time_sec,
        "source_track_id": event.track_id,
        "source_vehicle_class": event.class_name,
        "vehicle_box_xyxy": event.vehicle_box,
        "anomaly_box_xyxy": event.anomaly_box,
        "pre_event_frames": len(event.pre_raw_frames),
        "post_event_frames": len(event.post_raw_frames),
        "total_frames_in_event_package": total_event_frames,
        "raw_video_file": "event_raw.mp4",
        "annotated_video_file": "event_annotated.mp4",
        "trigger_raw_file": "trigger_raw.jpg",
        "trigger_annotated_file": "trigger_annotated.jpg",
        "frames_dir": "frames",
        "keyframes_dir": "keyframes",
        "keyframe_indices": key_indices,
        "keyframe_files": keyframe_files,
        "ollama_prompt_suggestion": (
            "These frames show a possible road anomaly near a moving vehicle. "
            "Describe what appears to fall or spill from the vehicle, if anything. "
            "State whether it looks more like solid debris, liquid, spray, shadow, or a false positive."
        )
    }

    metadata_path = os.path.join(event_folder, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    try:
        vision_result = analyze_event_with_ollama(event_folder)

        vision_path = os.path.join(event_folder, "vision_analysis.json")
        with open(vision_path, "w", encoding="utf-8") as f:
            json.dump(vision_result, f, indent=2)

        print(f"[VISION] Saved analysis: {vision_path}")

    except Exception as e:
        print(f"[VISION ERROR] Could not analyze event {event.event_id}: {e}")


    print(f"[EVENT] Finalized event package: {event_folder}")

def image_to_base64(path, max_side=OLLAMA_MAX_IMAGE_SIDE, jpeg_quality=OLLAMA_JPEG_QUALITY):
    img = cv2.imread(path)
    if img is None:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    h, w = img.shape[:2]
    longest_side = max(h, w)
    if longest_side > max_side:
        scale = max_side / float(longest_side)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(
        ".jpg",
        img,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    if not ok:
        raise RuntimeError(f"Could not encode image for Ollama: {path}")

    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def analyze_event_with_ollama(event_folder, model_name=OLLAMA_MODEL):
    image_dir = os.path.join(event_folder, OLLAMA_IMAGE_SOURCE)
    if not os.path.isdir(image_dir):
        image_dir = os.path.join(event_folder, "frames")

    image_files = sorted(
        os.path.join(image_dir, name)
        for name in os.listdir(image_dir)
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    # Keep first 10 frames
    image_files = image_files[:OLLAMA_MAX_IMAGES]

    if not image_files:
        raise RuntimeError(f"No event images found for Ollama in: {image_dir}")

    images = [image_to_base64(path) for path in image_files]

    prompt = """
You are analyzing a short sequence of road-scene frames from a possible vehicle-related anomaly.

The frames are ordered chronologically.

For now, return JSON with:
{
  "anomaly_present": true or false,
  "anomaly_description": "...",
  "hazard_level": 1, 2, or 3,
  "hazard_reason": "..."
}

Hazard level guide:
1 = low hazard, such as water spill, small plastic bottle, light debris
2 = medium hazard, such as bags, small branches, moderately sized debris
3 = high hazard, such as furniture, large debris, oil spill, major obstruction
"""

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": images,
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,
        },
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120,
    )
    if not response.ok:
        raise RuntimeError(
            f"Ollama returned HTTP {response.status_code}: {response.text[:1000]}"
        )

    data = response.json()
    return {
        "model": model_name,
        "image_source": os.path.basename(image_dir),
        "image_files": [os.path.basename(path) for path in image_files],
        "response": data["message"]["content"],
    }


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path   = os.path.join(project_root, "results", "runs", "train2", "weights", "best.pt")
    source_video = os.path.join(project_root, "data", "raw_videos", "clip_12.mp4")
    output_dir   = os.path.join(project_root, "results", "outputs", "v10_c12")

    print("[INFO] Starting anomaly detection script...")
    print(f"[INFO] Model path:   {model_path}")
    print(f"[INFO] Source video: {source_video}")
    print(f"[INFO] Output dir:   {output_dir}")

    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        return

    if not os.path.exists(source_video):
        print(f"[ERROR] Source video not found: {source_video}")
        return

    video_info = get_video_info(source_video)
    if video_info is None:
        print(f"[ERROR] Could not open video: {source_video}")
        return

    print(
        f"[INFO] Video opened: {video_info['width']}x{video_info['height']}, "
        f"{video_info['fps']:.2f} FPS, {video_info['total_frames']} frames, "
        f"{video_info['duration']:.2f} sec"
    )

    os.makedirs(output_dir, exist_ok=True)
    event_dir = os.path.join(output_dir, "events")
    debug_video_path = os.path.join(output_dir, "debug_visualization.mp4")
    os.makedirs(event_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    debug_writer = cv2.VideoWriter(
        debug_video_path,
        fourcc,
        video_info["fps"] if video_info["fps"] > 0 else 30.0,
        (video_info["width"], video_info["height"])
    )

    if not debug_writer.isOpened():
        print(f"[ERROR] Could not open video writer: {debug_video_path}")
        return

    print(f"[INFO] Debug video will be saved to: {debug_video_path}")

    model = YOLO(model_path)
    names = model.names

    states = defaultdict(VehicleState)

    # rolling buffers
    raw_frame_buffer = deque(maxlen=FRAME_BUFFER_SIZE)
    annotated_frame_buffer = deque(maxlen=FRAME_BUFFER_SIZE)

    # event bookkeeping
    pending_events = []
    event_index = 0
    frame_idx = 0

    results = model.track(
        source=source_video,
        stream=True,
        imgsz=IMG_SIZE,
        conf=CONF_THRES,
        iou=IOU_THRES,
        half=True,
        tracker="botsort.yaml",
        persist=True,
        verbose=False,
        show=False,
        save=False,
    )

    fps = video_info["fps"] if video_info["fps"] > 0 else 30.0
    width = video_info["width"]
    height = video_info["height"]

    for r in results:
        if frame_idx % 10 == 0:
            total = video_info["total_frames"]
            if total > 0:
                percent = 100.0 * frame_idx / total
                print(f"[INFO] Processing frame {frame_idx}/{total} ({percent:.1f}%)")
            else:
                print(f"[INFO] Processing frame {frame_idx}")

        frame = r.orig_img.copy()
        vis = frame.copy()

        vehicle_tracks = []
        all_vehicle_boxes = []

        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)
            ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else np.full(len(xyxy), -1)

            for box, cls_id, track_id in zip(xyxy, cls_ids, ids):
                class_name = names[int(cls_id)]
                if class_name not in VEHICLE_CLASSES or track_id < 0:
                    continue

                box = list(map(int, box.tolist()))
                vehicle_tracks.append({
                    "track_id": int(track_id),
                    "class_name": class_name,
                    "bbox": box,
                })
                all_vehicle_boxes.append(box)
                draw_box(vis, box, f"{class_name}:{track_id}", (0, 255, 0))

        # store event triggers found in this frame so they use the final annotated frame
        triggered_events_this_frame = []

        for tr in vehicle_tracks:
            track_id = tr["track_id"]
            class_name = tr["class_name"]
            vehicle_box = tr["bbox"]
            state = states[track_id]

            roi_box = lower_region(expand_box(vehicle_box, frame.shape))
            roi = crop(frame, roi_box)
            if roi is None or roi.size == 0:
                continue

            aligned = stabilize_roi(state.prev_roi, roi) if state.prev_roi is not None else None

            if state.prev_roi is not None and aligned is not None:
                contours, mask = detect_blob(state.prev_roi, aligned)

                best_blob = None
                best_area = 0

                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < MIN_BLOB_AREA or area > MAX_BLOB_AREA:
                        continue

                    blob_box = contour_box(cnt, roi_box[0], roi_box[1])

                    if overlaps_any_vehicle(blob_box, all_vehicle_boxes, iou_thresh=0.20):
                        continue

                    if not near_vehicle_bottom(blob_box, vehicle_box):
                        continue

                    if area > best_area:
                        best_area = area
                        best_blob = blob_box

                if best_blob is not None:
                    same_track = same_blob_track(best_blob, state.last_blob_box, vehicle_box)
                    starts_in_vehicle = blob_originates_in_vehicle(best_blob, vehicle_box)
                    in_outer_zone = blob_entered_outer_zone(best_blob, vehicle_box, roi_box)
                    moving_down = moving_top_to_bottom(best_blob, state.last_blob_box)
                    moving_outward = moving_away(best_blob, state.last_blob_box, vehicle_box)

                    if state.last_blob_box is None or not same_track:
                        if starts_in_vehicle:
                            state.hit_count = 1
                            state.origin_seen = True
                            state.entered_outer_zone = False
                        else:
                            reset_blob_state(state)
                    else:
                        if not state.origin_seen:
                            if starts_in_vehicle:
                                state.origin_seen = True
                                state.hit_count = max(1, state.hit_count + 1)
                            else:
                                reset_blob_state(state)
                        else:
                            if moving_down and moving_outward:
                                state.hit_count += 1
                                if in_outer_zone:
                                    state.entered_outer_zone = True
                            else:
                                state.hit_count = max(0, state.hit_count - 1)
                                if state.hit_count == 0 and not starts_in_vehicle:
                                    reset_blob_state(state)

                    if state.origin_seen:
                        state.last_blob_box = best_blob

                    if state.origin_seen and state.entered_outer_zone:
                        blob_label = f"anomaly? src:{track_id}"
                        blob_color = (0, 0, 255)
                    elif state.origin_seen:
                        blob_label = f"candidate exit:{track_id}"
                        blob_color = (0, 165, 255)
                    else:
                        blob_label = f"candidate origin:{track_id}"
                        blob_color = (0, 255, 255)

                    draw_box(vis, best_blob, blob_label, blob_color)

                    if (
                        state.event_cooldown == 0
                        and state.origin_seen
                        and state.entered_outer_zone
                        and state.hit_count >= ANOMALY_CONFIRM_FRAMES
                    ):
                        event_index += 1
                        trigger_time_sec = frame_idx / fps

                        triggered_events_this_frame.append({
                            "event_id": event_index,
                            "track_id": track_id,
                            "class_name": class_name,
                            "vehicle_box": vehicle_box.copy(),
                            "anomaly_box": best_blob.copy(),
                            "trigger_frame_idx": frame_idx,
                            "trigger_time_sec": trigger_time_sec
                        })

                        print(
                            f"[EVENT] Triggered event_id={event_index}, "
                            f"track={track_id}, frame={frame_idx}"
                        )

                        state.event_cooldown = EVENT_COOLDOWN_FRAMES
                        reset_blob_state(state)
                else:
                    if state.hit_count > 0:
                        state.hit_count = max(0, state.hit_count - 1)
                    if state.hit_count == 0:
                        reset_blob_state(state)

            if state.event_cooldown > 0:
                state.event_cooldown -= 1

            state.prev_roi = roi.copy()
            state.prev_roi_box = roi_box

            draw_box(vis, roi_box, f"roi:{track_id}", (255, 255, 0))

        # write full debug video
        debug_writer.write(vis)

        # now that vis is complete, append to rolling buffers
        raw_frame_buffer.append(frame.copy())
        annotated_frame_buffer.append(vis.copy())

        # create pending event objects using the completed annotated frame and pre-buffers
        for ev in triggered_events_this_frame:
            pending_event = PendingEvent(
                event_id=ev["event_id"],
                trigger_frame_idx=ev["trigger_frame_idx"],
                trigger_time_sec=ev["trigger_time_sec"],
                track_id=ev["track_id"],
                class_name=ev["class_name"],
                vehicle_box=ev["vehicle_box"],
                anomaly_box=ev["anomaly_box"],
                pre_raw_frames=list(raw_frame_buffer),
                pre_annotated_frames=list(annotated_frame_buffer),
                trigger_raw_frame=frame,
                trigger_annotated_frame=vis,
            )
            pending_events.append(pending_event)

        # collect post-event frames
        completed_events = []
        for ev in pending_events:
            ev.add_post_frame(frame, vis)
            if ev.done:
                completed_events.append(ev)

        # finalize completed events
        for ev in completed_events:
            finalize_event(ev, event_dir, fps, width, height)
            pending_events.remove(ev)

        cv2.imshow("Vehicle + Anomaly Detection", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Interrupted by user.")
            break

        frame_idx += 1

    # finalize any incomplete pending events at end of video
    for ev in pending_events:
        finalize_event(ev, event_dir, fps, width, height)

    debug_writer.release()
    print(f"[INFO] Debug video saved to: {debug_video_path}")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[FATAL ERROR] {e}")
        raise
