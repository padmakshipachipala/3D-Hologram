import math
import os
import sys
import time
import urllib.request
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_MODEL_PATH = "hand_landmarker.task"

SEG_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite"
)
SEG_MODEL_PATH = "selfie_segmenter.tflite"

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]
FINGERTIP_IDS = [4, 8, 12, 16, 20]


def ensure_models():
    """Auto-download MediaPipe HandLandmarker and SelfieSegmenter models if missing."""
    if not os.path.exists(HAND_MODEL_PATH):
        print("Downloading MediaPipe HandLandmarker model...")
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
    if not os.path.exists(SEG_MODEL_PATH):
        print("Downloading MediaPipe SelfieSegmenter model...")
        urllib.request.urlretrieve(SEG_MODEL_URL, SEG_MODEL_PATH)


def pick_image_file():
    """Open a foreground file picker to select any portrait or full-body photo."""
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        return sys.argv[1]
    print("Select a photo of a person in the popup window...")
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        file_path = filedialog.askopenfilename(
            parent=root,
            title="Select a Person Image to Project as a 3D Hologram",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        root.destroy()
        return file_path
    except Exception:
        return input("Enter the full path to your image file: ").strip()


def open_camera():
    """Open webcam reliably on Windows (DirectShow first) and Linux/macOS."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        for index in range(3):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Connected to camera index {index}")
                    return cap
            cap.release()
    return None


def segment_person(img_bgr):
    """Extract a clean, hair-accurate alpha mask of the person using MediaPipe ImageSegmenter."""
    base_options = mp_python.BaseOptions(model_asset_path=SEG_MODEL_PATH)
    options = vision.ImageSegmenterOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        output_confidence_masks=True,
    )
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    with vision.ImageSegmenter.create_from_options(options) as segmenter:
        result = segmenter.segment(mp_image)
        conf_mask = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32).copy()

    # Safety check: ensure foreground person has higher confidence than image corners
    corners = [conf_mask[0, 0], conf_mask[0, -1], conf_mask[-1, 0], conf_mask[-1, -1]]
    center_val = conf_mask[conf_mask.shape[0] // 2, conf_mask.shape[1] // 2]
    if np.mean(corners) > 0.85 and center_val < 0.25:
        conf_mask = 1.0 - conf_mask

    # Clean soft edge around hair and clothing
    conf_mask = cv2.GaussianBlur(conf_mask, (5, 5), 0)
    conf_mask = np.clip((conf_mask - 0.15) / 0.75, 0.0, 1.0)
    return conf_mask


def prepare_person_hologram(processor, depth_model, device, img_bgr, sprite_size=460):
    """Segment the person, crop tightly around their silhouette, and compute body-normalized 3D depth."""
    print("Segmenting person silhouette...")
    full_mask = segment_person(img_bgr)

    print("Generating AI 3D depth relief...")
    rgb_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=rgb_pil, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = depth_model(**inputs)
        depth_raw = outputs.predicted_depth.squeeze().cpu().numpy()

    h, w = img_bgr.shape[:2]
    depth_full = cv2.resize(depth_raw, (w, h), interpolation=cv2.INTER_CUBIC)

    # Tight bounding box around the segmented person so the projector base locks under their feet
    ys, xs = np.where(full_mask > 0.35)
    if len(ys) > 50:
        pad_x = int((xs.max() - xs.min()) * 0.08) + 10
        pad_y = int((ys.max() - ys.min()) * 0.06) + 10
        x1 = max(0, int(xs.min()) - pad_x)
        y1 = max(0, int(ys.min()) - pad_y)
        x2 = min(w, int(xs.max()) + pad_x)
        y2 = min(h, int(ys.max()) + pad_y)
    else:
        print("Warning: No clear person silhouette detected; using full frame.")
        full_mask = np.ones((h, w), dtype=np.float32)
        x1, y1, x2, y2 = 0, 0, w, h

    crop_bgr = img_bgr[y1:y2, x1:x2]
    crop_mask = full_mask[y1:y2, x1:x2]
    crop_depth = depth_full[y1:y2, x1:x2]

    # Normalize depth ONLY across pixels belonging to the person for strong 3D nose/face/arm relief
    person_depths = crop_depth[crop_mask > 0.4]
    if len(person_depths) > 20:
        d_min, d_max = float(np.percentile(person_depths, 3)), float(np.percentile(person_depths, 98))
    else:
        d_min, d_max = float(crop_depth.min()), float(crop_depth.max())

    norm_depth = np.clip((crop_depth - d_min) / (d_max - d_min + 1e-6), 0.0, 1.0)
    norm_depth = cv2.GaussianBlur(norm_depth, (13, 13), 0)

    # Fit cropped person into a centered square canvas (leaving bottom margin for projector ring)
    ch, cw = crop_bgr.shape[:2]
    usable_h = int(sprite_size * 0.86)
    usable_w = int(sprite_size * 0.86)
    fit_scale = min(usable_w / max(cw, 1), usable_h / max(ch, 1))
    new_w, new_h = max(10, int(cw * fit_scale)), max(10, int(ch * fit_scale))

    res_bgr = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    res_mask = cv2.resize(crop_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    res_depth = cv2.resize(norm_depth, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas_bgr = np.zeros((sprite_size, sprite_size, 3), dtype=np.uint8)
    canvas_mask = np.zeros((sprite_size, sprite_size), dtype=np.float32)
    canvas_depth = np.zeros((sprite_size, sprite_size), dtype=np.float32)

    x_off = (sprite_size - new_w) // 2
    y_off = int(sprite_size * 0.88) - new_h
    y_off = max(4, y_off)

    canvas_bgr[y_off : y_off + new_h, x_off : x_off + new_w] = res_bgr
    canvas_mask[y_off : y_off + new_h, x_off : x_off + new_w] = res_mask
    canvas_depth[y_off : y_off + new_h, x_off : x_off + new_w] = res_depth

    foot_y_norm = (y_off + new_h) / float(sprite_size)
    print("3D Person Hologram ready!")
    return canvas_bgr, canvas_depth, canvas_mask, foot_y_norm


def render_person_sprite(
    base_bgr, depth_map, alpha_mask, grid_x, grid_y, yaw_deg, pitch_deg, roll_deg, scale, holo_mode, tick
):
    """Apply 2.5D depth parallax across face/body, cyan hologram shader, scanlines, and rotation."""
    size = base_bgr.shape[0]

    # 2.5D parallax shift driven by yaw and pitch tilt
    px_shift = math.sin(math.radians(np.clip(yaw_deg, -45, 45))) * 24.0
    py_shift = math.sin(math.radians(np.clip(pitch_deg, -35, 35))) * 16.0

    map_x = grid_x + px_shift * (depth_map - 0.45)
    map_y = grid_y + py_shift * (depth_map - 0.45)

    # Pass 2 refinement prevents edge tearing around nose and shoulders
    sampled_d = cv2.remap(depth_map, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    map_x = grid_x + px_shift * (sampled_d - 0.45)
    map_y = grid_y + py_shift * (sampled_d - 0.45)

    warped_bgr = cv2.remap(base_bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped_alpha = cv2.remap(alpha_mask, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    if holo_mode:
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        edges = cv2.Canny(warped_bgr, 65, 150).astype(np.float32)
        edges = cv2.GaussianBlur(edges, (5, 5), 0)

        # Animated horizontal hologram scanlines + subtle transmitter shimmer
        y_idx = np.arange(size, dtype=np.float32)[:, np.newaxis]
        scanlines = 0.80 + 0.20 * np.sin((y_idx + tick * 3.5) * 0.70)
        flicker = 0.96 + 0.04 * math.sin(tick * 0.45)

        intensity = np.clip(gray * 1.18 + edges * 0.85, 0, 255) * scanlines * flicker
        holo_bgr = np.zeros_like(warped_bgr, dtype=np.float32)
        holo_bgr[:, :, 0] = np.clip(intensity * 1.18, 0, 255)  # Blue
        holo_bgr[:, :, 1] = np.clip(intensity * 0.88, 0, 255)  # Green (Cyan glow)
        holo_bgr[:, :, 2] = np.clip(intensity * 0.22, 0, 255)  # Red highlight
        styled_bgr = holo_bgr.astype(np.uint8)
    else:
        styled_bgr = warped_bgr

    bgra = np.dstack([styled_bgr, (np.clip(warped_alpha, 0.0, 1.0) * 255).astype(np.uint8)])
    out_dim = max(80, int(size * scale * 1.35))
    src_center = (size * 0.5, size * 0.5)
    dst_center = (out_dim * 0.5, out_dim * 0.5)

    M = cv2.getRotationMatrix2D(src_center, -roll_deg, scale)
    M[0, 2] += dst_center[0] - src_center[0]
    M[1, 2] += dst_center[1] - src_center[1]

    return cv2.warpAffine(
        bgra, M, (out_dim, out_dim), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
    )


def draw_projector_base(frame, cx, cy, sprite_size, foot_y_norm, scale, tick):
    """Draw a glowing circular Star Wars-style holographic emitter pad + light cone beneath the person."""
    fh, fw = frame.shape[:2]
    base_x = int(cx)
    base_y = int(cy + (foot_y_norm - 0.5) * sprite_size * scale)

    if base_x < -250 or base_x > fw + 250 or base_y < -250 or base_y > fh + 250:
        return

    overlay = frame.copy()
    rx_outer = max(12, int(115 * scale))
    ry_outer = max(5, int(26 * scale))

    # 1. Subtle upward volumetric light beam cone
    top_y = max(0, int(base_y - sprite_size * scale * 0.72))
    cone_pts = np.array([
        [base_x - int(rx_outer * 0.72), base_y],
        [base_x + int(rx_outer * 0.72), base_y],
        [base_x + int(rx_outer * 1.15), top_y],
        [base_x - int(rx_outer * 1.15), top_y],
    ], dtype=np.int32)
    cv2.fillPoly(overlay, [cone_pts], (255, 190, 30))
    cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)

    # 2. Concentric glowing emitter rings + rotating segmented arc
    cv2.ellipse(frame, (base_x, base_y), (rx_outer, ry_outer), 0, 0, 360, (255, 210, 40), 2, cv2.LINE_AA)
    cv2.ellipse(
        frame,
        (base_x, base_y),
        (max(6, int(rx_outer * 0.68)), max(3, int(ry_outer * 0.68))),
        0,
        0,
        360,
        (255, 245, 160),
        2,
        cv2.LINE_AA,
    )
    for seg in range(4):
        start_a = int((tick * 3 + seg * 90) % 360)
        cv2.ellipse(
            frame,
            (base_x, base_y),
            (max(8, int(rx_outer * 0.85)), max(4, int(ry_outer * 0.85))),
            0,
            start_a,
            start_a + 48,
            (80, 245, 255),
            2,
            cv2.LINE_AA,
        )


def overlay_hologram(frame, sprite_bgra, cx, cy, holo_mode):
    """Composite the transformed person hologram onto the live webcam feed."""
    fh, fw = frame.shape[:2]
    sh, sw = sprite_bgra.shape[:2]

    x1 = int(cx - sw // 2)
    y1 = int(cy - sh // 2)
    x2, y2 = x1 + sw, y1 + sh

    fx1, fy1 = max(0, x1), max(0, y1)
    fx2, fy2 = min(fw, x2), min(fh, y2)
    if fx1 >= fx2 or fy1 >= fy2:
        return frame

    sx1, sy1 = fx1 - x1, fy1 - y1
    sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)

    roi = frame[fy1:fy2, fx1:fx2].astype(np.float32)
    crop = sprite_bgra[sy1:sy2, sx1:sx2].astype(np.float32)
    rgb = crop[:, :, :3]
    alpha = crop[:, :, 3:4] / 255.0

    if holo_mode:
        blended = np.clip(roi * (1.0 - alpha * 0.32) + rgb * alpha * 1.15, 0, 255)
    else:
        blended = roi * (1.0 - alpha) + rgb * alpha

    frame[fy1:fy2, fx1:fx2] = blended.astype(np.uint8)
    return frame


def draw_hand_beams(frame, landmarks, fw, fh, holo_center):
    """Draw 21-point hand skeleton and emitter beams to the hologram base."""
    pts = np.array([[lm.x * fw, lm.y * fh] for lm in landmarks], dtype=np.int32)
    hx, hy = int(holo_center[0]), int(holo_center[1])

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 195, 40), 1, cv2.LINE_AA)

    for tip_id in FINGERTIP_IDS:
        tx, ty = int(pts[tip_id][0]), int(pts[tip_id][1])
        cv2.circle(frame, (tx, ty), 8, (50, 240, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.line(frame, (tx, ty), (hx, hy), (255, 200, 40), 1, cv2.LINE_AA)


def main():
    ensure_models()

    image_path = pick_image_file()
    if not image_path or not os.path.exists(image_path):
        print("No valid image selected. Exiting.")
        return

    raw_img = cv2.imread(image_path)
    if raw_img is None:
        print(f"Could not read image: {image_path}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Depth Anything V2 on {device.upper()}...")
    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
    depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(device)
    depth_model.eval()

    SPRITE_SIZE = 460
    base_bgr, depth_map, alpha_mask, foot_y_norm = prepare_person_hologram(
        processor, depth_model, device, raw_img, sprite_size=SPRITE_SIZE
    )
    grid_x, grid_y = np.meshgrid(
        np.arange(SPRITE_SIZE, dtype=np.float32), np.arange(SPRITE_SIZE, dtype=np.float32)
    )

    cap = open_camera()
    if cap is None:
        print("Error: Could not open webcam.")
        return

    base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    window_name = "AR Person 3D Hologram"
    cv2.namedWindow(window_name)

    pos_x, pos_y = None, None
    target_x, target_y = None, None
    scale, target_scale = 1.0, 1.0
    yaw, target_yaw = 0.0, 0.0
    pitch, target_pitch = 0.0, 0.0
    roll, target_roll = 0.0, 0.0

    base_two_hand_dist = None
    base_two_hand_scale = 1.0
    base_two_hand_angle = None
    base_roll = 0.0

    holo_mode = True
    last_timestamp_ms = 0
    tick = 0

    print("\nControls:")
    print("  - 1 Hand Pinch (Thumb + Index): Grab & move person hologram; move/tilt hand for 3D depth parallax")
    print("  - 2 Hands in View: Spread/bring hands together to ZOOM; tilt hands like a wheel to ROTATE")
    print("  - Keys: 'h' = Toggle Cyan Hologram / Natural 3D Color | 'o' = New Person Photo | 'r' = Reset | 'q' = Quit")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        if pos_x is None:
            pos_x, pos_y = fw * 0.5, fh * 0.52
            target_x, target_y = pos_x, pos_y

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.monotonic() * 1000)
        timestamp_ms = max(last_timestamp_ms + 1, now_ms)
        last_timestamp_ms = timestamp_ms

        detection = landmarker.detect_for_video(mp_image, timestamp_ms)
        hands = detection.hand_landmarks if detection.hand_landmarks else []
        status = "Pinch 1 hand to move & tilt 3D | Use 2 hands to zoom & rotate"

        if len(hands) >= 2:
            h1, h2 = hands[0], hands[1]
            p1 = (h1[8].x * fw, h1[8].y * fh)
            p2 = (h2[8].x * fw, h2[8].y * fh)

            target_x = (p1[0] + p2[0]) * 0.5
            target_y = (p1[1] + p2[1]) * 0.5

            curr_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            curr_angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))

            target_yaw = (target_x / fw - 0.5) * 65.0
            target_pitch = (target_y / fh - 0.5) * 45.0

            if base_two_hand_dist is None:
                base_two_hand_dist = max(curr_dist, 40.0)
                base_two_hand_scale = scale
                base_two_hand_angle = curr_angle
                base_roll = roll
            else:
                ratio = curr_dist / base_two_hand_dist
                target_scale = float(np.clip(base_two_hand_scale * ratio, 0.40, 2.30))
                target_roll = base_roll + (curr_angle - base_two_hand_angle)

            status = f"2-HAND CONTROL | Scale: {scale:.2f}x | 3D Yaw: {int(yaw)} deg"

        elif len(hands) == 1:
            base_two_hand_dist = None
            h1 = hands[0]
            thumb_tip = (h1[4].x * fw, h1[4].y * fh)
            index_tip = (h1[8].x * fw, h1[8].y * fh)
            wrist = (h1[0].x * fw, h1[0].y * fh)
            mid_mcp = (h1[9].x * fw, h1[9].y * fh)

            pinch_dist = math.hypot(thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1])
            pinch_center = ((thumb_tip[0] + index_tip[0]) * 0.5, (thumb_tip[1] + index_tip[1]) * 0.5)

            if pinch_dist < 55:
                target_x, target_y = pinch_center
                target_yaw = (pinch_center[0] / fw - 0.5) * 70.0
                target_pitch = (pinch_center[1] / fh - 0.5) * 50.0
                target_roll = math.degrees(math.atan2(mid_mcp[1] - wrist[1], mid_mcp[0] - wrist[0])) + 90.0
                status = "PINCH GRAB ACTIVE | Moving & Tilting 3D Person Hologram"
            else:
                # Subtle idle 3D breathing sway when hand is open
                target_yaw = math.sin(tick * 0.04) * 14.0
                status = "Pinch thumb + index to grab | Press 'h' for Color/Holo | 'o' for new photo"
        else:
            base_two_hand_dist = None
            target_yaw = math.sin(tick * 0.035) * 12.0

        pos_x = 0.74 * pos_x + 0.26 * target_x
        pos_y = 0.74 * pos_y + 0.26 * target_y
        scale = 0.76 * scale + 0.24 * target_scale
        yaw = 0.75 * yaw + 0.25 * target_yaw
        pitch = 0.75 * pitch + 0.25 * target_pitch
        roll = 0.75 * roll + 0.25 * target_roll

        # Draw holographic emitter base under feet first, then composite person sprite on top
        if holo_mode:
            draw_projector_base(frame, pos_x, pos_y, SPRITE_SIZE, foot_y_norm, scale, tick)

        sprite_bgra = render_person_sprite(
            base_bgr, depth_map, alpha_mask, grid_x, grid_y, yaw, pitch, roll, scale, holo_mode, tick
        )
        frame = overlay_hologram(frame, sprite_bgra, pos_x, pos_y, holo_mode)

        for h_lms in hands:
            draw_hand_beams(frame, h_lms, fw, fh, (pos_x, pos_y))

        cv2.putText(frame, status, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (50, 240, 255), 2, cv2.LINE_AA)
        cv2.imshow(window_name, frame)
        tick += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("h"):
            holo_mode = not holo_mode
        elif key == ord("r"):
            target_x, target_y = fw * 0.5, fh * 0.52
            target_scale = 1.0
            target_yaw, target_pitch, target_roll = 0.0, 0.0, 0.0
        elif key == ord("o"):
            new_path = pick_image_file()
            if new_path and os.path.exists(new_path):
                new_img = cv2.imread(new_path)
                if new_img is not None:
                    base_bgr, depth_map, alpha_mask, foot_y_norm = prepare_person_hologram(
                        processor, depth_model, device, new_img, sprite_size=SPRITE_SIZE
                    )

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
