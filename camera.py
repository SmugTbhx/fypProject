import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import Counter, deque
import time

WEIGHTS_PATH = "vgg16_headpose_5classes.pth"
LBF_MODEL_PATH = "lbfmodel.yaml"    
YUNET_MODEL_PATH = "face_detection_yunet_2023mar.onnx"
CLASS_NAMES = ["down", "left", "right", "straight", "up"]
STATUS_COLORS = {
    "FOCUSED": (0, 255, 0),
    "SOMEWHAT FOCUSED": (0, 255, 255),
    "DISTRACTED": (0, 0, 255),
    "NO FACE": (140, 145, 155),
}
STATUS_MESSAGES = {
    "FOCUSED": "Great job! Keep it up!",
    "SOMEWHAT FOCUSED": "hey focus on the screen...",
    "DISTRACTED": "HEY, FOCUS YA DUM DUM",
    "NO FACE": "No face detected",
}   
DISTRACTED_ALERT_SECONDS = 5.0
DISTRACTED_WINDOW_NAME = "Distracted Alert"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.vgg16_bn(weights="DEFAULT")
model.classifier[6] = nn.Linear(model.classifier[6].in_features, len(CLASS_NAMES))
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model = model.to(device)
model.eval()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOCUSED_IMG_PATH = os.path.join(BASE_DIR, "focused.jpg")
SOMEWHAT_FOCUSED_IMG_PATH = os.path.join(BASE_DIR, "somewhat_focused.jpg")
DISTRACTED_IMG_PATH = os.path.join(BASE_DIR, "distracted.png")

status_image_paths = {
    "FOCUSED": FOCUSED_IMG_PATH,
    "SOMEWHAT FOCUSED": SOMEWHAT_FOCUSED_IMG_PATH,
    "DISTRACTED": DISTRACTED_IMG_PATH,
}

status_images = {}
for st_name, img_path in status_image_paths.items():
    if os.path.exists(img_path):
        loaded = cv2.imread(img_path)
        if loaded is not None:
            status_images[st_name] = loaded

infer_transform = A.Compose([
    A.LongestMaxSize(max_size=224),
    A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

# Generic 3D facial landmark model (in mm-like relative units) for 6 LBF points:
# Indices: 30 (nose tip), 8 (chin), 36 (left eye outer), 45 (right eye outer),
#          48 (left mouth corner), 54 (right mouth corner)
MODEL_3D_POINTS = np.array([
    [0.0, 0.0, 0.0],          # 30: Nose tip
    [0.0, -63.6, -12.5],      # 8: Chin
    [-43.3, 32.7, -26.0],     # 36: Left eye left corner
    [43.3, 32.7, -26.0],      # 45: Right eye right corner
    [-28.9, -28.9, -24.1],    # 48: Left mouth corner
    [28.9, -28.9, -24.1],     # 54: Right mouth corner
], dtype=np.float64)

LBF_6_INDICES = [30, 8, 36, 45, 48, 54]

def predict_face_state(face_bgr):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    tensor = infer_transform(image=face_rgb)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)

    return CLASS_NAMES[pred_idx.item()], conf.item()

def determine_focus_status(pose_label, gaze_averted):
    is_straight = pose_label == "straight"
    if is_straight and not gaze_averted:
        return "FOCUSED", (0, 255, 0)
    if is_straight and gaze_averted:
        return "SOMEWHAT FOCUSED", (0, 255, 255)
    if not is_straight and not gaze_averted:
        return "SOMEWHAT FOCUSED", (0, 255, 255)
    return "DISTRACTED", (0, 0, 255)

def check_eye_gaze_from_box(eye_gray, eye_color):
    """Return (averted_bool_or_None, detected_bool, rel_x) from a single eye crop."""
    if eye_gray.size == 0 or eye_gray.shape[0] < 8 or eye_gray.shape[1] < 12:
        return None, False, None

    eh, ew = eye_gray.shape[:2]
    blurred = cv2.GaussianBlur(eye_gray, (5, 5), 0)

    # Adaptive dark threshold relative to the darkest pixels inside the eye crop
    min_val, _, _, _ = cv2.minMaxLoc(blurred)
    thresh_val = min(250, int(min_val + 25))
    _, thresh = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, False, None

    eye_area = float(ew * eh)
    valid_contours = [
        c for c in contours
        if 0.01 * eye_area <= cv2.contourArea(c) <= 0.35 * eye_area
    ]
    if not valid_contours:
        return None, False, None

    best_contour = max(valid_contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(best_contour)
    cv2.circle(eye_color, (int(cx), int(cy)), max(1, int(radius)), (255, 0, 0), 2)

    rel_x = cx / max(ew, 1)
    averted = (rel_x < 0.25) or (rel_x > 0.75)
    return averted, True, rel_x

def build_distracted_popup(distracted_img, message, width=420, height=440):
    """Render a standalone alert frame with only the distracted image and message."""
    popup = np.full((height, width, 3), (24, 24, 28), dtype=np.uint8)
    alert_color = STATUS_COLORS["DISTRACTED"]

    text_band_h = 64
    img_pad = 16
    img_area_h = height - text_band_h - img_pad
    img_area_w = width - 2 * img_pad

    if distracted_img is not None and distracted_img.size > 0 and img_area_w > 0 and img_area_h > 0:
        ih, iw = distracted_img.shape[:2]
        scale = min(img_area_w / max(iw, 1), img_area_h / max(ih, 1))
        nw = max(1, int(iw * scale))
        nh = max(1, int(ih * scale))
        resized = cv2.resize(distracted_img, (nw, nh), interpolation=cv2.INTER_AREA)

        px = img_pad + (img_area_w - nw) // 2
        py = img_pad + (img_area_h - nh) // 2
        popup[py:py + nh, px:px + nw] = resized
    else:
        cv2.putText(
            popup,
            "No distracted image found",
            (40, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            alert_color,
            2,
        )

    # Center the distracted status message below the image
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.72
    thickness = 2
    (tw, th), _ = cv2.getTextSize(message, font, font_scale, thickness)
    while tw > width - 32 and font_scale > 0.42:
        font_scale -= 0.04
        (tw, th), _ = cv2.getTextSize(message, font, font_scale, thickness)

    tx = max(16, (width - tw) // 2)
    ty = height - text_band_h // 2 + th // 2
    cv2.putText(popup, message, (tx, ty), font, font_scale, alert_color, thickness)

    return popup

def build_ui_panel(
    height,
    status,
    status_color,
    pose_label,
    confidence,
    gaze_averted,
    face_count,
    status_img = None,
    panel_w=340,
):
    """Build a right-side OpenCV dashboard panel of height `height`."""
    panel = np.full((height, panel_w, 3), (28, 30, 34), dtype=np.uint8)

    # Header bar
    cv2.rectangle(panel, (0, 0), (panel_w, 48), (20, 22, 26), -1)
    cv2.putText(
        panel,
        "FOCUS MONITOR",
        (18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 240, 240),
        2,
    )

    # Focus status card
    cv2.rectangle(panel, (16, 62), (panel_w - 16, 114), (40, 44, 50), -1)
    cv2.rectangle(panel, (16, 62), (24, 114), status_color, -1)
    cv2.putText(
        panel,
        status,
        (36, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        status_color,
        2,
    )

# Reserve space at the bottom for status message + telemetry + footer
    telem_h = 74
    msg_space = 28
    msg_y = height - 46 - telem_h - msg_space
    y_info = height - 46 - telem_h

    # Status image preview area directly below the status card
    img_top = 126
    img_bottom = msg_y - 10
    avail_h = img_bottom - img_top
    avail_w = panel_w - 32

    if avail_h > 40 and avail_w > 40:
        cv2.rectangle(panel, (16, img_top), (panel_w - 16, img_bottom), (36, 40, 46), -1)
        cv2.rectangle(panel, (16, img_top), (panel_w - 16, img_bottom), status_color, 1)

        if status_img is not None and status_img.size > 0:
            ih, iw = status_img.shape[:2]
            pad_inner = 8
            inner_w = max(1, avail_w - 2 * pad_inner)
            inner_h = max(1, avail_h - 2 * pad_inner)
            scale = min(inner_w / max(iw, 1), inner_h / max(ih, 1))
            nw = max(1, int(iw * scale))
            nh = max(1, int(ih * scale))
            resized_img = cv2.resize(status_img, (nw, nh), interpolation=cv2.INTER_AREA)

            px = 16 + (avail_w - nw) // 2
            py = img_top + (avail_h - nh) // 2
            panel[py:py + nh, px:px + nw] = resized_img
        else:
            cv2.putText(
                panel,
                f"No image for: {status}",
                (28, img_top + avail_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (150, 155, 165),
                1,
            )

    # Status message directly below the image preview
    status_msg = STATUS_MESSAGES.get(status, "")
    cv2.putText(
        panel,
        status_msg,
        (18, msg_y + 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        status_color,
        2,
    )

    # Pose, gaze, and face telemetry below the status message
    cv2.putText(
        panel,
        f"Pose: {pose_label} ({confidence * 100:.1f}%)",
        (18, y_info + 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (225, 225, 225),
        1,
    )
    cv2.putText(
        panel,
        f"Gaze Averted: {'YES' if gaze_averted else 'NO'}",
        (18, y_info + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (0, 180, 255) if gaze_averted else (120, 230, 120),
        1,
    )
    cv2.putText(
        panel,
        f"Faces Detected: {face_count}",
        (18, y_info + 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (180, 185, 195),
        1,
    )
    # Footer controls hint
    cv2.line(panel, (16, height - 36), (panel_w - 16, height - 36), (55, 60, 68), 1)
    cv2.putText(
        panel,
        "[q] Quit",
        (18, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (160, 165, 175),
        1,
    )

    return panel

if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkLBF"):
    raise ImportError(
        "cv2.face.createFacemarkLBF() not found. Install 'opencv-contrib-python' "
        "(and avoid having plain 'opencv-python' installed alongside it)."
    )

if not hasattr(cv2, "FaceDetectorYN"):
    raise ImportError(
        "cv2.FaceDetectorYN not found in this OpenCV build."
    )

if not os.path.exists(LBF_MODEL_PATH):
    raise FileNotFoundError(
        f"Landmark model '{LBF_MODEL_PATH}' not found. Download 'lbfmodel.yaml' "
        "and place it next to camera.py."
    )

if not os.path.exists(YUNET_MODEL_PATH):
    raise FileNotFoundError(
        f"YuNet model '{YUNET_MODEL_PATH}' not found. Download "
        "'face_detection_yunet_2023mar.onnx' and place it next to camera.py."
    )

facemark = cv2.face.createFacemarkLBF()
facemark.loadModel(LBF_MODEL_PATH)

cap = cv2.VideoCapture(0)
ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Could not read initial frame from webcam.")

frame_h, frame_w = first_frame.shape[:2]
face_detector = cv2.FaceDetectorYN.create(
    model=YUNET_MODEL_PATH,
    config="",
    input_size=(frame_w, frame_h),
    score_threshold=0.5,
    nms_threshold=0.3,
    top_k=5000,
)

status_history = deque(maxlen=8)
distracted_since = None
alert_open = False

# Default sidebar state when no face is detected
latest_status = "NO FACE"
latest_color = (140, 145, 155)
latest_pose = "N/A"
latest_conf = 0.0
latest_gaze_averted = False

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    h_curr, w_curr = frame.shape[:2]
    if (w_curr, h_curr) != (frame_w, frame_h):
        frame_w, frame_h = w_curr, h_curr
        face_detector.setInputSize((frame_w, frame_h))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, detections = face_detector.detect(frame)

    faces = []
    if detections is not None:
        for det in detections:
            x, y, w, h = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            score = float(det[14])
            if w > 0 and h > 0 and score >= 0.5:
                faces.append((x, y, w, h))

    # Fit 68 LBF landmarks if faces were detected
    landmarks_list = []
    if len(faces) > 0:
        ok, landmarks = facemark.fit(gray, np.array(faces, dtype=np.int32))
        if ok:
            landmarks_list = landmarks

    if len(faces) == 0:
        status_history.append("NO FACE")
        smoothed_status = Counter(status_history).most_common(1)[0][0]
        latest_status = smoothed_status
        latest_color = STATUS_COLORS.get(smoothed_status, (140, 145, 155))
        latest_pose = "N/A"
        latest_conf = 0.0
        latest_gaze_averted = False

    for i, (x, y, w, h) in enumerate(faces):
        pad_w = int(w * 0.2)
        pad_h = int(h * 0.3)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(frame.shape[1], x + w + pad_w)
        y2 = min(frame.shape[0], y + h + pad_h)
        face_roi = frame[y1:y2, x1:x2]
        if face_roi.size == 0:
            continue

        # Run VGG16 prediction on the detected face
        pose_label, confidence = predict_face_state(face_roi)

        # 3. Eye & pupil gaze check
        gaze_averted = False
        eyes_found = 0
        averted_votes = 0
        rel_x_values = []

        if i < len(landmarks_list):
            shape_68 = landmarks_list[i][0]
            for eye_pts in (shape_68[36:42], shape_68[42:48]):
                ex_min = int(np.min(eye_pts[:, 0]))
                ex_max = int(np.max(eye_pts[:, 0]))
                ey_min = int(np.min(eye_pts[:, 1]))
                ey_max = int(np.max(eye_pts[:, 1]))

                pad_x = max(4, int(0.25 * (ex_max - ex_min)))
                pad_y = max(4, int(0.45 * (ey_max - ey_min)))

                ex1 = max(0, ex_min - pad_x)
                ex2 = min(frame.shape[1], ex_max + pad_x)
                ey1 = max(0, ey_min - pad_y)
                ey2 = min(frame.shape[0], ey_max + pad_y)

                cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), (0, 255, 255), 1)

                eye_gray = gray[ey1:ey2, ex1:ex2]
                eye_color = frame[ey1:ey2, ex1:ex2]
                averted_flag, ok_eye, rel_x = check_eye_gaze_from_box(eye_gray, eye_color)
                if ok_eye:
                    eyes_found += 1
                    rel_x_values.append(f"{rel_x:.2f}")
                    if averted_flag:
                        averted_votes += 1

        if eyes_found > 0:
            gaze_averted = averted_votes > 0
        elif pose_label != "straight":
            gaze_averted = True

        # 4. Determine focus status from 5-class head pose + eye gaze
        status, color = determine_focus_status(pose_label, gaze_averted)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{status} ({pose_label}, {confidence*100:.1f}%)",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

        # Update sidebar state with primary detected face
        if i == 0:
            status_history.append(status)
            smoothed_status = Counter(status_history).most_common(1)[0][0]
            smoothed_color = STATUS_COLORS.get(smoothed_status, color)

            latest_status = smoothed_status
            latest_color = smoothed_color
            latest_pose = pose_label
            latest_conf = confidence
            latest_gaze_averted = gaze_averted

    active_status_img = status_images.get(latest_status)
    ui_panel = build_ui_panel(
        height=h_curr,
        status=latest_status,
        status_color=latest_color,
        pose_label=latest_pose,
        confidence=latest_conf,
        gaze_averted=latest_gaze_averted,
        face_count=len(faces),
        status_img=active_status_img,
        panel_w=340,
    )
    combined = np.hstack([frame, ui_panel])
    cv2.imshow("Webcam Feed", combined)

    now = time.monotonic()
    if latest_status == "DISTRACTED":
        if distracted_since is None:
            distracted_since = now
        elif (now - distracted_since) > DISTRACTED_ALERT_SECONDS:
            popup_frame = build_distracted_popup(
                status_images.get("DISTRACTED"),
                STATUS_MESSAGES["DISTRACTED"],
            )
            cv2.imshow(DISTRACTED_WINDOW_NAME, popup_frame)
            if not alert_open:
                cv2.setWindowProperty(DISTRACTED_WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
                alert_open = True
    else:
        distracted_since = None
        if alert_open:
            cv2.destroyWindow(DISTRACTED_WINDOW_NAME)
            alert_open = False

    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()