import os
from collections import Counter, deque
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(BASE_DIR, "statusEvalVideos")

WEIGHTS_PATH = os.path.join(BASE_DIR, "vgg16_headpose_5classes.pth")
LBF_MODEL_PATH = os.path.join(BASE_DIR, "lbfmodel.yaml")
YUNET_MODEL_PATH = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")

CLASS_NAMES = ["down", "left", "right", "straight", "up"]
FOCUS_CLASSES = ["FOCUSED", "SOMEWHAT FOCUSED", "DISTRACTED"]

FRAME_STEP = 3          # Match your ~10 fps sampling rate from 30 fps clips
SMOOTH_WINDOW = 8       # Matches deque(maxlen=8) in camera.py
SCORE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.3

infer_transform = A.Compose([
    A.LongestMaxSize(max_size=224),
    A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


def determine_focus_status(pose_label, gaze_averted):
    is_straight = pose_label == "straight"
    if is_straight and not gaze_averted:
        return "FOCUSED"
    if is_straight and gaze_averted:
        return "SOMEWHAT FOCUSED"
    if not is_straight and not gaze_averted:
        return "SOMEWHAT FOCUSED"
    return "DISTRACTED"


def check_eye_gaze_from_box(eye_gray):
    """Return (averted_bool_or_None, detected_bool, rel_x) from a single eye crop."""
    if eye_gray.size == 0 or eye_gray.shape[0] < 8 or eye_gray.shape[1] < 12:
        return None, False, None

    eh, ew = eye_gray.shape[:2]
    blurred = cv2.GaussianBlur(eye_gray, (5, 5), 0)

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
    (cx, _), _ = cv2.minEnclosingCircle(best_contour)

    rel_x = cx / max(ew, 1)
    averted = (rel_x < 0.25) or (rel_x > 0.75)
    return averted, True, rel_x


def load_models(device):
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkLBF"):
        raise ImportError("cv2.face.createFacemarkLBF() not found. Install opencv-contrib-python.")
    if not hasattr(cv2, "FaceDetectorYN"):
        raise ImportError("cv2.FaceDetectorYN not found in this OpenCV build.")

    pose_model = models.vgg16_bn(weights=None)
    pose_model.classifier[6] = nn.Linear(pose_model.classifier[6].in_features, len(CLASS_NAMES))
    pose_model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    pose_model = pose_model.to(device)
    pose_model.eval()

    facemark = cv2.face.createFacemarkLBF()
    facemark.loadModel(LBF_MODEL_PATH)

    face_detector = cv2.FaceDetectorYN.create(
        model=YUNET_MODEL_PATH,
        config="",
        input_size=(640, 480),
        score_threshold=SCORE_THRESHOLD,
        nms_threshold=NMS_THRESHOLD,
        top_k=5000,
    )
    return pose_model, facemark, face_detector


def predict_pose(pose_model, face_bgr, device):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    tensor = infer_transform(image=face_rgb)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        logits = pose_model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)
    return CLASS_NAMES[pred_idx.item()], conf.item()


def predict_frame_raw(frame, pose_model, facemark, face_detector, detector_size, device):
    h_curr, w_curr = frame.shape[:2]
    if (w_curr, h_curr) != detector_size:
        face_detector.setInputSize((w_curr, h_curr))
        detector_size = (w_curr, h_curr)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, detections = face_detector.detect(frame)

    faces = []
    if detections is not None:
        for det in detections:
            x, y, w, h = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            score = float(det[14])
            if w > 0 and h > 0 and score >= SCORE_THRESHOLD:
                faces.append((x, y, w, h))

    if not faces:
        return "NO FACE", detector_size

    landmarks_list = []
    ok, landmarks = facemark.fit(gray, np.array(faces, dtype=np.int32))
    if ok:
        landmarks_list = landmarks

    x, y, w, h = faces[0]
    pad_w = int(w * 0.2)
    pad_h = int(h * 0.3)

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(w_curr, x + w + pad_w)
    y2 = min(h_curr, y + h + pad_h)

    face_roi = frame[y1:y2, x1:x2]
    if face_roi.size == 0:
        return "NO FACE", detector_size

    pose_label, _ = predict_pose(pose_model, face_roi, device)

    gaze_averted = False
    eyes_found = 0
    averted_votes = 0

    if len(landmarks_list) > 0:
        shape_68 = landmarks_list[0][0]
        for eye_pts in (shape_68[36:42], shape_68[42:48]):
            ex_min = int(np.min(eye_pts[:, 0]))
            ex_max = int(np.max(eye_pts[:, 0]))
            ey_min = int(np.min(eye_pts[:, 1]))
            ey_max = int(np.max(eye_pts[:, 1]))

            pad_x = max(4, int(0.25 * (ex_max - ex_min)))
            pad_y = max(4, int(0.45 * (ey_max - ey_min)))

            ex1 = max(0, ex_min - pad_x)
            ex2 = min(w_curr, ex_max + pad_x)
            ey1 = max(0, ey_min - pad_y)
            ey2 = min(h_curr, ey_max + pad_y)

            eye_gray = gray[ey1:ey2, ex1:ex2]
            averted_flag, ok_eye, _ = check_eye_gaze_from_box(eye_gray)
            if ok_eye:
                eyes_found += 1
                if averted_flag:
                    averted_votes += 1

    if eyes_found > 0:
        gaze_averted = averted_votes > 0
    elif pose_label != "straight":
        gaze_averted = True

    status = determine_focus_status(pose_label, gaze_averted)
    return status, detector_size


def print_metrics(title, y_true, y_pred, no_face_by_true):
    print(f"\n==================== {title} ====================")
    print(f"Evaluated Frames: {len(y_true)}")
    print("NO FACE frames by ground-truth class:", no_face_by_true)
    print(f"Accuracy:    {accuracy_score(y_true, y_pred) * 100:.2f}%")
    print(f"Macro F1:    {f1_score(y_true, y_pred, labels=FOCUS_CLASSES, average='macro', zero_division=0):.4f}")
    print(f"Weighted F1: {f1_score(y_true, y_pred, labels=FOCUS_CLASSES, average='weighted', zero_division=0):.4f}")
    print("\nConfusion Matrix (rows=true, cols=pred):", FOCUS_CLASSES)
    print(confusion_matrix(y_true, y_pred, labels=FOCUS_CLASSES))
    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=FOCUS_CLASSES,
            digits=4,
            zero_division=0,
        )
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pose_model, facemark, face_detector = load_models(device)
    detector_size = (640, 480)

    y_true_raw, y_pred_raw = [], []
    y_true_smooth, y_pred_smooth = [], []
    no_face_by_true = {cls: 0 for cls in FOCUS_CLASSES}

    for true_label in FOCUS_CLASSES:
        folder_name = true_label.replace(" ", "_")  # Supports FOCUSED, SOMEWHAT_FOCUSED, DISTRACTED
        class_dir = os.path.join(EVAL_DIR, folder_name)
        if not os.path.isdir(class_dir):
            class_dir = os.path.join(EVAL_DIR, true_label)
        if not os.path.isdir(class_dir):
            print(f"Warning: missing folder for {true_label}")
            continue

        videos = sorted(
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        )
        for fname in videos:
            video_path = os.path.join(class_dir, fname)
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Warning: could not open {video_path}")
                continue

            status_history = deque(maxlen=SMOOTH_WINDOW)
            frame_idx = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if frame_idx % FRAME_STEP != 0:
                    continue

                raw_status, detector_size = predict_frame_raw(
                    frame, pose_model, facemark, face_detector, detector_size, device
                )

                # Raw evaluation: exclude NO FACE so the 3x3 focus matrix stays clean
                if raw_status == "NO FACE":
                    no_face_by_true[true_label] += 1
                else:
                    y_true_raw.append(true_label)
                    y_pred_raw.append(raw_status)

                # Smoothed evaluation: matches camera.py (NO FACE enters deque too)
                status_history.append(raw_status)
                smoothed_status = Counter(status_history).most_common(1)[0][0]
                if smoothed_status != "NO FACE":
                    y_true_smooth.append(true_label)
                    y_pred_smooth.append(smoothed_status)

            cap.release()
            print(f"Processed {true_label}/{fname}")

    print_metrics("RAW (Single-Frame)", y_true_raw, y_pred_raw, no_face_by_true)
    print_metrics("SMOOTHED (deque=8)", y_true_smooth, y_pred_smooth, no_face_by_true)


if __name__ == "__main__":
    main()