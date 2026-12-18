import cv2
import numpy as np
import mediapipe as mp
import math
import time
import winsound
import threading
from ultralytics import YOLO

# ============================================================
# SETTINGS
# ============================================================

# -------- Eye / Drowsiness --------
EAR_THRESHOLD = 0.25
EYE_CLOSED_TIME = 2.0

# -------- Yawning --------
MAR_THRESHOLD = 0.38
YAWN_TIME = 2.0

# -------- Head Distraction --------
HEAD_TURN_RATIO = 0.22
HEAD_TURN_TIME = 3.0

# -------- Driver Focus --------
MIN_FACE_SIZE = 80

# -------- Alarm --------
ALARM_COOLDOWN = 3.0

# -------- Driver Attention Score --------
YAWN_PENALTY = 10
DROWSINESS_PENALTY = 30
HEAD_TURN_PENALTY = 25

# -------- Mobile Phone Detection --------
PHONE_CONFIDENCE_THRESHOLD = 0.70
PHONE_REQUIRED_FRAMES = 8
PHONE_LOST_FRAMES = 5
PHONE_PENALTY = 25


# ============================================================
# ALARM FUNCTIONS
# ============================================================

def beep_drowsy():
    winsound.Beep(600, 400)


def beep_yawn():
    winsound.Beep(1000, 350)


def beep_distraction():
    winsound.Beep(400, 700)


def beep_phone():
    winsound.Beep(800, 500)


def play_alarm(function):
    threading.Thread(
        target=function,
        daemon=True
    ).start()


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# YOLO PHONE DETECTION SETUP
# ============================================================

try:

    phone_model = YOLO("yolov8n.pt")

except Exception as e:

    print("ERROR: Could not load YOLO phone detection model.")
    print(e)

    face_mesh.close()

    exit()


# ============================================================
# LANDMARKS
# ============================================================

LEFT_EYE = [
    33, 160, 158, 133, 153, 144
]

RIGHT_EYE = [
    362, 385, 387, 263, 373, 380
]

# Mouth landmarks
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308

# Head direction landmarks
NOSE = 1
LEFT_CHEEK = 234
RIGHT_CHEEK = 454


# ============================================================
# EAR CALCULATION
# ============================================================

def calculate_ear(
    landmarks,
    width,
    height,
    eye_points
):

    points = []

    for index in eye_points:

        x = int(
            landmarks[index].x * width
        )

        y = int(
            landmarks[index].y * height
        )

        points.append(
            (x, y)
        )

    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = math.dist(
        p2,
        p6
    )

    vertical_2 = math.dist(
        p3,
        p5
    )

    horizontal = math.dist(
        p1,
        p4
    )

    if horizontal == 0:
        return 0

    ear = (
        vertical_1 +
        vertical_2
    ) / (
        2.0 * horizontal
    )

    return ear


# ============================================================
# MAR CALCULATION
# ============================================================

def calculate_mar(
    landmarks,
    width,
    height
):

    top = (
        int(landmarks[MOUTH_TOP].x * width),
        int(landmarks[MOUTH_TOP].y * height)
    )

    bottom = (
        int(landmarks[MOUTH_BOTTOM].x * width),
        int(landmarks[MOUTH_BOTTOM].y * height)
    )

    left = (
        int(landmarks[MOUTH_LEFT].x * width),
        int(landmarks[MOUTH_LEFT].y * height)
    )

    right = (
        int(landmarks[MOUTH_RIGHT].x * width),
        int(landmarks[MOUTH_RIGHT].y * height)
    )

    vertical = math.dist(
        top,
        bottom
    )

    horizontal = math.dist(
        left,
        right
    )

    if horizontal == 0:
        return 0

    mar = vertical / horizontal

    return mar


# ============================================================
# FACE BOUNDING BOX
# ============================================================

def get_face_box(
    landmarks,
    width,
    height
):

    xs = [
        int(point.x * width)
        for point in landmarks
    ]

    ys = [
        int(point.y * height)
        for point in landmarks
    ]

    x1 = max(
        0,
        min(xs)
    )

    y1 = max(
        0,
        min(ys)
    )

    x2 = min(
        width - 1,
        max(xs)
    )

    y2 = min(
        height - 1,
        max(ys)
    )

    return x1, y1, x2, y2


# ============================================================
# DRIVER FOCUS
# ============================================================

def select_driver_face(
    face_landmarks_list,
    width,
    height
):

    if not face_landmarks_list:
        return None

    candidates = []

    frame_center_x = width / 2
    frame_center_y = height / 2

    for face in face_landmarks_list:

        landmarks = face.landmark

        x1, y1, x2, y2 = get_face_box(
            landmarks,
            width,
            height
        )

        face_width = x2 - x1
        face_height = y2 - y1

        if face_width < MIN_FACE_SIZE:
            continue

        if face_height < MIN_FACE_SIZE:
            continue

        face_area = (
            face_width *
            face_height
        )

        center_x = (
            x1 + x2
        ) / 2

        center_y = (
            y1 + y2
        ) / 2

        distance_from_center = math.sqrt(
            (
                center_x -
                frame_center_x
            ) ** 2
            +
            (
                center_y -
                frame_center_y
            ) ** 2
        )

        score = (
            face_area -
            distance_from_center * 100
        )

        candidates.append(
            (
                score,
                face
            )
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return candidates[0][1]


# ============================================================
# HEAD DIRECTION
# ============================================================

def calculate_head_direction(
    landmarks,
    width,
    height
):

    nose_x = (
        landmarks[NOSE].x *
        width
    )

    left_x = (
        landmarks[LEFT_CHEEK].x *
        width
    )

    right_x = (
        landmarks[RIGHT_CHEEK].x *
        width
    )

    face_width = abs(
        right_x -
        left_x
    )

    if face_width < 1:

        return (
            "FORWARD",
            0
        )

    face_center = (
        left_x +
        right_x
    ) / 2

    horizontal_ratio = (
        nose_x -
        face_center
    ) / face_width

    # LEFT and RIGHT intentionally swapped
    if horizontal_ratio > HEAD_TURN_RATIO:

        return (
            "RIGHT",
            horizontal_ratio
        )

    elif horizontal_ratio < -HEAD_TURN_RATIO:

        return (
            "LEFT",
            horizontal_ratio
        )

    else:

        return (
            "FORWARD",
            horizontal_ratio
        )


# ============================================================
# DRIVER ATTENTION DASHBOARD
# ============================================================

def create_dashboard(
    frame,
    attention_score,
    attention_level,
    eyes_status,
    yawn_status,
    head_status,
    distraction_status,
    overall_status,
    driver_present,
    ear_avg,
    mar_avg,
    direction,
    drowsy,
    yawning,
    head_turn,
    phone_detected,
    phone_confidence
):

    # Main screen size

    SCREEN_W = 1440
    SCREEN_H = 900

    CAMERA_W = 1040

    PANEL_W = SCREEN_W - CAMERA_W

    TOP_H = 68

    BOTTOM_H = 105

    screen = np.zeros(
        (SCREEN_H, SCREEN_W, 3),
        dtype=np.uint8
    )

    # ------------------------------------------------------------
    # CAMERA AREA
    # ------------------------------------------------------------

    camera_area = np.zeros(
        (
            SCREEN_H - BOTTOM_H,
            CAMERA_W,
            3
        ),
        dtype=np.uint8
    )

    display_frame = frame.copy()

    fh, fw = display_frame.shape[:2]

    available_h = SCREEN_H - BOTTOM_H

    scale = max(
        CAMERA_W / fw,
        available_h / fh
    )

    new_w = int(fw * scale)
    new_h = int(fh * scale)

    resized = cv2.resize(
        display_frame,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    crop_x = max(
        0,
        (new_w - CAMERA_W) // 2
    )

    crop_y = max(
        0,
        (new_h - available_h) // 2
    )

    cropped = resized[
        crop_y:crop_y + available_h,
        crop_x:crop_x + CAMERA_W
    ]

    if (
        cropped.shape[0] != available_h
        or
        cropped.shape[1] != CAMERA_W
    ):

        cropped = cv2.resize(
            cropped,
            (CAMERA_W, available_h)
        )

    camera_area[:, :] = cropped

    screen[
        :SCREEN_H - BOTTOM_H,
        :CAMERA_W
    ] = camera_area

    # ------------------------------------------------------------
    # TOP STATUS BAR
    # ------------------------------------------------------------

    if not driver_present:

        status_text = "STATUS: DRIVER NOT DETECTED"
        status_color = (0, 165, 255)

    elif drowsy:

        status_text = "STATUS: DROWSINESS ALERT!"
        status_color = (70, 70, 255)

    elif phone_detected:

        status_text = "STATUS: MOBILE PHONE ALERT!"
        status_color = (70, 70, 255)

    elif yawning:

        status_text = "STATUS: YAWNING ALERT!"
        status_color = (0, 165, 255)

    elif head_turn:

        status_text = "STATUS: DISTRACTION ALERT!"
        status_color = (70, 70, 255)

    elif overall_status == "SAFE":

        status_text = "STATUS: DRIVER SAFE"
        status_color = (0, 220, 120)

    else:

        status_text = "STATUS: MONITORING DRIVER"
        status_color = (0, 200, 255)

    cv2.rectangle(
        screen,
        (20, 18),
        (760, 78),
        (8, 20, 30),
        -1
    )

    cv2.rectangle(
        screen,
        (20, 18),
        (760, 78),
        status_color,
        2
    )

    cv2.putText(
        screen,
        status_text,
        (45, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        status_color,
        2,
        cv2.LINE_AA
    )

    # ------------------------------------------------------------
    # RIGHT INFORMATION PANEL
    # ------------------------------------------------------------

    panel_x = CAMERA_W

    cv2.rectangle(
        screen,
        (panel_x, 0),
        (
            SCREEN_W,
            SCREEN_H - BOTTOM_H
        ),
        (5, 15, 25),
        -1
    )

    cv2.line(
        screen,
        (panel_x, 0),
        (
            panel_x,
            SCREEN_H - BOTTOM_H
        ),
        (80, 130, 160),
        2
    )

    white = (225, 235, 245)
    green = (0, 230, 150)
    yellow = (0, 200, 255)
    red = (60, 70, 255)
    muted = (150, 175, 195)

    px = panel_x + 28

    cv2.putText(
        screen,
        f"EAR:  {ear_avg:.2f}",
        (px, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        white,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        screen,
        f"MAR:  {mar_avg:.2f}",
        (px, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        white,
        2,
        cv2.LINE_AA
    )

    head_display = (
        "FORWARD"
        if direction == "NO FACE"
        and driver_present
        else direction
    )

    head_color = (
        green
        if head_display == "FORWARD"
        else yellow
    )

    cv2.putText(
        screen,
        "HEAD:",
        (px, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        white,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        screen,
        head_display,
        (px + 82, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        head_color,
        2,
        cv2.LINE_AA
    )

    if not driver_present:

        eye_state = "NO DRIVER"

    elif drowsy:

        eye_state = "CLOSED"

    elif ear_avg < EAR_THRESHOLD:

        eye_state = "HALF OPEN"

    else:

        eye_state = "OPEN"

    eye_color = (
        red
        if drowsy
        else (
            yellow
            if eye_state == "HALF OPEN"
            else green
        )
    )

    cv2.putText(
        screen,
        "EYE STATE:",
        (px, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        white,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        screen,
        eye_state,
        (px + 140, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        eye_color,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        screen,
        "YAWN:",
        (px, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        white,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        screen,
        "YES" if yawning else "NO",
        (px + 85, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        red if yawning else green,
        2,
        cv2.LINE_AA
    )

    cv2.line(
        screen,
        (px, 245),
        (SCREEN_W - 25, 245),
        (70, 100, 120),
        1
    )

    # ------------------------------------------------------------
    # FEATURE STATUS ROWS
    # ------------------------------------------------------------

    rows = [
        (
            "Drowsiness",
            drowsy,
            "DETECTED"
            if drowsy
            else "Not Detected"
        ),

        (
            "Yawning",
            yawning,
            "DETECTED"
            if yawning
            else "Not Detected"
        ),

        (
            "Head Turn",
            head_turn,
            "DETECTED"
            if head_turn
            else "Not Detected"
        ),

        (
            "Mobile Phone",
            phone_detected,
            (
                f"DETECTED {phone_confidence * 100:.0f}%"
                if phone_detected
                else "Not Detected"
            )
        )
    ]

    row_y = 300

    for label, active, value in rows:

        border_color = (
            red
            if active
            else (70, 100, 120)
        )

        cv2.rectangle(
            screen,
            (
                panel_x + 18,
                row_y - 35
            ),
            (
                SCREEN_W - 18,
                row_y + 25
            ),
            (8, 20, 30),
            -1
        )

        cv2.rectangle(
            screen,
            (
                panel_x + 18,
                row_y - 35
            ),
            (
                SCREEN_W - 18,
                row_y + 25
            ),
            border_color,
            1 if not active else 2
        )

        symbol = (
            "!"
            if active
            else "OK"
        )

        cv2.putText(
            screen,
            symbol,
            (
                panel_x + 38,
                row_y + 8
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            red if active else green,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            screen,
            label,
            (
                panel_x + 82,
                row_y + 7
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            white,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            screen,
            value,
            (
                panel_x + 230,
                row_y + 7
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            red if active else muted,
            1 if not active else 2,
            cv2.LINE_AA
        )

        row_y += 70

    # ------------------------------------------------------------
    # BOTTOM BAR
    # ------------------------------------------------------------

    bottom_y = SCREEN_H - BOTTOM_H

    cv2.rectangle(
        screen,
        (0, bottom_y),
        (SCREEN_W, SCREEN_H),
        (7, 18, 28),
        -1
    )

    cv2.line(
        screen,
        (0, bottom_y),
        (SCREEN_W, bottom_y),
        (60, 100, 120),
        2
    )

    # ------------------------------------------------------------
    # DRIVER FOCUS
    # ------------------------------------------------------------

    alert_active = (
        drowsy
        or yawning
        or head_turn
        or phone_detected
    )

    if not driver_present:

        focus_color = red
        focus_text = "DRIVER FOCUS: SEARCHING"

    elif alert_active:

        focus_color = red
        focus_text = "DRIVER FOCUS: INACTIVE"

    else:

        focus_color = green
        focus_text = "DRIVER FOCUS: ACTIVE"

    cv2.rectangle(
        screen,
        (20, bottom_y + 18),
        (505, SCREEN_H - 18),
        (8, 22, 30),
        -1
    )

    cv2.rectangle(
        screen,
        (20, bottom_y + 18),
        (505, SCREEN_H - 18),
        focus_color,
        2
    )

    cv2.putText(
        screen,
        focus_text,
        (45, bottom_y + 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        focus_color,
        2,
        cv2.LINE_AA
    )

    # ------------------------------------------------------------
    # CURRENT ALERT
    # ------------------------------------------------------------

    if drowsy:

        alert_text = "ALERT: DROWSINESS DETECTED"
        alert_color = red

    elif phone_detected:

        alert_text = "ALERT: MOBILE PHONE DETECTED"
        alert_color = red

    elif yawning:

        alert_text = "ALERT: YAWNING DETECTED"
        alert_color = yellow

    elif head_turn:

        alert_text = f"ALERT: LOOKING {direction}"
        alert_color = red

    else:

        alert_text = "ALERT: NONE"
        alert_color = green

    cv2.rectangle(
        screen,
        (530, bottom_y + 18),
        (1115, SCREEN_H - 18),
        (8, 22, 30),
        -1
    )

    cv2.rectangle(
        screen,
        (530, bottom_y + 18),
        (1115, SCREEN_H - 18),
        alert_color,
        2
    )

    cv2.putText(
        screen,
        alert_text,
        (555, bottom_y + 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        alert_color,
        2,
        cv2.LINE_AA
    )

    # ------------------------------------------------------------
    # SAFETY LEVEL
    # ------------------------------------------------------------

    safety_color = (
        green
        if attention_level == "HIGH"
        else (
            yellow
            if attention_level == "MEDIUM"
            else red
        )
    )

    cv2.putText(
        screen,
        "CAR SAFETY LEVEL",
        (1160, bottom_y + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        white,
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        screen,
        attention_level,
        (1160, bottom_y + 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        safety_color,
        2,
        cv2.LINE_AA
    )

    return screen


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print(
        "ERROR: Camera could not be opened."
    )

    face_mesh.close()

    exit()


# ============================================================
# TIMERS
# ============================================================

eyes_closed_start = None

mouth_open_start = None

# Head distraction timer
head_distraction_start = None


# ============================================================
# PHONE DETECTION STATE
# ============================================================

phone_frames = 0
phone_lost_frames = 0

phone_detected = False
phone_confidence = 0.0
phone_box = None


# ============================================================
# ALARM TIMERS
# ============================================================

last_drowsy_alarm = 0
last_yawn_alarm = 0
last_distraction_alarm = 0
last_phone_alarm = 0


# ============================================================
# SMOOTHING
# ============================================================

ear_values = []
mar_values = []


# ============================================================
# WINDOW SETUP
# ============================================================

CAMERA_WINDOW = "AI Driver Safety Monitoring System"

cv2.namedWindow(
    CAMERA_WINDOW,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    CAMERA_WINDOW,
    1440,
    900
)

cv2.moveWindow(
    CAMERA_WINDOW,
    0,
    0
)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print(
            "ERROR: Could not read frame."
        )

        break

    # Mirror webcam

    frame = cv2.flip(
        frame,
        1
    )

    height, width, _ = frame.shape

    # ========================================================
    # PHONE DETECTION
    # ========================================================

    phone_detected_this_frame = False
    current_phone_confidence = 0.0
    current_phone_box = None

    try:

        phone_results = phone_model(
            frame,
            conf=PHONE_CONFIDENCE_THRESHOLD,
            verbose=False
        )

        for result in phone_results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(
                    box.cls[0]
                )

                confidence = float(
                    box.conf[0]
                )

                class_name = (
                    phone_model.names[class_id]
                    if class_id in phone_model.names
                    else ""
                )

                if (
                    class_name == "cell phone"
                    and
                    confidence >= PHONE_CONFIDENCE_THRESHOLD
                ):

                    x1p, y1p, x2p, y2p = (
                        map(
                            int,
                            box.xyxy[0]
                        )
                    )

                    phone_detected_this_frame = True

                    if confidence > current_phone_confidence:

                        current_phone_confidence = confidence

                        current_phone_box = (
                            x1p,
                            y1p,
                            x2p,
                            y2p
                        )

    except Exception as e:

        print(
            "Phone detection error:",
            e
        )

    # ========================================================
    # PHONE TEMPORAL CONFIRMATION
    # ========================================================

    if phone_detected_this_frame:

        phone_frames += 1
        phone_lost_frames = 0

        phone_confidence = current_phone_confidence
        phone_box = current_phone_box

        if phone_frames >= PHONE_REQUIRED_FRAMES:

            phone_detected = True

    else:

        if phone_detected:

            phone_lost_frames += 1

            if phone_lost_frames >= PHONE_LOST_FRAMES:

                phone_detected = False
                phone_lost_frames = 0
                phone_frames = 0
                phone_confidence = 0.0
                phone_box = None

        else:

            phone_frames = 0
            phone_confidence = 0.0
            phone_box = None

    # ========================================================
    # DRAW PHONE BOX
    # ========================================================

    if phone_detected and phone_box is not None:

        px1, py1, px2, py2 = phone_box

        cv2.rectangle(
            frame,
            (px1, py1),
            (px2, py2),
            (0, 0, 255),
            3
        )

        cv2.putText(
            frame,
            f"PHONE {phone_confidence * 100:.0f}%",
            (
                px1,
                max(
                    py1 - 10,
                    25
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            "MOBILE PHONE ALERT!",
            (20, 255),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            3
        )

        current_time = time.time()

        if (
            current_time -
            last_phone_alarm
            >= ALARM_COOLDOWN
        ):

            play_alarm(
                beep_phone
            )

            last_phone_alarm = current_time

    # ========================================================
    # MEDIAPIPE PROCESSING
    # ========================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(
        rgb
    )

    # ========================================================
    # DEFAULT VALUES
    # ========================================================

    driver_face = None

    drowsy = False
    yawning = False
    head_turn = False

    direction = "NO FACE"

    ear_avg = 0
    mar_avg = 0

    direction_ratio = 0

    distraction_elapsed = 0

    # Driver attention information

    attention_score = 100
    attention_level = "HIGH"

    eyes_status = "OK - NORMAL"
    yawn_status = "OK - NONE"
    head_status = "FORWARD"
    distraction_status = "OK - NONE"

    # ========================================================
    # FIND DRIVER
    # ========================================================

    if results.multi_face_landmarks:

        driver_face = select_driver_face(
            results.multi_face_landmarks,
            width,
            height
        )

    # ========================================================
    # DRIVER FOUND
    # ========================================================

    if driver_face is not None:

        lm = driver_face.landmark

        # ====================================================
        # DRIVER FACE BOX
        # ====================================================

        x1, y1, x2, y2 = get_face_box(
            lm,
            width,
            height
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "DRIVER",
            (
                x1,
                max(
                    y1 - 10,
                    20
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # ====================================================
        # EAR
        # ====================================================

        left_ear = calculate_ear(
            lm,
            width,
            height,
            LEFT_EYE
        )

        right_ear = calculate_ear(
            lm,
            width,
            height,
            RIGHT_EYE
        )

        ear = (
            left_ear +
            right_ear
        ) / 2

        ear_values.append(
            ear
        )

        if len(ear_values) > 10:
            ear_values.pop(0)

        ear_avg = sum(
            ear_values
        ) / len(ear_values)

        # ====================================================
        # EYE LANDMARKS
        # ====================================================

        for index in (
            LEFT_EYE +
            RIGHT_EYE
        ):

            x = int(
                lm[index].x *
                width
            )

            y = int(
                lm[index].y *
                height
            )

            cv2.circle(
                frame,
                (x, y),
                2,
                (0, 255, 0),
                -1
            )

        # ====================================================
        # DROWSINESS
        # ====================================================

        if ear_avg < EAR_THRESHOLD:

            if eyes_closed_start is None:

                eyes_closed_start = time.time()

            eye_elapsed = (
                time.time()
                -
                eyes_closed_start
            )

            if eye_elapsed >= EYE_CLOSED_TIME:

                drowsy = True

        else:

            eyes_closed_start = None

        # ====================================================
        # MAR
        # ====================================================

        mar = calculate_mar(
            lm,
            width,
            height
        )

        mar_values.append(
            mar
        )

        if len(mar_values) > 5:
            mar_values.pop(0)

        mar_avg = sum(
            mar_values
        ) / len(mar_values)

        # ====================================================
        # YAWNING
        # ====================================================

        if mar_avg > MAR_THRESHOLD:

            if mouth_open_start is None:

                mouth_open_start = time.time()

            mouth_elapsed = (
                time.time()
                -
                mouth_open_start
            )

            if mouth_elapsed >= YAWN_TIME:

                yawning = True

        else:

            mouth_open_start = None

        # ====================================================
        # HEAD DIRECTION
        # ====================================================

        direction, direction_ratio = (
            calculate_head_direction(
                lm,
                width,
                height
            )
        )

        # ====================================================
        # HEAD TURN TIMER
        # ====================================================

        if (
            direction == "LEFT"
            or
            direction == "RIGHT"
        ):

            if head_distraction_start is None:

                head_distraction_start = time.time()

            distraction_elapsed = (
                time.time()
                -
                head_distraction_start
            )

            if distraction_elapsed >= HEAD_TURN_TIME:

                head_turn = True

        else:

            head_distraction_start = None

            distraction_elapsed = 0

            head_turn = False

    # ========================================================
    # DRIVER NOT FOUND
    # ========================================================

    else:

        direction = "NO DRIVER"

        eyes_closed_start = None
        mouth_open_start = None
        head_distraction_start = None

        ear_values.clear()
        mar_values.clear()

        distraction_elapsed = 0

    # ========================================================
    # DRIVER ATTENTION SCORE
    # ========================================================

    if driver_face is None:

        attention_score = 0

        attention_level = "LOW"

        eyes_status = "DRIVER NOT FOUND"
        yawn_status = "DRIVER NOT FOUND"
        head_status = "NO DRIVER"
        distraction_status = "NO DRIVER"

    else:

        attention_score = 100

        # ----------------------------------------------------
        # Eye condition
        # ----------------------------------------------------

        if drowsy:

            attention_score -= DROWSINESS_PENALTY

            eyes_status = "ALERT - CLOSED"

        elif ear_avg < EAR_THRESHOLD:

            attention_score -= 10

            eyes_status = "WARNING - CLOSING"

        else:

            eyes_status = "OK - NORMAL"

        # ----------------------------------------------------
        # Yawning condition
        # ----------------------------------------------------

        if yawning:

            attention_score -= YAWN_PENALTY

            yawn_status = "WARNING - DETECTED"

        else:

            yawn_status = "OK - NONE"

        # ----------------------------------------------------
        # Head condition
        # ----------------------------------------------------

        if head_turn:

            attention_score -= HEAD_TURN_PENALTY

            head_status = direction

        else:

            head_status = direction

        # ----------------------------------------------------
        # Phone condition
        # ----------------------------------------------------

        if phone_detected:

            attention_score -= PHONE_PENALTY

        # ----------------------------------------------------
        # Overall distraction
        # ----------------------------------------------------

        if head_turn:

            distraction_status = "ALERT - ACTIVE"

        elif direction in (
            "LEFT",
            "RIGHT"
        ):

            distraction_status = "WARNING - TIMER"

        else:

            distraction_status = "OK - NONE"

        # Keep score between 0 and 100

        attention_score = max(
            0,
            min(
                100,
                attention_score
            )
        )

        # ----------------------------------------------------
        # ATTENTION LEVEL
        # ----------------------------------------------------

        active_alerts = sum([
            drowsy,
            yawning,
            head_turn,
            phone_detected
        ])

        if active_alerts >= 2:

            attention_level = "LOW"

        elif attention_score >= 80:

            attention_level = "HIGH"

        elif attention_score >= 50:

            attention_level = "MEDIUM"

        else:

            attention_level = "LOW"

    # ========================================================
    # SAFETY STATUS
    # ========================================================

    unsafe = (
        drowsy
        or
        yawning
        or
        head_turn
        or
        phone_detected
    )

    if driver_face is None:

        status = "DRIVER NOT DETECTED"

        status_color = (0, 165, 255)

    elif unsafe:

        status = "UNSAFE"

        status_color = (0, 0, 255)

    else:

        status = "SAFE"

        status_color = (0, 255, 0)

    # ========================================================
    # SAVE CLEAN CAMERA FRAME
    # ========================================================

    camera_frame = frame.copy()

    # ========================================================
    # DROWSINESS ALERT
    # ========================================================

    if drowsy:

        cv2.putText(
            frame,
            "DROWSINESS ALERT!",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3
        )

        current_time = time.time()

        if (
            current_time -
            last_drowsy_alarm
            >= ALARM_COOLDOWN
        ):

            play_alarm(
                beep_drowsy
            )

            last_drowsy_alarm = current_time

    # ========================================================
    # YAWNING ALERT
    # ========================================================

    if yawning:

        cv2.putText(
            frame,
            "YAWNING / FATIGUE ALERT!",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 165, 255),
            3
        )

        current_time = time.time()

        if (
            current_time -
            last_yawn_alarm
            >= ALARM_COOLDOWN
        ):

            play_alarm(
                beep_yawn
            )

            last_yawn_alarm = current_time

    # ========================================================
    # HEAD TURN / DISTRACTION
    # ========================================================

    if head_turn:

        cv2.putText(
            frame,
            "DISTRACTION ALERT!",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3
        )

        cv2.putText(
            frame,
            f"Looking {direction} too long!",
            (20, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )

        current_time = time.time()

        if (
            current_time -
            last_distraction_alarm
            >= ALARM_COOLDOWN
        ):

            play_alarm(
                beep_distraction
            )

            last_distraction_alarm = current_time

    # ========================================================
    # DISTRACTION TIMER
    # ========================================================

    if (
        direction == "LEFT"
        or
        direction == "RIGHT"
    ):

        timer_text = (
            f"Distraction: "
            f"{min(distraction_elapsed, HEAD_TURN_TIME):.1f}"
            f" / "
            f"{HEAD_TURN_TIME:.0f}s"
        )

        timer_color = (
            (0, 255, 255)
            if distraction_elapsed < HEAD_TURN_TIME
            else (0, 0, 255)
        )

        cv2.putText(
            frame,
            timer_text,
            (20, height - 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            timer_color,
            2
        )

    # ========================================================
    # STATUS BOX
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (370, 55),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        frame,
        "STATUS: " + status,
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2
    )

    # ========================================================
    # INFORMATION PANEL
    # ========================================================

    info_x = width - 230

    cv2.putText(
        frame,
        f"EAR: {ear_avg:.2f}",
        (info_x, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"MAR: {mar_avg:.2f}",
        (info_x, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"HEAD: {direction}",
        (info_x, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"H-Ratio: {direction_ratio:.2f}",
        (info_x, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2
    )

    # ========================================================
    # DRIVER FOCUS
    # ========================================================

    if driver_face is None:

        focus_text = "DRIVER FOCUS: SEARCHING"
        focus_color = (0, 165, 255)

    elif unsafe:

        focus_text = "DRIVER FOCUS: INACTIVE"
        focus_color = (0, 0, 255)

    else:

        focus_text = "DRIVER FOCUS: ACTIVE"
        focus_color = (0, 255, 0)

    cv2.putText(
        frame,
        focus_text,
        (20, height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        focus_color,
        2
    )

    # ========================================================
    # DRIVER ATTENTION DASHBOARD
    # ========================================================

    display = create_dashboard(
        camera_frame,
        attention_score,
        attention_level,
        eyes_status,
        yawn_status,
        head_status,
        distraction_status,
        status,
        driver_face is not None,
        ear_avg,
        mar_avg,
        direction,
        drowsy,
        yawning,
        head_turn,
        phone_detected,
        phone_confidence
    )

    cv2.imshow(
        CAMERA_WINDOW,
        display
    )

    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

face_mesh.close()

cv2.destroyAllWindows()