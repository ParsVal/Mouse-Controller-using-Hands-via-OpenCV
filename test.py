import cv2
import mediapipe as mp
import pyautogui
import time
import math
from collections import deque

# ---------- Configuration ----------
SMOOTHING = 0.25
CLICK_COOLDOWN = 0.5
PINCH_THRESHOLD = 0.05
SCROLL_FACTOR = 300
ZOOM_FACTOR = 800
VELOCITY_THRESHOLD = 0.005
FLICK_MULTIPLIER = 1000  # Higher = cursor moves farther per flick
# -----------------------------------

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.5, max_num_hands=2)
mp_drawing = mp.solutions.drawing_utils

SCREEN_W, SCREEN_H = pyautogui.size()
cap = cv2.VideoCapture(0)
time.sleep(1.0)

mouse_enabled = False
last_left_click = 0
last_right_click = 0
cursor_x, cursor_y = pyautogui.position()
smooth_x, smooth_y = cursor_x, cursor_y
zoom_baseline = None
scroll_y_history = deque(maxlen=5)

prev_x, prev_y = None, None
prev_time = time.time()
hand_visible = False

def normalized_dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def finger_extended(landmarks, tip_id, pip_id):
    return landmarks[tip_id].y < landmarks[pip_id].y

def is_open_palm(landmarks):
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    return all(landmarks[t].y < landmarks[p].y for t, p in zip(tips, pips))

def is_peace_sign(landmarks):
    idx = finger_extended(landmarks, 8, 6)
    mid = finger_extended(landmarks, 12, 10)
    ring = finger_extended(landmarks, 16, 14)
    pinky = finger_extended(landmarks, 20, 18)
    return idx and mid and not ring and not pinky

def is_pinch(landmarks):
    return normalized_dist(landmarks[4], landmarks[8]) < PINCH_THRESHOLD

def is_two_finger_pinch(landmarks):
    return normalized_dist(landmarks[8], landmarks[12]) < 0.05

def map_to_screen(x_norm, y_norm):
    sx = x_norm * SCREEN_W
    sy = y_norm * SCREEN_H
    return int(sx), int(sy)

print("Controls: 's' to toggle mouse control, ESC to exit. Mouse control initial state:", mouse_enabled)

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_h, frame_w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        current_time = time.time()

        gesture_text = "Mouse control: ON" if mouse_enabled else "Mouse control: OFF"
        cv2.putText(frame, gesture_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if mouse_enabled else (0, 0, 255), 2)

        if result.multi_hand_landmarks:
            hand_visible = True
            hands_list = list(zip(result.multi_handedness, result.multi_hand_landmarks))
            index_tips_positions = []

            for handedness, hand_landmarks in hands_list:
                label = handedness.classification[0].label
                lm = hand_landmarks.landmark
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # --- Move cursor with open palm ---
                if is_open_palm(lm) and mouse_enabled:
                    x_norm, y_norm = lm[8].x, lm[8].y
                    target_x, target_y = map_to_screen(x_norm, y_norm)

                    # --- Flick detection with zero-division guard ---
                    if prev_x is not None and prev_y is not None:
                        dt = current_time - prev_time
                        if dt > 1e-6:  # Prevent ZeroDivisionError
                            velocity_x = (x_norm - prev_x) / dt
                            velocity_y = (y_norm - prev_y) / dt

                            # If movement is fast enough, apply "flick momentum"
                            if abs(velocity_x) > VELOCITY_THRESHOLD or abs(velocity_y) > VELOCITY_THRESHOLD:
                                smooth_x += velocity_x * FLICK_MULTIPLIER * dt
                                smooth_y += velocity_y * FLICK_MULTIPLIER * dt

                    # Smooth move toward new position
                    smooth_x += (target_x - smooth_x) * SMOOTHING
                    smooth_y += (target_y - smooth_y) * SMOOTHING
                    pyautogui.moveTo(smooth_x, smooth_y, _pause=False)
                    cv2.putText(frame, "MOVE MODE", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

                    prev_x, prev_y = x_norm, y_norm
                    prev_time = current_time

                # --- Left click with index + middle finger pinch ---
                if mouse_enabled and is_two_finger_pinch(lm):
                    now = time.time()
                    if now - last_left_click > CLICK_COOLDOWN:
                        print("Left click (two-finger pinch)")
                        pyautogui.click(button='left')
                        last_left_click = now
                        cv2.putText(frame, "LEFT CLICK", (10, 100),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

                # --- Right click with thumb + index pinch ---
                if mouse_enabled and is_pinch(lm):
                    now = time.time()
                    if now - last_right_click > CLICK_COOLDOWN:
                        print("Right click (thumb-index pinch)")
                        pyautogui.click(button='right')
                        last_right_click = now
                        cv2.putText(frame, "RIGHT CLICK", (10, 140),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 180, 255), 3)

                # --- Scroll with peace sign flick ---
                if mouse_enabled and is_peace_sign(lm):
                    idx_y = lm[8].y
                    now = time.time()
                    scroll_y_history.append((now, idx_y))
                    if len(scroll_y_history) >= 2:
                        dy = scroll_y_history[-1][1] - scroll_y_history[0][1]
                        dt = scroll_y_history[-1][0] - scroll_y_history[0][0]
                        if dt > 0:
                            velocity = dy / dt
                            if abs(velocity) > 0.6:  # flick threshold
                                scroll_amount = int(-velocity * SCROLL_FACTOR)
                                pyautogui.scroll(scroll_amount)
                                print(f"Scroll flick: {scroll_amount}")
                                cv2.putText(frame, f"SCROLL FLICK {scroll_amount}", (10, 180),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 100, 255), 2)
                                scroll_y_history.clear()

                index_tips_positions.append((label, lm[8]))

            # --- Two-hand zoom gesture ---
            if mouse_enabled and len(index_tips_positions) == 2:
                _, tip1 = index_tips_positions[0]
                _, tip2 = index_tips_positions[1]
                dist = math.hypot(tip1.x - tip2.x, tip1.y - tip2.y)
                if zoom_baseline is None:
                    zoom_baseline = dist
                else:
                    delta = dist - zoom_baseline
                    scroll_amount = int(delta * ZOOM_FACTOR)
                    if abs(scroll_amount) >= 1:
                        pyautogui.keyDown('ctrl')
                        pyautogui.scroll(scroll_amount)
                        pyautogui.keyUp('ctrl')
                        zoom_baseline = dist
                        cv2.putText(frame, f"ZOOM {scroll_amount}", (10, 220),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 200), 2)
            else:
                zoom_baseline = None

        else:
            # --- Hand not visible ---
            if hand_visible:
                print("Hand left the frame — maintaining cursor position.")
                hand_visible = False
            prev_x, prev_y = None, None  # Reset velocity tracking

        cv2.putText(frame, "Press 's' to toggle mouse control, ESC to quit", (10, frame_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.imshow("Hand Mouse Control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            print("Exiting...")
            break
        elif key == ord('s'):
            mouse_enabled = not mouse_enabled
            print("Mouse control:", mouse_enabled)

finally:
    cap.release()
    cv2.destroyAllWindows()
