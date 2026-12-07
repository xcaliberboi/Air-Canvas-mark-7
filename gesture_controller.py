"""
Multi-Hand Gesture Controller for Air Canvas
Detects:
- Independent Left and Right hand poses
- Left-hand Open Palm for Tony Stark Hologram Palette
- Right-hand precision Pinch-to-Draw vs Hover
- Bimanual Two-Hand Pinch-to-Zoom and Pan
- 3D Orbit hand tracking
"""
import math
import numpy as np


class GestureController:
    def __init__(self, smoothing=0.45, pinch_ratio_thresh=0.55):
        self.smoothing = smoothing
        self.pinch_ratio_thresh = pinch_ratio_thresh

        # Cursor smoothing memory
        self.prev_right_cursor = None
        self.prev_left_cursor = None

        # Two-hand Zoom & Pan tracking
        self.is_bimanual_zooming = False
        self.initial_pinch_dist = None
        self.initial_midpoint = None
        self.last_midpoint = None

        # 3D Orbit drag memory
        self.prev_orbit_point = None

    def _is_finger_extended(self, landmarks, tip_idx, pip_idx, wrist_idx=0):
        """Check if finger tip is farther from wrist than PIP joint."""
        tip = landmarks.landmark[tip_idx]
        pip = landmarks.landmark[pip_idx]
        wrist = landmarks.landmark[wrist_idx]
        d_tip = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        d_pip = math.hypot(pip.x - wrist.x, pip.y - wrist.y)
        return d_tip > d_pip * 1.08

    def _is_palm_open(self, landmarks):
        """All four fingers (index, middle, ring, pinky) extended."""
        index_ext = self._is_finger_extended(landmarks, 8, 6)
        middle_ext = self._is_finger_extended(landmarks, 12, 10)
        ring_ext = self._is_finger_extended(landmarks, 16, 14)
        pinky_ext = self._is_finger_extended(landmarks, 20, 18)
        return index_ext and middle_ext and ring_ext and pinky_ext

    def process_hands(self, multi_hand_landmarks, multi_handedness, width, height):
        """
        Processes dual hands and extracts semantic gesture states.
        Returns:
            dict containing:
                'left_hand': None or dict (palm_center, is_palm_open, pinch_point, is_pinching)
                'right_hand': None or dict (cursor_pt, raw_tip, thumb_pt, is_drawing, is_hovering, depth_ratio)
                'bimanual_zoom': None or dict (scale_factor, delta_pan_x, delta_pan_y)
        """
        output = {
            'left_hand': None,
            'right_hand': None,
            'bimanual_zoom': None
        }

        if not multi_hand_landmarks:
            self.is_bimanual_zooming = False
            self.initial_pinch_dist = None
            self.prev_right_cursor = None
            self.prev_orbit_point = None
            return output

        hands_detected = []
        for i, landmarks in enumerate(multi_hand_landmarks):
            # Handedness label check
            # Note: For mirrored frame (cv2.flip(frame, 1)), MediaPipe's "Left" label
            # corresponds to the user's physical Left hand.
            label = "Right"
            if multi_handedness and i < len(multi_handedness):
                label = multi_handedness[i].classification[0].label

            # Extract key landmarks in pixel coordinates
            wrist = landmarks.landmark[0]
            thumb_tip = landmarks.landmark[4]
            index_tip = landmarks.landmark[8]
            middle_mcp = landmarks.landmark[9]

            tip_x, tip_y = int(index_tip.x * width), int(index_tip.y * height)
            th_x, th_y = int(thumb_tip.x * width), int(thumb_tip.y * height)
            wr_x, wr_y = int(wrist.x * width), int(wrist.y * height)
            m_mcp_x, m_mcp_y = int(middle_mcp.x * width), int(middle_mcp.y * height)

            # Palm center approximation
            palm_cx = int((wr_x + m_mcp_x) / 2)
            palm_cy = int((wr_y + m_mcp_y) / 2)

            pinch_dist = math.hypot(tip_x - th_x, tip_y - th_y)
            hand_size = math.hypot(m_mcp_x - wr_x, m_mcp_y - wr_y)
            # Baseline hand size is ~120px on 720p
            depth_ratio = hand_size / 130.0

            is_pinching = pinch_dist < (hand_size * self.pinch_ratio_thresh)
            is_open = self._is_palm_open(landmarks)

            hands_detected.append({
                'label': label,
                'landmarks': landmarks,
                'tip': (tip_x, tip_y),
                'thumb': (th_x, th_y),
                'palm_center': (palm_cx, palm_cy),
                'is_pinching': is_pinching,
                'is_open': is_open,
                'depth_ratio': depth_ratio,
                'pinch_point': (int((tip_x + th_x) / 2), int((tip_y + th_y) / 2))
            })

        # Associate hands: separate Left from Right
        left_data = None
        right_data = None

        if len(hands_detected) == 1:
            h = hands_detected[0]
            # If single hand and open palm on left side of screen, allow palette
            if h['label'] == 'Left' or h['palm_center'][0] < width * 0.45:
                # Can be left hand
                if h['is_open']:
                    left_data = h
                else:
                    right_data = h
            else:
                right_data = h
        else:
            # Two hands detected: sort by x coordinate (leftmost hand is Left)
            hands_sorted = sorted(hands_detected, key=lambda x: x['palm_center'][0])
            left_data = hands_sorted[0]
            right_data = hands_sorted[1]

        # 1. Process Left Hand
        if left_data is not None:
            output['left_hand'] = {
                'palm_center': left_data['palm_center'],
                'is_palm_open': left_data['is_open'],
                'pinch_point': left_data['pinch_point'],
                'is_pinching': left_data['is_pinching'],
                'depth_ratio': left_data['depth_ratio']
            }

        # 2. Process Right Hand (Drawing / Stylus Hand)
        if right_data is not None:
            tip_x, tip_y = right_data['tip']
            if self.prev_right_cursor is None:
                smooth_x, smooth_y = tip_x, tip_y
            else:
                smooth_x = int(self.prev_right_cursor[0] + (tip_x - self.prev_right_cursor[0]) * self.smoothing)
                smooth_y = int(self.prev_right_cursor[1] + (tip_y - self.prev_right_cursor[1]) * self.smoothing)

            self.prev_right_cursor = (smooth_x, smooth_y)

            output['right_hand'] = {
                'cursor_pt': (smooth_x, smooth_y),
                'raw_tip': (tip_x, tip_y),
                'thumb_pt': right_data['thumb'],
                'is_drawing': right_data['is_pinching'],
                'is_hovering': not right_data['is_pinching'],
                'depth_ratio': right_data['depth_ratio'],
                'pinch_point': right_data['pinch_point']
            }

        # 3. Two-Hand Bimanual Pinch-to-Zoom & Pan Detection
        if left_data is not None and right_data is not None:
            if left_data['is_pinching'] and right_data['is_pinching']:
                p_left = left_data['pinch_point']
                p_right = right_data['pinch_point']
                current_dist = math.hypot(p_left[0] - p_right[0], p_left[1] - p_right[1])
                current_mid = ((p_left[0] + p_right[0]) / 2.0, (p_left[1] + p_right[1]) / 2.0)

                if not self.is_bimanual_zooming:
                    self.is_bimanual_zooming = True
                    self.initial_pinch_dist = max(current_dist, 10.0)
                    self.initial_midpoint = current_mid
                    self.last_midpoint = current_mid
                    scale_factor = 1.0
                    delta_pan_x = 0.0
                    delta_pan_y = 0.0
                else:
                    scale_factor = current_dist / max(self.initial_pinch_dist, 10.0)
                    delta_pan_x = current_mid[0] - self.last_midpoint[0]
                    delta_pan_y = current_mid[1] - self.last_midpoint[1]
                    self.last_midpoint = current_mid

                output['bimanual_zoom'] = {
                    'p_left': p_left,
                    'p_right': p_right,
                    'scale_factor': scale_factor,
                    'delta_pan_x': delta_pan_x,
                    'delta_pan_y': delta_pan_y
                }
            else:
                self.is_bimanual_zooming = False
                self.initial_pinch_dist = None
        else:
            self.is_bimanual_zooming = False
            self.initial_pinch_dist = None

        return output

