"""
Air Canvas // MARK VII
The Next-Gen Spatial Computing Mid-Air Canvas
Features:
- Tony Stark Holographic Left-Palm Palette
- Real-Time Gesture Shape Recognition & AutoDraw (Circles, Boxes, Triangles, Lines)
- True 3D Depth Canvas with Spatial Projection & 360° Orbit
- Bimanual Two-Hand Pinch-to-Zoom & Pan
- Multi-Pass Neon Laser Glow Shaders & Spark Particle Trails
- Vector Stroke History with Infinite Undo and High-Res PNG Export
"""
import os
import sys
import time
import math
import numpy as np
import cv2
import mediapipe as mp

from shape_recognizer import ShapeRecognizer
from camera_3d import Camera3D
from visuals import VisualsEngine
from gesture_controller import GestureController


class AirCanvasApp:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height

        # Core Engines
        self.camera_3d = Camera3D(width=width, height=height, fov=650)
        self.shape_recognizer = ShapeRecognizer(min_stroke_points=10)
        self.visuals = VisualsEngine(width=width, height=height)
        self.gesture_ctrl = GestureController(smoothing=0.45, pinch_ratio_thresh=0.58)

        # MediaPipe Hands Setup
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55
        )

        # Application Modes: '2d_draw', 'auto_shape', '3d_orbit'
        self.mode = '2d_draw'

        # Drawing State
        self.active_color = VisualsEngine.COLOR_CYAN
        self.brush_size = 7
        self.is_eraser = False

        # Vector Stroke Storage
        # Each stroke: {'points': [(x, y, z), ...], 'color': (b, g, r), 'brush_size': int, 'shape': str}
        self.strokes = []
        self.current_stroke_pts = []

        # 3D Orbit drag tracking
        self.is_orbiting = False
        self.last_orbit_cursor = None

        # FPS & Performance
        self.prev_time = time.time()
        self.fps = 30.0

        # Snapshot folder
        self.output_dir = os.path.join(os.path.dirname(__file__), "saved_artwork")
        os.makedirs(self.output_dir, exist_ok=True)

    def set_color(self, color_name):
        color_map = {
            "color_cyan": VisualsEngine.COLOR_CYAN,
            "color_magenta": VisualsEngine.COLOR_MAGENTA,
            "color_lime": VisualsEngine.COLOR_LIME,
            "color_yellow": VisualsEngine.COLOR_YELLOW,
            "color_orange": VisualsEngine.COLOR_ORANGE,
            "color_purple": VisualsEngine.COLOR_PURPLE,
            "color_white": VisualsEngine.COLOR_WHITE,
        }
        if color_name in color_map:
            self.active_color = color_map[color_name]
            self.is_eraser = False
            self.visuals.notify(f"Color: {color_name.replace('color_', '').upper()}")

    def set_mode(self, new_mode):
        self.mode = new_mode
        if new_mode == '3d_orbit':
            self.camera_3d.is_3d_mode = True
            self.visuals.notify("3D Hologram Mode Enabled!")
        else:
            self.camera_3d.is_3d_mode = False
            self.visuals.notify(f"Mode: {new_mode.replace('_', ' ').upper()}")

    def undo_last_stroke(self):
        if self.strokes:
            popped = self.strokes.pop()
            self.visuals.notify("Stroke Undone [Undo]")
            self.camera_3d.update_center(self.strokes)
        else:
            self.visuals.notify("Canvas is Empty")

    def clear_canvas(self):
        if self.strokes:
            self.strokes.clear()
            self.current_stroke_pts.clear()
            self.visuals.notify("Canvas Cleared")
            self.camera_3d.update_center(self.strokes)

    def save_artwork(self, current_frame):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        # 1. Save frame overlay
        frame_filename = os.path.join(self.output_dir, f"air_canvas_{timestamp}.png")
        cv2.imwrite(frame_filename, current_frame)

        # 2. Save clean transparent artwork
        clean_art = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.visuals.render_neon_strokes(clean_art, self.strokes, self.camera_3d)
        clean_filename = os.path.join(self.output_dir, f"air_art_clean_{timestamp}.png")
        cv2.imwrite(clean_filename, clean_art)

        self.visuals.notify(f"Artwork Saved: air_canvas_{timestamp}.png", duration=3.5)

    def handle_palette_action(self, action_id, current_frame):
        if action_id.startswith("color_"):
            self.set_color(action_id)
        elif action_id == "draw_2d":
            self.set_mode("2d_draw")
        elif action_id == "mode_3d":
            self.set_mode("3d_orbit")
        elif action_id == "auto_shape":
            self.set_mode("auto_shape")
        elif action_id == "eraser":
            self.is_eraser = True
            self.visuals.notify("Eraser Tool Selected")
        elif action_id == "clear":
            self.clear_canvas()

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        cv2.namedWindow("Air Canvas // MARK VII", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Air Canvas // MARK VII", self.width, self.height)

        self.visuals.notify("System Online // Welcome to Air Canvas Mark VII", duration=3.0)

        while True:
            cur_time = time.time()
            dt = max(1e-4, cur_time - self.prev_time)
            self.fps = 1.0 / dt
            self.prev_time = cur_time

            success, frame = cap.read()
            if not success:
                print("Webcam frame acquisition failed.")
                break

            # Mirror frame for natural intuitive drawing experience
            frame = cv2.flip(frame, 1)

            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_results = self.hands.process(rgb_frame)

            # Update 3D camera auto-orbit
            self.camera_3d.update()

            # Parse dual-hand gesture semantics
            hands_data = self.gesture_ctrl.process_hands(
                mp_results.multi_hand_landmarks,
                mp_results.multi_handedness,
                self.width,
                self.height
            )

            left_hand = hands_data['left_hand']
            right_hand = hands_data['right_hand']
            bimanual = hands_data['bimanual_zoom']

            # Render hand tracking skeletons faintly
            if mp_results.multi_hand_landmarks:
                for lm in mp_results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame,
                        lm,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_draw.DrawingSpec(color=(60, 60, 60), thickness=1, circle_radius=1),
                        self.mp_draw.DrawingSpec(color=(120, 120, 120), thickness=1)
                    )

            # ----------------------------------------------------
            # 1. Bimanual Pinch-to-Zoom & Pan Execution
            # ----------------------------------------------------
            if bimanual is not None:
                p_l = bimanual['p_left']
                p_r = bimanual['p_right']
                # Draw futuristic connector line between both hands
                cv2.line(frame, p_l, p_r, (0, 255, 255), 2, cv2.LINE_AA)
                mid_x = (p_l[0] + p_r[0]) // 2
                mid_y = (p_l[1] + p_r[1]) // 2
                cv2.circle(frame, (mid_x, mid_y), 8, (255, 255, 0), -1)

                # Apply Pan and Zoom
                self.camera_3d.pan(bimanual['delta_pan_x'], bimanual['delta_pan_y'])
                self.camera_3d.apply_zoom(1.0 + (bimanual['scale_factor'] - 1.0) * 0.05)

                hud_zoom_text = f"BIMANUAL ZOOM: {self.camera_3d.zoom:.2f}x"
                cv2.putText(frame, hud_zoom_text, (mid_x - 80, mid_y - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                # Cancel any ongoing stroke during zooming
                self.current_stroke_pts.clear()

            # ----------------------------------------------------
            # 2. Left-Hand Tony Stark Hologram Palette
            # ----------------------------------------------------
            elif left_hand is not None and left_hand['is_palm_open']:
                cursor_for_palette = right_hand['cursor_pt'] if right_hand else None
                palette_action = self.visuals.render_palette(
                    frame,
                    left_hand['palm_center'],
                    cursor_tip=cursor_for_palette,
                    dt=dt
                )
                if palette_action:
                    self.handle_palette_action(palette_action, frame)

            # ----------------------------------------------------
            # 3. Right-Hand Drawing & 3D Orbit Interaction
            # ----------------------------------------------------
            if right_hand is not None and bimanual is None:
                cx, cy = right_hand['cursor_pt']
                is_drawing = right_hand['is_drawing']
                depth_ratio = right_hand['depth_ratio']

                # Map screen point to 3D world coordinates
                world_pt = self.camera_3d.screen_to_world(cx, cy, hand_depth_ratio=depth_ratio)

                # Mode: 3D Orbit Mode Drag
                if self.mode == '3d_orbit':
                    if is_drawing:
                        if self.last_orbit_cursor is not None:
                            dx = cx - self.last_orbit_cursor[0]
                            dy = cy - self.last_orbit_cursor[1]
                            self.camera_3d.rotate(delta_yaw=dx * 0.45, delta_pitch=-dy * 0.45)
                        self.last_orbit_cursor = (cx, cy)
                        cursor_col = (0, 255, 255)
                    else:
                        self.last_orbit_cursor = None
                        cursor_col = (120, 120, 120)

                    # Draw 3D orbit cursor ring
                    cv2.circle(frame, (cx, cy), self.brush_size + 4, cursor_col, 2)
                    cv2.circle(frame, (cx, cy), 3, cursor_col, -1)

                # Mode: 2D Draw or AutoShape
                else:
                    if is_drawing:
                        # Append 3D world coordinate
                        self.current_stroke_pts.append(world_pt)
                        cursor_col = (0, 255, 128) if not self.is_eraser else (80, 80, 255)

                        # Emit spark particles from brush tip
                        particle_col = self.active_color if not self.is_eraser else (200, 200, 200)
                        self.visuals.particles.emit(cx, cy, particle_col, count=2)
                    else:
                        # User just released pinch: Finish stroke!
                        if len(self.current_stroke_pts) > 1:
                            if self.is_eraser:
                                # Eraser: remove strokes near current point
                                self.strokes = [
                                    s for s in self.strokes
                                    if not any(math.hypot(p[0] - world_pt[0], p[1] - world_pt[1]) < 35 for p in s['points'])
                                ]
                                self.visuals.notify("Erased Strokes")
                            else:
                                if self.mode == 'auto_shape':
                                    res = self.shape_recognizer.recognize(self.current_stroke_pts)
                                    final_pts = res['points_3d']
                                    shape_label = res['label']
                                    if shape_label != 'Freehand':
                                        self.visuals.notify(f"AutoDraw: {shape_label} Snapped!", duration=2.0)
                                else:
                                    final_pts = self.current_stroke_pts.copy()
                                    shape_label = 'Freehand'

                                self.strokes.append({
                                    'points': final_pts,
                                    'color': self.active_color,
                                    'brush_size': self.brush_size,
                                    'shape': shape_label
                                })
                                self.camera_3d.update_center(self.strokes)

                            self.current_stroke_pts.clear()

                        cursor_col = (180, 180, 180)

                    # Render stylish holographic reticle at right-hand tip
                    cv2.circle(frame, (cx, cy), self.brush_size + 3, cursor_col, 2)
                    cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1)

            # ----------------------------------------------------
            # 4. Render All Neon Strokes & Active In-Progress Stroke
            # ----------------------------------------------------
            render_stroke_list = list(self.strokes)
            if self.current_stroke_pts:
                render_stroke_list.append({
                    'points': self.current_stroke_pts,
                    'color': self.active_color if not self.is_eraser else (100, 100, 255),
                    'brush_size': self.brush_size
                })

            self.visuals.render_neon_strokes(frame, render_stroke_list, self.camera_3d)

            # ----------------------------------------------------
            # 5. Render Particle Sparks & Ripple Waves
            # ----------------------------------------------------
            self.visuals.particles.update_and_draw(frame)
            self.visuals.render_ripples(frame)

            # ----------------------------------------------------
            # 6. Render Sci-Fi HUD
            # ----------------------------------------------------
            extra_status = []
            if self.mode == '3d_orbit':
                extra_status.append(f"YAW: {int(self.camera_3d.yaw)}° | PITCH: {int(self.camera_3d.pitch)}°")
                if self.camera_3d.auto_orbit:
                    extra_status.append("[AUTO-ORBIT: ON]")
            if self.camera_3d.zoom != 1.0:
                extra_status.append(f"ZOOM: {self.camera_3d.zoom:.1f}x")

            extra_str = " | ".join(extra_status) if extra_status else "LEFT PALM: Show Palette | PINCH BOTH: Zoom/Pan"

            self.visuals.render_hud(
                frame,
                active_color=self.active_color,
                active_mode=self.mode,
                fps=self.fps,
                extra_info=extra_str
            )

            cv2.imshow("Air Canvas // MARK VII", frame)

            # ----------------------------------------------------
            # 7. Keyboard Shortcuts
            # ----------------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break
            elif key == ord('u'):
                self.undo_last_stroke()
            elif key == ord('c'):
                self.clear_canvas()
            elif key == ord('s'):
                self.save_artwork(frame)
            elif key == ord('m'):
                # Cycle modes
                modes = ['2d_draw', 'auto_shape', '3d_orbit']
                next_mode = modes[(modes.index(self.mode) + 1) % len(modes)]
                self.set_mode(next_mode)
            elif key == ord('o'):
                state = self.camera_3d.toggle_auto_orbit()
                self.visuals.notify(f"Auto-Orbit: {'ON' if state else 'OFF'}")
            elif key == ord('r'):
                self.camera_3d.reset_view()
                self.visuals.notify("Camera View Reset")
            elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7')]:
                idx = key - ord('1')
                col_name, col_bgr = VisualsEngine.PALETTE_COLORS[idx]
                self.active_color = col_bgr
                self.is_eraser = False
                self.visuals.notify(f"Color: {col_name.upper()}")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = AirCanvasApp()
    app.run()

