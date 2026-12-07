"""
Visuals & Holographic Rendering Engine for Air Canvas
Implements:
- Multi-pass Neon Glow / Bloom Laser Shaders
- Dynamic Spark & Particle Trail System
- Tony Stark Left-Hand Radial Hologram Palette
- Sci-Fi HUD Overlays & Visual Feedback
"""
import math
import random
import time
import numpy as np
import cv2


class Particle:
    def __init__(self, x, y, color):
        self.x = float(x)
        self.y = float(y)
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(1.0, 3.5)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed - random.uniform(0.5, 1.5)  # slight upward float
        self.life = 1.0
        self.decay = random.uniform(0.04, 0.08)
        self.color = color
        self.size = random.uniform(2.0, 4.5)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vx *= 0.94
        self.vy *= 0.94
        self.life -= self.decay
        self.size = max(1.0, self.size * 0.96)
        return self.life > 0

    def draw(self, overlay):
        alpha = max(0.0, min(1.0, self.life))
        color = (
            int(self.color[0] * alpha),
            int(self.color[1] * alpha),
            int(self.color[2] * alpha)
        )
        center = (int(self.x), int(self.y))
        radius = int(self.size)
        cv2.circle(overlay, center, radius, color, -1)


class ParticleEngine:
    def __init__(self, max_particles=150):
        self.particles = []
        self.max_particles = max_particles

    def emit(self, x, y, color, count=2):
        for _ in range(count):
            if len(self.particles) < self.max_particles:
                self.particles.append(Particle(x, y, color))

    def update_and_draw(self, frame):
        alive = []
        for p in self.particles:
            if p.update():
                p.draw(frame)
                alive.append(p)
        self.particles = alive


class PaletteButton:
    def __init__(self, id_name, label, angle_deg, inner_r, outer_r, color, kind="tool"):
        self.id_name = id_name
        self.label = label
        self.angle_deg = angle_deg
        self.inner_r = inner_r
        self.outer_r = outer_r
        self.color = color          # BGR
        self.kind = kind            # "color" or "tool"
        self.dwell_time = 0.0
        self.selected = False


class VisualsEngine:
    # Palette Colors (BGR Neon Tones)
    COLOR_CYAN = (255, 255, 0)
    COLOR_MAGENTA = (255, 0, 255)
    COLOR_LIME = (50, 255, 50)
    COLOR_YELLOW = (0, 255, 255)
    COLOR_ORANGE = (0, 165, 255)
    COLOR_PURPLE = (255, 50, 180)
    COLOR_WHITE = (255, 255, 255)

    PALETTE_COLORS = [
        ("Cyan", COLOR_CYAN),
        ("Magenta", COLOR_MAGENTA),
        ("Lime", COLOR_LIME),
        ("Yellow", COLOR_YELLOW),
        ("Orange", COLOR_ORANGE),
        ("Purple", COLOR_PURPLE),
        ("White", COLOR_WHITE),
    ]

    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.particles = ParticleEngine()

        # Notification banner state
        self.notification_text = ""
        self.notification_expiry = 0.0

        # Ripple pulse effect on button selection
        self.ripples = []

        # Left Palm Palette layout
        self.palette_buttons = self._init_palette()

    def _init_palette(self):
        buttons = []
        # 1. Outer Ring: 7 Colors
        num_colors = len(self.PALETTE_COLORS)
        angle_step = 360.0 / num_colors
        for i, (name, col) in enumerate(self.PALETTE_COLORS):
            ang = i * angle_step
            buttons.append(PaletteButton(
                id_name=f"color_{name.lower()}",
                label=name,
                angle_deg=ang,
                inner_r=85,
                outer_r=125,
                color=col,
                kind="color"
            ))

        # 2. Inner Ring: 5 Action Tools
        tools = [
            ("draw_2d", "2D DRAW", (255, 255, 0)),
            ("mode_3d", "3D ORBIT", (0, 255, 255)),
            ("auto_shape", "AUTOSHAPE", (50, 255, 50)),
            ("eraser", "ERASER", (180, 180, 180)),
            ("clear", "CLEAR", (0, 0, 255)),
        ]
        num_tools = len(tools)
        tool_step = 360.0 / num_tools
        for i, (tid, label, col) in enumerate(tools):
            ang = i * tool_step
            buttons.append(PaletteButton(
                id_name=tid,
                label=label,
                angle_deg=ang,
                inner_r=40,
                outer_r=80,
                color=col,
                kind="tool"
            ))
        return buttons

    def notify(self, message, duration=2.5):
        self.notification_text = message
        self.notification_expiry = time.time() + duration

    def trigger_ripple(self, x, y, color):
        self.ripples.append({
            'x': int(x),
            'y': int(y),
            'radius': 10,
            'max_radius': 60,
            'color': color,
            'life': 1.0
        })

    def render_ripples(self, frame):
        alive = []
        for r in self.ripples:
            r['radius'] += 4
            r['life'] -= 0.08
            if r['life'] > 0 and r['radius'] < r['max_radius']:
                alpha = r['life']
                color = (
                    int(r['color'][0] * alpha),
                    int(r['color'][1] * alpha),
                    int(r['color'][2] * alpha)
                )
                cv2.circle(frame, (r['x'], r['y']), int(r['radius']), color, 2)
                alive.append(r)
        self.ripples = alive

    def render_neon_strokes(self, frame, all_strokes, camera):
        """
        Renders all strokes with multi-pass neon laser bloom and depth cueing.
        """
        if not all_strokes:
            return

        # Prepare bloom mask for high-intensity glow
        bloom_mask = np.zeros_like(frame)

        for stroke in all_strokes:
            pts_3d = stroke['points']
            color = stroke['color']
            brush_size = stroke.get('brush_size', 6)

            if len(pts_3d) < 2:
                continue

            # Project 3D points to screen space
            projected = []
            for p in pts_3d:
                sx, sy, depth_factor, visible = camera.world_to_screen(p[0], p[1], p[2])
                if visible:
                    projected.append(((sx, sy), depth_factor))

            if len(projected) < 2:
                continue

            # Draw glow on bloom mask and core on frame
            for i in range(len(projected) - 1):
                p1, df1 = projected[i]
                p2, df2 = projected[i + 1]
                avg_df = (df1 + df2) / 2.0

                glow_size = max(4, int(brush_size * 2.8 * avg_df))
                core_size = max(2, int(brush_size * avg_df))

                # Depth-adjusted color brightness
                b = int(np.clip(color[0] * avg_df, 0, 255))
                g = int(np.clip(color[1] * avg_df, 0, 255))
                r = int(np.clip(color[2] * avg_df, 0, 255))
                depth_color = (b, g, r)

                # Draw outer glow on bloom layer
                cv2.line(bloom_mask, p1, p2, depth_color, glow_size, cv2.LINE_AA)

                # Draw crisp core on frame
                # Pastel white-tinted core for realistic laser bloom
                core_color = (
                    int(min(255, b * 0.4 + 180)),
                    int(min(255, g * 0.4 + 180)),
                    int(min(255, r * 0.4 + 180))
                )
                cv2.line(frame, p1, p2, core_color, core_size, cv2.LINE_AA)

        # Apply Gaussian blur to the bloom mask for authentic neon diffusion
        blurred_bloom = cv2.GaussianBlur(bloom_mask, (19, 19), 0)
        # Combine blurred bloom with frame
        cv2.add(frame, blurred_bloom, frame)

    def render_palette(self, frame, palm_center, cursor_tip=None, dt=0.033):
        """
        Renders the holographic radial palette centered on the left palm.
        Returns: selected_action (or None)
        """
        cx, cy = palm_center
        selected_action = None

        # Draw glowing holographic center hub
        cv2.circle(frame, (cx, cy), 28, (40, 40, 40), -1)
        cv2.circle(frame, (cx, cy), 28, (255, 255, 0), 2)
        cv2.putText(frame, "JARVIS", (cx - 24, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # Outer & Inner boundary guide rings
        cv2.circle(frame, (cx, cy), 80, (80, 80, 80), 1)
        cv2.circle(frame, (cx, cy), 125, (80, 80, 80), 1)

        for btn in self.palette_buttons:
            # Calculate button button center position
            rad = math.radians(btn.angle_deg)
            r_mid = (btn.inner_r + btn.outer_r) / 2.0
            bx = int(cx + r_mid * math.cos(rad))
            by = int(cy + r_mid * math.sin(rad))

            btn_radius = 18 if btn.kind == "color" else 15

            # Check hover from cursor_tip
            is_hovered = False
            if cursor_tip is not None:
                dist_to_btn = math.hypot(cursor_tip[0] - bx, cursor_tip[1] - by)
                if dist_to_btn < btn_radius + 12:
                    is_hovered = True

            if is_hovered:
                btn.dwell_time += dt
                # Dwell selection threshold: 0.28 seconds
                if btn.dwell_time >= 0.28:
                    selected_action = btn.id_name
                    self.trigger_ripple(bx, by, btn.color)
                    btn.dwell_time = 0.0
            else:
                btn.dwell_time = max(0.0, btn.dwell_time - dt * 2)

            # Draw button background
            if btn.kind == "color":
                cv2.circle(frame, (bx, by), btn_radius, btn.color, -1)
                border_col = (255, 255, 255) if is_hovered else (40, 40, 40)
                cv2.circle(frame, (bx, by), btn_radius, border_col, 2)
            else:
                cv2.circle(frame, (bx, by), btn_radius, (30, 30, 30), -1)
                border_col = btn.color if is_hovered else (100, 100, 100)
                cv2.circle(frame, (bx, by), btn_radius, border_col, 2)
                # Text abbreviation
                short_text = btn.label[:4]
                cv2.putText(frame, short_text, (bx - 12, by + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, btn.color, 1)

            # Dwell progress arc
            if btn.dwell_time > 0:
                progress = min(1.0, btn.dwell_time / 0.28)
                end_angle = int(progress * 360)
                cv2.ellipse(frame, (bx, by), (btn_radius + 4, btn_radius + 4), 0, -90, -90 + end_angle, (0, 255, 255), 2)

        return selected_action

    def render_hud(self, frame, active_color, active_mode, fps=30.0, extra_info=None):
        """
        Futuristic Sci-Fi HUD Corner brackets, mode indicator, and banners.
        """
        h, w = frame.shape[:2]

        # 1. Holographic Corner Brackets
        c_len = 35
        hud_col = (255, 255, 0)
        # Top-Left
        cv2.line(frame, (20, 20), (20 + c_len, 20), hud_col, 2)
        cv2.line(frame, (20, 20), (20, 20 + c_len), hud_col, 2)
        # Top-Right
        cv2.line(frame, (w - 20, 20), (w - 20 - c_len, 20), hud_col, 2)
        cv2.line(frame, (w - 20, 20), (w - 20, 20 + c_len), hud_col, 2)
        # Bottom-Left
        cv2.line(frame, (20, h - 20), (20 + c_len, h - 20), hud_col, 2)
        cv2.line(frame, (20, h - 20), (20, h - 20 - c_len), hud_col, 2)
        # Bottom-Right
        cv2.line(frame, (w - 20, h - 20), (w - 20 - c_len, h - 20), hud_col, 2)
        cv2.line(frame, (w - 20, h - 20), (w - 20, h - 20 - c_len), hud_col, 2)

        # 2. Top Status Bar
        bar_bg = np.zeros((48, w, 3), dtype=np.uint8)
        cv2.rectangle(bar_bg, (0, 0), (w, 48), (20, 20, 20), -1)
        cv2.addWeighted(frame[10:58, 0:w], 0.4, bar_bg, 0.6, 0, frame[10:58, 0:w])

        # Title & Active Mode
        cv2.putText(frame, "AIR CANVAS // MARK VII", (35, 38), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 255), 1)

        # Active Mode Badge
        mode_text = f"MODE: [{active_mode.upper()}]"
        cv2.putText(frame, mode_text, (360, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 255, 50), 2)

        # Active Color Swatch
        cv2.putText(frame, "COLOR:", (620, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.circle(frame, (700, 34), 10, active_color, -1)
        cv2.circle(frame, (700, 34), 11, (255, 255, 255), 1)

        # FPS counter
        fps_text = f"FPS: {int(fps)}"
        cv2.putText(frame, fps_text, (w - 120, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 3. Notification popup banner
        if time.time() < self.notification_expiry:
            tw = len(self.notification_text) * 12 + 40
            tx = (w - tw) // 2
            cv2.rectangle(frame, (tx, 70), (tx + tw, 108), (20, 20, 30), -1)
            cv2.rectangle(frame, (tx, 70), (tx + tw, 108), (0, 255, 255), 2)
            cv2.putText(
                frame,
                self.notification_text,
                (tx + 20, 96),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        # 4. Extra info (e.g. 3D Yaw/Pitch, Zoom factor)
        if extra_info:
            cv2.putText(frame, extra_info, (35, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

