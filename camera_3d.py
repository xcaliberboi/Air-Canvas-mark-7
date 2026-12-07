"""
3D Spatial Transform & Holographic Projection Engine
Handles 3D coordinate mapping, rotation (pitch/yaw), zoom/pan,
perspective projection, depth cueing, and auto-orbit showcase.
"""
import math
import numpy as np


class Camera3D:
    def __init__(self, width=1280, height=720, fov=600):
        self.width = width
        self.height = height
        self.fov = fov

        # Orientation & View Transform
        self.yaw = 0.0      # rotation around Y axis (degrees)
        self.pitch = 0.0    # rotation around X axis (degrees)
        self.zoom = 1.0     # scale factor
        self.pan_x = 0.0    # screen space horizontal pan
        self.pan_y = 0.0    # screen space vertical pan

        # Mode controls
        self.is_3d_mode = False
        self.auto_orbit = False
        self.orbit_speed = 0.8  # degrees per frame

        # Origin for rotation (center of bounding box or screen center)
        self.center_x = width / 2.0
        self.center_y = height / 2.0
        self.center_z = 0.0

    def toggle_3d_mode(self):
        self.is_3d_mode = not self.is_3d_mode
        if not self.is_3d_mode:
            # Reset view to flat front-facing
            self.yaw = 0.0
            self.pitch = 0.0
            self.auto_orbit = False
        return self.is_3d_mode

    def toggle_auto_orbit(self):
        if not self.is_3d_mode:
            self.is_3d_mode = True
        self.auto_orbit = not self.auto_orbit
        return self.auto_orbit

    def reset_view(self):
        self.yaw = 0.0
        self.pitch = 0.0
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.auto_orbit = False

    def update(self):
        if self.auto_orbit and self.is_3d_mode:
            self.yaw = (self.yaw + self.orbit_speed) % 360.0

    def rotate(self, delta_yaw, delta_pitch):
        self.yaw = (self.yaw + delta_yaw) % 360.0
        # Clamp pitch to prevent inverted flipping
        self.pitch = max(-85.0, min(85.0, self.pitch + delta_pitch))

    def pan(self, dx, dy):
        self.pan_x += dx
        self.pan_y += dy

    def apply_zoom(self, factor):
        self.zoom = max(0.3, min(4.5, self.zoom * factor))

    def update_center(self, all_strokes):
        """Update center of rotation to the centroid of all strokes."""
        if not all_strokes:
            self.center_x = self.width / 2.0
            self.center_y = self.height / 2.0
            self.center_z = 0.0
            return

        all_pts = []
        for stroke in all_strokes:
            all_pts.extend(stroke['points'])
        if not all_pts:
            return

        arr = np.array(all_pts, dtype=np.float32)
        self.center_x = float(np.mean(arr[:, 0]))
        self.center_y = float(np.mean(arr[:, 1]))
        self.center_z = float(np.mean(arr[:, 2]))

    def screen_to_world(self, sx, sy, hand_depth_ratio=1.0):
        """
        Convert current screen coordinates and estimated hand depth to 3D world point.
        hand_depth_ratio: scaled based on wrist-to-MCP distance (normalized ~1.0).
        """
        # Depth in world coordinates: closer to camera = negative Z, farther = positive Z
        # Normal hand ratio is around 1.0; 0.6 is far away, 1.4 is close
        depth_z = (1.0 - hand_depth_ratio) * 400.0

        if not self.is_3d_mode:
            # 2D flat mode: Z coordinate is kept for records but world matches screen
            return (float(sx), float(sy), float(depth_z))

        # Invert current camera transformation to place point into 3D world
        # 1. Un-pan and un-zoom
        rx = (sx - self.width / 2.0 - self.pan_x) / max(self.zoom, 0.01)
        ry = (sy - self.height / 2.0 - self.pan_y) / max(self.zoom, 0.01)
        rz = depth_z

        # 2. Invert yaw and pitch
        rad_y = -math.radians(self.yaw)
        rad_p = -math.radians(self.pitch)

        # Inverse Yaw (around Y)
        x1 = rx * math.cos(rad_y) + rz * math.sin(rad_y)
        z1 = -rx * math.sin(rad_y) + rz * math.cos(rad_y)

        # Inverse Pitch (around X)
        y2 = ry * math.cos(rad_p) - z1 * math.sin(rad_p)
        z2 = ry * math.sin(rad_p) + z1 * math.cos(rad_p)

        wx = x1 + self.center_x
        wy = y2 + self.center_y
        wz = z2 + self.center_z

        return (float(wx), float(wy), float(wz))

    def world_to_screen(self, wx, wy, wz):
        """
        Project 3D world point into 2D screen coordinates with depth cueing factor.
        Returns: (screen_x, screen_y, depth_factor, is_visible)
        """
        if not self.is_3d_mode:
            # Flat 2D rendering with pan & zoom
            sx = int((wx - self.width / 2.0) * self.zoom + self.width / 2.0 + self.pan_x)
            sy = int((wy - self.height / 2.0) * self.zoom + self.height / 2.0 + self.pan_y)
            return (sx, sy, 1.0, True)

        # Center object relative to rotation centroid
        rx = wx - self.center_x
        ry = wy - self.center_y
        rz = wz - self.center_z

        # Rotate around X (pitch)
        rad_p = math.radians(self.pitch)
        y1 = ry * math.cos(rad_p) - rz * math.sin(rad_p)
        z1 = ry * math.sin(rad_p) + rz * math.cos(rad_p)

        # Rotate around Y (yaw)
        rad_y = math.radians(self.yaw)
        x2 = rx * math.cos(rad_y) + z1 * math.sin(rad_y)
        z2 = -rx * math.sin(rad_y) + z1 * math.cos(rad_y)

        # Apply zoom
        x3 = x2 * self.zoom
        y3 = y1 * self.zoom
        z3 = z2 * self.zoom

        # Perspective projection
        camera_dist = self.fov + z3
        if camera_dist < 60:
            # Behind camera or too close
            return (0, 0, 0.0, False)

        depth_scale = self.fov / camera_dist
        sx = int(self.width / 2.0 + x3 * depth_scale + self.pan_x)
        sy = int(self.height / 2.0 + y3 * depth_scale + self.pan_y)

        # depth_factor: 1.0 is standard; >1.0 is closer, <1.0 is further
        depth_factor = float(np.clip(depth_scale, 0.35, 2.2))
        return (sx, sy, depth_factor, True)

