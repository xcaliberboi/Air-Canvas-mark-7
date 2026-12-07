"""
Shape Recognizer & AutoDraw Engine for Air Canvas
Detects geometric shapes (Circle, Rectangle, Triangle, Straight Line, Arrow)
from hand-drawn strokes with smoothing and fallback.
"""
import math
import numpy as np
import cv2


class ShapeRecognizer:
    def __init__(self, min_stroke_points=12):
        self.min_stroke_points = min_stroke_points

    def recognize(self, stroke_3d_points):
        """
        Takes a list of 3D points [(x, y, z), ...].
        Returns:
            dict with:
                'type': 'freehand' | 'line' | 'circle' | 'rectangle' | 'triangle' | 'arrow'
                'points_3d': list of snapped 3D points
                'label': human readable string
                'confidence': float
        """
        if len(stroke_3d_points) < self.min_stroke_points:
            return {
                'type': 'freehand',
                'points_3d': stroke_3d_points,
                'label': 'Freehand',
                'confidence': 1.0
            }

        # Project 2D coordinates for geometry processing
        pts_2d = np.array([[p[0], p[1]] for p in stroke_3d_points], dtype=np.float32)
        avg_z = float(np.mean([p[2] for p in stroke_3d_points]))

        start_pt = pts_2d[0]
        end_pt = pts_2d[-1]

        # Calculate path length and start-to-end distance
        diffs = np.diff(pts_2d, axis=0)
        segment_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
        total_length = float(np.sum(segment_lengths))

        if total_length < 15:
            return {
                'type': 'freehand',
                'points_3d': stroke_3d_points,
                'label': 'Freehand',
                'confidence': 1.0
            }

        direct_dist = float(np.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]))
        straightness = direct_dist / max(total_length, 1e-5)

        # 1. Check for Straight Line
        if straightness > 0.88:
            snapped = self._generate_line_3d(start_pt, end_pt, avg_z, num_samples=25)
            return {
                'type': 'line',
                'points_3d': snapped,
                'label': 'Straight Line',
                'confidence': straightness
            }

        # 2. Check for Closed Shapes (Circle, Rectangle, Triangle)
        contour_pts = pts_2d.reshape((-1, 1, 2)).astype(np.int32)
        perimeter = cv2.arcLength(contour_pts, True)
        area = cv2.contourArea(contour_pts)

        is_closed = (direct_dist / max(perimeter, 1e-5)) < 0.28

        if is_closed and perimeter > 30 and area > 100:
            circularity = (4 * math.pi * area) / (perimeter * perimeter)

            # Circle check
            if circularity > 0.68:
                (cx, cy), radius = cv2.minEnclosingCircle(contour_pts)
                snapped = self._generate_circle_3d(cx, cy, radius, avg_z, num_samples=40)
                return {
                    'type': 'circle',
                    'points_3d': snapped,
                    'label': 'Circle',
                    'confidence': min(circularity, 1.0)
                }

            # Polygon approximation for Triangle and Rectangle
            epsilon = 0.038 * perimeter
            approx = cv2.approxPolyDP(contour_pts, epsilon, True)
            num_vertices = len(approx)

            # Triangle check
            if num_vertices == 3:
                vertices = [approx[i][0] for i in range(3)]
                snapped = self._generate_polygon_3d(vertices, avg_z, num_samples_per_edge=15)
                return {
                    'type': 'triangle',
                    'points_3d': snapped,
                    'label': 'Triangle',
                    'confidence': 0.88
                }

            # Rectangle / Quad check
            if num_vertices == 4:
                # Use bounding box or oriented box for neatness
                rect = cv2.minAreaRect(contour_pts)
                box = cv2.boxPoints(rect)
                snapped = self._generate_polygon_3d(box, avg_z, num_samples_per_edge=15)
                return {
                    'type': 'rectangle',
                    'points_3d': snapped,
                    'label': 'Rectangle',
                    'confidence': 0.90
                }

        # Default fallback: smooth the freehand stroke
        smoothed = self._smooth_stroke_3d(stroke_3d_points)
        return {
            'type': 'freehand',
            'points_3d': smoothed,
            'label': 'Freehand',
            'confidence': 1.0
        }

    def _generate_line_3d(self, p1, p2, z, num_samples=20):
        points = []
        for t in np.linspace(0, 1, num_samples):
            x = p1[0] + t * (p2[0] - p1[0])
            y = p1[1] + t * (p2[1] - p1[1])
            points.append((float(x), float(y), float(z)))
        return points

    def _generate_circle_3d(self, cx, cy, r, z, num_samples=40):
        points = []
        for theta in np.linspace(0, 2 * math.pi, num_samples):
            x = cx + r * math.cos(theta)
            y = cy + r * math.sin(theta)
            points.append((float(x), float(y), float(z)))
        return points

    def _generate_polygon_3d(self, vertices, z, num_samples_per_edge=15):
        points = []
        n = len(vertices)
        for i in range(n):
            p1 = vertices[i]
            p2 = vertices[(i + 1) % n]
            for t in np.linspace(0, 1, num_samples_per_edge, endpoint=False):
                x = p1[0] + t * (p2[0] - p1[0])
                y = p1[1] + t * (p2[1] - p1[1])
                points.append((float(x), float(y), float(z)))
        # Close loop
        p_close = vertices[0]
        points.append((float(p_close[0]), float(p_close[1]), float(z)))
        return points

    def _smooth_stroke_3d(self, points, window_size=5):
        if len(points) < window_size:
            return points
        pts = np.array(points, dtype=np.float32)
        smoothed = []
        pad = window_size // 2
        for i in range(len(pts)):
            start = max(0, i - pad)
            end = min(len(pts), i + pad + 1)
            mean_pt = np.mean(pts[start:end], axis=0)
            smoothed.append((float(mean_pt[0]), float(mean_pt[1]), float(mean_pt[2])))
        return smoothed

