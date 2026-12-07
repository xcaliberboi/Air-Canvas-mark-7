"""
Air Canvas // MARK VII
Legacy wrapper for computervisioncode.py
Runs the enhanced multi-hand Tony Stark Hologram Canvas.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from app import AirCanvasApp

if __name__ == "__main__":
    app = AirCanvasApp()
    app.run()
