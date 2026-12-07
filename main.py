"""
Air Canvas // MARK VII Entrypoint
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from app import AirCanvasApp

def main():
    app = AirCanvasApp()
    app.run()

if __name__ == "__main__":
    main()
