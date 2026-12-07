@echo off
cd /d "%~dp0"
title Air Canvas // MARK VII
echo ========================================================
echo        AIR CANVAS // MARK VII (SPATIAL AR CANVAS)
echo ========================================================
echo Activating virtual environment...
call .venv\Scripts\activate.bat
echo Starting application...
echo.
echo GESTURE CONTROLS:
echo   - Right Hand Pinch: Draw / Interact
echo   - Left Hand Open Palm: Show Tony Stark Hologram Palette
echo   - Both Hands Pinch: Bimanual Pinch-to-Zoom and Pan
echo.
echo MODES:
echo   - 2D DRAW: Smooth laser neon drawing
echo   - AUTOSHAPE: Auto-snaps circles, rectangles, triangles, lines
echo   - 3D ORBIT: Spatial 3D painting & 360 degree rotation
echo.
echo KEYBOARD OVERRIDES:
echo   - 'M': Cycle Modes (2D -> AutoShape -> 3D Orbit)
echo   - 'O': Toggle Auto-Orbit 360 rotation
echo   - '1'-'7': Quick Color Switch
echo   - 'U': Undo last stroke
echo   - 'C': Clear canvas
echo   - 'S': Save high-res artwork to saved_artwork/
echo   - 'R': Reset 3D camera view
echo   - 'Q' or ESC: Quit
echo ========================================================
python main.py
if errorlevel 1 pause
