# DG Vision Studio AI

Industrial machine-vision desktop application built with Python and PySide6.

## Phase 1
- USB camera and DroidCam support through OpenCV
- Open, display and save images
- Grayscale, Gaussian blur, threshold and Canny processing
- Recipe save/load (JSON)
- Multi-ROI data model and ROI overlay
- Background camera capture thread
- Logging and basic tests
- GitHub Actions Windows EXE build

## Requirements
- Windows 10/11 x64
- Python 3.12 (for development only)
- USB webcam or DroidCam

## Run from source
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

## Tests
```powershell
python -m pytest -q
```

## Build locally
```powershell
pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --onedir --name DG-Vision-Studio-AI main.py
```

The application is still in Phase 1. Industrial camera SDKs, AI inference/training and PLC communication are planned for later phases and are not represented as implemented features.
