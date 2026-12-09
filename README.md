# DG Vision Studio AI

Industrial machine-vision desktop application built with Python and PySide6.

## Phase 1
- USB camera and DroidCam support through OpenCV
- Open, display and save images
- Grayscale, Gaussian blur, threshold and Canny processing
- Recipe save/load (JSON)
- Multi-ROI data model and interactive ROI overlay
- Background camera capture thread
- Logging and automated test suite
- GitHub Actions Windows x64 EXE build and packaged-app smoke test

## Requirements
- Windows 10/11 x64
- Python 3.12 (for development only)
- USB webcam or DroidCam for physical camera tests

## Run from source
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

## Automated tests
```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
```

The automated suite checks image processing, GUI initialization, image display/update, ROI list synchronization, Recipe save/load and captured-image persistence.

## Build and verify the Windows EXE
GitHub Actions runs this release gate on every push to the main branch:

1. Install Python dependencies.
2. Compile-check the application.
3. Run unit and GUI integration tests.
4. Package the application with PyInstaller in onedir mode.
5. Launch the packaged EXE with `--smoke-test`.
6. Verify the main window and central widget are initialized.
7. Upload the ZIP artifact only if every preceding step passes.

Open the [Actions page](https://github.com/DG98AUTOMATION/DG-VISION-AI/actions) to see the live run and download the artifact named `DG-Vision-Studio-AI-Windows-x64` from a successful run.

The EXE smoke test runs without a physical camera. Camera enumeration, live streaming, exposure controls and long-duration stability still require a real Windows PC and camera device.

## Build locally
```powershell
pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --onedir --name DG-Vision-Studio-AI main.py
```

The application is still in Phase 1. Industrial camera SDKs, AI inference/training and PLC communication are planned for later phases and are not represented as implemented features.
