# DG Vision Studio AI

Industrial machine-vision desktop application built with Python and PySide6.

## Current Phase 1 features
- USB camera and DroidCam support through OpenCV
- Open, display and save images
- Windows-safe image loading and saving for Vietnamese and other Unicode file paths
- Grayscale, Gaussian blur, threshold and Canny processing
- Recipe save/load (JSON)
- Multi-ROI data model and interactive ROI overlay
- Background camera capture thread
- Timestamped image capture and application logging
- Automated unit, GUI workflow and packaged-EXE smoke tests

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

The automated suite checks image-processing operations and invalid inputs, camera adapter behavior with a mocked device, GUI initialization, image display, image open/save/cancel workflows, ROI list synchronization, Recipe save/load, capture persistence, and Unicode image paths.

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

## Roadmap
- Phase 2: AI inference engine and model management
- Phase 3: Mitsubishi PLC communication with safe, configurable I/O mapping
- Phase 4: Dataset management and model training workflow
- Phase 5: Advanced inspection tools and industrial camera SDK adapters
- Phase 6: Production deployment, diagnostics and release hardening

PLC outputs remain disabled until a real PLC connection and I/O mapping are explicitly configured and validated. CI tests do not claim physical camera or PLC validation.
