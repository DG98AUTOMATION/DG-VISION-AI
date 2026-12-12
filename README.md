# DG Vision Studio AI

**Version 0.2.0** — Windows x64 industrial machine-vision desktop application built with Python, PySide6 and OpenCV.

The project is developed in six phases. The current source includes a usable Phase 1–6 foundation, with optional dependencies and real-hardware commissioning clearly separated from CI validation.

## Implemented capabilities

### Phase 1 — Vision workstation
- USB webcam and DroidCam through OpenCV
- Open/save image files, including Vietnamese and Unicode paths
- Live camera capture on a background thread
- Camera stream-loss detection and safe shutdown handling
- Grayscale, Gaussian blur, threshold and Canny
- Interactive multi-ROI create, move and resize
- JSON Recipe save/load
- Timestamped image captures

### Phase 2 — AI inference and model management
- ONNX Runtime CPU inference
- YOLOv8-style object-detection output decoding
- Letterbox preprocessing, confidence filtering and NMS
- Detection boxes, class labels, confidence and inference time
- Local ONNX model registry
- Optional sidecar labels file: `model-name.labels.txt`
- Inference runs in a worker thread so the GUI remains responsive

Models should be exported to ONNX with RGB NCHW input and normalized float pixels. The first supported output is the standard YOLOv8 detection tensor. Other model families/output layouts need a matching decoder.

### Phase 3 — Mitsubishi PLC communication
- SLMP / MC Protocol 3E binary TCP client
- D-register word read, configurable IP/port/address/count
- Background PLC reads from the UI
- PLC writes disabled by default in the protocol client
- D-register write API requires explicit `allow_writes=True`

The GUI currently exposes read-only PLC access. No PLC output is automatically written by camera or AI results. Before enabling any write in a future machine project, validate CPU model, Ethernet/MC protocol settings, device ranges, interlocks and safety circuit on the actual machine.

### Phase 4 — Dataset and AI training
- YOLO-format image/label import
- Label validation (class IDs, normalized coordinates and bounding boxes)
- Deterministic train/validation split
- Dataset YAML generation
- Optional Ultralytics YOLO training adapter and background worker

Training dependencies are intentionally separate from the compact inference EXE. To enable training from source:

```powershell
pip install -r requirements-ai-training.txt
```

Use a local YOLO checkpoint/configuration file and a labeled dataset. Training defaults are conservative CPU settings (50 epochs, 640 image size, batch 4). For faster training, use a separate CUDA-enabled environment and adjust the training worker settings after checking the GPU/driver compatibility.

### Phase 5 — Advanced vision and industrial cameras
- ROI metrics: area, mean/std intensity, foreground ratio and edge density
- Pixel-to-real-world calibration and distance measurement helpers
- Contour measurement
- Template matching
- Perspective rectification
- Optional GenICam USB3 Vision / GigE Vision adapter through Harvesters
- GenICam camera selection from a GenTL Producer `.cti` file

Industrial camera setup requires the manufacturer's GenTL Producer/driver and:

```powershell
pip install -r requirements-industrial-camera.txt
```

The adapter currently supports Mono8, RGB8 and BGR8 payloads. Camera-specific pixel formats, trigger/exposure controls and vendor features may require adapter extensions.

### Phase 6 — Production foundation
- Per-user application data folder (models, captures, logs and datasets)
- Persistent camera-index setting
- Rotating UTF-8 logs
- Unhandled exception and worker-thread crash reports
- Runtime diagnostics JSON export
- Windows x64 onedir EXE build
- CI test gate and packaged-EXE startup smoke test

## Requirements

- Windows 10/11 x64
- Python 3.12 for development
- USB camera, DroidCam or a supported GenICam camera for hardware tests
- ONNX model for AI inference
- Mitsubishi PLC with SLMP/MC Protocol 3E enabled for PLC read testing

## Run from source

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Optional extras:
- AI training: `pip install -r requirements-ai-training.txt`
- GenICam camera: `pip install -r requirements-industrial-camera.txt`

## Automated tests

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
```

The test suite covers image processing, Unicode paths, GUI workflows, mocked OpenCV/GenICam cameras, camera stream-loss handling, ONNX preprocessing/decoding, model registry, Mitsubishi MC protocol frames and safe writes, dataset validation/splitting, ROI/contour/template/perspective tools, and diagnostics export.

## Build and download Windows EXE

GitHub Actions builds on Windows and only uploads the artifact if all gates pass:

1. Install dependencies.
2. Compile-check source.
3. Run all unit and GUI integration tests.
4. Build onedir EXE with ONNX Runtime bundled.
5. Launch packaged EXE with `--smoke-test`.
6. Verify visible main window, central widget, writable app-data folder and model registry.
7. ZIP and upload the artifact.

- [Latest successful/active builds](https://github.com/DG98AUTOMATION/DG-VISION-AI/actions)
- [Repository source](https://github.com/DG98AUTOMATION/DG-VISION-AI)

Download `DG-Vision-Studio-AI-Windows-x64` from the Artifacts section of a successful workflow run. Extract the ZIP fully, then launch `DG-Vision-Studio-AI.exe` from the extracted folder; do not copy the EXE out by itself.

The CI smoke test verifies packaged startup, not actual camera connectivity, PLC communication, AI model accuracy or long-duration operation on a production machine. Those require commissioning on the target Windows PC and hardware.

## User data locations

On Windows, user data is stored under:

`%LOCALAPPDATA%\DG98AUTOMATION\DG Vision Studio AI\`

Folders include:
- `models\` — imported ONNX models and registry
- `captures\` — captured images
- `datasets\default\` — YOLO dataset and class list
- `logs\` — rotating application log and smoke report
- `crashes\` — unhandled exception reports

## Safety and limitations

- PLC UI is read-only.
- No automatic machine outputs, interlocks, safety functions or reject actuators are controlled.
- Model results must be validated with representative production images before use.
- GenICam needs a compatible vendor CTI/driver.
- AI training and industrial camera packages are optional source-environment add-ons; they are not bundled into the compact standard EXE.
