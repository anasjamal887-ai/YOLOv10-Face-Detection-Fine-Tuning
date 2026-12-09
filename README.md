# YOLOv10 Face Detector

A Windows desktop app that detects faces in images with a trained YOLOv10 model. It processes single images or batches, shows the original and annotated images side by side, and saves the annotated results.

## Run on Windows

Open PowerShell in the repository folder. Use Python 3.10, the version used to test this app.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe "Pyqt GUi.py"
```

If you already have the project's Conda environment, activate it and run `python "Pyqt GUi.py"` from this folder.

1. Leave the Model field set to the included checkpoint at `runs/train/exp16/weights/best.pt`.
2. Add one or more images, or select an image folder. Use the CPU option if you are running without CUDA.
3. Start detection. The default output folder is `runs/detect_gui/multi_image_before_after`.

## Credits

The bundled detection library comes from [THU-MIG/YOLOv10](https://github.com/THU-MIG/yolov10) and [Ultralytics](https://github.com/ultralytics/ultralytics). Its AGPL-3.0 license is included in [LICENSE](LICENSE).
