# YOLOv10 Face Detection Fine-Tuning

This production internship project fine-tuned YOLOv10n on two face-detection datasets and deployed the second run's checkpoint in a PyQt5 desktop app. The app processes single images or batches and saves results with bounding boxes.

## Training evidence

Both recorded runs used 50 epochs, 640-pixel inputs, a batch size of 8, and CPU training. The values below are the validation metrics at epoch 50 in the original training logs. The runs used different datasets and validation splits.

| Run | Dataset | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| [exp10](evidence/exp10) | Instructor-provided face dataset | 0.92987 | 0.89509 | 0.94537 | 0.68026 |
| [exp16](evidence/exp16) | Student-prepared face dataset | 0.99341 | 0.99315 | 0.99488 | 0.86572 |

Each run folder contains its original epoch-by-epoch CSV, training curves, precision–recall curve, and confusion matrix. The archived argument files use relative paths in place of the original desktop paths. The included [exp16 checkpoint](runs/train/exp16/weights/best.pt) is the model used in the desktop app.

![Original exp16 training and validation curves](evidence/exp16/results.png)

In a separate check for this submission, the saved exp16 checkpoint scored **0.99492 mAP@50** and **0.86928 mAP@50–95** on all 374 images in the original test split. [Test metrics and checkpoint hash](evidence/exp16/held-out-test.json) · [Test precision–recall curve](evidence/exp16/held-out-test-pr-curve.png)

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

## Train and evaluate

To reproduce the exp16 run, use the original export with 2,975 training images, 607 validation images, and 374 test images. Its original folders are `train/images` and `train/labels`, with the same layout for `val` and `test`. Arrange them as follows for this repository's [data.yaml](data.yaml).

```text
datasets/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

For each image, use the matching label file with the same basename. Each annotation is a YOLO bounding box `class x_center y_center width height`, with normalized coordinates and class `0` for a face. The report and small labeled example set are supplied separately. The example set is suitable for checking that the scripts run.

Place the [upstream YOLOv10n pretrained checkpoint](https://github.com/THU-MIG/yolov10/releases/tag/v1.1) at `pretrain_weights/yolov10n.pt`. After installing the dependencies, run these commands from the repository folder.

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe test.py
```

Training saves a new run under `runs/reproduction/train/`. Evaluation defaults to the repository's exp16 checkpoint and the test split. Pass `--weights` to evaluate a different checkpoint, or `--split val` to evaluate the validation split. Evaluation writes its metrics and plots under `runs/reproduction/eval/`.

## Credits

The bundled detection library comes from [THU-MIG/YOLOv10](https://github.com/THU-MIG/yolov10) and [Ultralytics](https://github.com/ultralytics/ultralytics). Its AGPL-3.0 license is included in [LICENSE](LICENSE).
