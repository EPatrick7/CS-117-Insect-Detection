# Third-party starter code

The files in `ultralytics_replicate/` came from the [original Ultralytics Replicate starter](https://github.com/ultralytics/replicate/tree/0a50b5d7a86c907107461b554728e676086c2e62/yolov8s-worldv2) for YOLOv8s-WorldV2.

| File | Original purpose | Team changes |
| --- | --- | --- |
| [predict.py](ultralytics_replicate/predict.py) | Run a detector through Replicate's Cog interface | None; moved from the repository root |
| [download.py](ultralytics_replicate/download.py) | Download the stock detector weights | None; moved from the repository root |
| [cog.yaml](ultralytics_replicate/cog.yaml) | Configure the Cog environment and predictor | None; moved from the repository root |

All three files retain their original contents and AGPL-3.0 license headers. The local experiment commands use the code in `src/`.

Ultralytics, its CLIP fork, PyTorch, and the other libraries are installed from [requirements.txt](../requirements.txt). The [README](../README.md) lists their roles, the pretrained models, and the data sources.
