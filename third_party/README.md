# Copied starter code

The files in `ultralytics_replicate/` came from the [original Ultralytics Replicate starter](https://github.com/ultralytics/replicate/tree/0a50b5d7a86c907107461b554728e676086c2e62/yolov8s-worldv2) for YOLOv8s-WorldV2.

| File | Original purpose | Team changes |
| --- | --- | --- |
| [predict.py](ultralytics_replicate/predict.py) | Run a detector through Replicate's Cog interface | None; moved from the repository root |
| [download.py](ultralytics_replicate/download.py) | Download the stock detector weights | None; moved from the repository root |
| [cog.yaml](ultralytics_replicate/cog.yaml) | Configure the Cog environment and predictor | None; moved from the repository root |

All three files retain their original contents and AGPL-3.0 license headers. These files record our starting point. The documented local experiments use the team code in `src/`.

Installed libraries are separate dependencies. We import Ultralytics, its CLIP fork, PyTorch, and other packages; we do not copy those package trees into this folder. [requirements.txt](../requirements.txt) lists the environment versions. The [README](../README.md) explains how we used external code, pretrained models, data, and AI tools.
