# Labels used by the original training runs

These three YOLO label files contain the annotations used by the three-epoch
check-in and the original two 100-epoch combined runs. The [source record](provenance.json)
lists the source revision, original paths, and file hashes.

The later [annotation update](../INSECT12C/README.md#label-corrections) covered four photos.
It changed the YOLO labels in `img182.txt`, `img631.txt`, and `img824.txt`.
For `img528`, only the XML annotation changed. All other current training YOLO
labels match this version.

`python -m src.train_experiment --experiment combined-all` creates a separate
training dataset under `runs/reproduction/`. It links or copies the images and
uses these three earlier labels with copies of the remaining labels.
The five isolated augmentation recipes use the current labels.
