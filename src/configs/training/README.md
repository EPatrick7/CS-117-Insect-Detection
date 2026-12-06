# Published training configurations

The eight YAML files retain the requested arguments from the completed runs.
Only machine-specific model, data, project, and output paths were rewritten as
repository-relative paths. `provenance.json` records the source arguments and
published checkpoint hashes, label revision, and image-pipeline version.

The original three runs were identified by matching their checkpoint bytes to
the published weights. The five isolated augmentation configurations come from
their exported run folders. No local `runs/` files are needed to use these copies.

Ultralytics' `optimizer: auto` selected AdamW for these runs. Its saved checkpoint
arguments can contain the resolved learning rate and warmup values; these YAML
files preserve the originally requested settings so version 8.4.192 makes the
same automatic choice at the published epoch budget.

`src/train_experiment.py` uses these configurations, the shared training/scoring
helpers, and separate reproduction folders. An explicit epoch or device override
is recorded in the reproduction plan. New checkpoints never replace the
published models.
