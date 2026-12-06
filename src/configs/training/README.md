# Published training configurations

The eight YAML files contain the settings for the check-in, the two original
combined runs, and the five isolated augmentation runs. Model, data, project,
and output paths are relative to the repository root. The [source record](provenance.json)
lists the source arguments, checkpoint hashes, label version, and image-processing version.

These files include the settings needed to reproduce the experiments from a
fresh checkout. The five isolated augmentation configurations also remain in
their exported model folders.

Ultralytics 8.4.192 selected AdamW with `optimizer: auto` at the published epoch
budgets. The YAML files store the requested settings. Saved checkpoints can
record the learning rate and warmup values selected by the optimizer.

The [training command](../../train_experiment.py) uses these configurations and
the shared training and scoring helpers. It saves new runs in separate
reproduction folders and records any epoch or device overrides in the reproduction plan.
