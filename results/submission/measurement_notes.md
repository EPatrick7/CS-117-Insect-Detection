# Measurement notes

The presentation uses checkpoints selected by validation recall. Each long run trained for 100 epochs.
The fixed-epoch table reports a separate comparison at epoch 100.

The stock test result is 0.0%. The validation reference line is the 13-prompt mean, which rounds to 0.04%.

The check-in reported 1.37% stock recall at confidence 0.01. The saved confidence curve supports this rounded value.
The older saved insect prompt sweep found 2 of 219 insects, or 0.91%, at that cutoff.

The submission check found 3 of 219 insects (1.37%) at confidence 0.01. The older saved measurements remain unchanged. All main results use confidence 0.25.

The failure notebook uses a separate box matcher. Its validation counts are 154 and 199, with 49 newly found and four newly missed insects.
The main tables use Ultralytics one-to-one counts of 153 and 198. Do not combine the two counting methods.

The grid winner has 91.78% validation recall at epoch 78. It is a later experiment and does not replace the presentation's epoch-59 detector.
