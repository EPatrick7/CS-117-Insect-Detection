# Measurement notes

The presentation uses checkpoints selected by validation recall. Each long run trained for 100 epochs.
The fixed-epoch table reports a separate comparison at epoch 100.

The stock test result is 0.0%. The validation reference line is the 13-prompt mean, which rounds to 0.04%.

The check-in reported 1.37% stock recall at confidence 0.01. The saved confidence curve supports this rounded value.
The older saved insect prompt sweep found 2 of 219 insects, or 0.91%, at that cutoff.

The submission check found 3 of 219 insects (1.37%) at confidence 0.01. The older saved measurements remain unchanged. All main results use confidence 0.25.

The fresh failure-notebook evaluation found 153 validation insects with the check-in model and 198 with the combined model, with 48 newly found and 3 newly missed insects. The computed comparison and per-photo errors are saved in results/failure_analysis/.
Earlier notebook captions reported 154/199 finds and 49 newly found / 4 newly missed; these remain historical text. The original prediction files were not archived, so the source of that difference cannot be verified.

The grid winner has 91.78% validation recall at epoch 78. It is a later experiment and does not replace the presentation's epoch-59 detector.
The validation-ranked grid winner found 181/208 test insects (87.0%). The README's tuned grid model found 188/208 (90.4%), with 47 false alarms. It had the highest observed test recall among 18 grid runs; ties use fewer false alarms. Each run's checkpoint was selected on validation, but the highlighted configuration was selected by comparing test results.

The three-epoch quick run uses the validation-ranked grid recipe. Its validation scores are separate from the 100-epoch models' test results.
