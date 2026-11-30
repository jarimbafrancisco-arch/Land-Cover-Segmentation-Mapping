# Iteration 0: baseline optimization

Source of truth: [Improvement and Optimization Plan](<../../../../docs/Improvements and Optimization Plan.docx>). Read the current document before applying this profile. Word text can be read without changing the file using Python's `zipfile` and `xml.etree.ElementTree` on `word/document.xml`. If this summary conflicts with a revised plan, explain the difference and clarify the active protocol.

## Fixed conditions

Optimize the existing lightweight U-Net baseline. Keep its 256 x 256 input size, channel layout, geographical split manifest, seed, training data, preprocessing, and primary validation metric. Verify these against saved code and artifacts rather than assuming defaults. Making resolution and architecture configurable does not make them search dimensions in this iteration.

Do not add a learning-rate scheduler, new augmentation, pretrained encoders, or NAS to Iteration 0. Those belong to later approved work. Only activation is varied within the baseline architecture in the search below.

## Approved search space

| Parameter | Values |
|---|---|
| Learning rate | 0.00001 to 0.003, logarithmic sampling |
| Batch size | 4, 8, 16, 32 |
| Optimizer | Adam, AdamW |
| Weight decay | 0, 0.0001, 0.001 |
| Activation | ReLU, LeakyReLU, SiLU |
| Loss | Weighted Cross-Entropy; Weighted Cross-Entropy plus Dice |

Use the current training-derived class-weight calculation. Fix and document the Dice mixing coefficient, smoothing, class reduction, and absent-class policy before comparing losses. The plan does not specify these values; present justified choices rather than claiming they were prescribed. Do not add them as extra search dimensions without an agreed revision.

## Search and time budget

The plan targets 16 trials of five epochs, then final training of the selected configuration. Maximize global pixel-aggregated validation mIoU. The approximate two-hour GPU budget includes functional timing checks, search, validation, final training, and GPU-based final analysis. Record actual overhead and total elapsed time too.

Measure time per epoch, including validation, on the intended device within authorized checks. Estimate the complete plan and reserve final-training time before launching the study. Five-epoch trials do not establish full convergence, particularly at low learning rates. Avoid presenting their ranking as conclusive.

If 16 trials plus final training cannot fit, show the calculation and propose a bounded revision for approval. Do not reduce the dataset, silently lower the batch size after an OOM, or spend the final-training reserve on extra trials. Record infeasible configurations and their reason.

## Stopping and final comparison

Use conservative pruning with completed reference trials and an initial warm-up. Specify startup count, warm-up steps, interval, and minimum reference count before the study. If evidence is too limited or noisy, delay pruning rather than forcing it to save time.

Keep Early Stopping distinct from cross-trial pruning. Document its monitored metric, patience, and minimum improvement. With five-epoch trials, patience may not trigger; that is not a reason to make stopping aggressive. Use the agreed final-training limit and Early Stopping for the final run. Do not invent a final epoch limit from the two-hour budget alone.

Keep test regions reserved. Preserve the original baseline and compare the final selected run using the same validation protocol, per-class results, curves, and regional analysis. The recorded 30.81% validation mIoU is historical context; verify the matching artifacts before using it as the comparison value.

Keep each new checkpoint, history, settings, and class table under one unique run location. Existing evaluation reads checkpoints from `results/models/fontys_backup/` and tables from `results/models/`; verify those paths before reuse. Do not overwrite baseline tables or pair them with another run's checkpoint.
