# Reusable optimization guide

Use only the sections needed for the task. Apply the active iteration profile first.

## Optuna and search efficiency

- State why each dimension can address an observed limitation. Use logarithmic sampling for learning rate and categorical choices for discrete values. Avoid a full Cartesian grid unless its cost is justified.
- A seeded `TPESampler` is a reasonable starting proposal, not a promise of finding an optimum. With few trials, expect weak coverage. Keep one trial at a time on one GPU unless a different resource plan is approved.
- Set the agreed seed before constructing a fresh model in every trial, including fresh parameters and BatchNorm buffers. Recreate the optimizer, scaler, stopping counters, and loaders' random state. Do not reuse a trained baseline or previous trial's state. Independent trials may share the same seed; different seeds are not required. A seeded sampler alone does not make training deterministic. In a future approved transfer-learning study, load the same original pretrained encoder weights separately for each trial, never a previous trial's trained weights.
- Define the objective before searching, for example best validation mIoU within each trial's allowed epochs. Report current epoch mIoU with `trial.report`, using a consistent zero-based epoch step. Compare at the same training stage.
- For `MedianPruner`, explicitly consider `n_startup_trials`, `n_warmup_steps`, `interval_steps`, and `n_min_trials`. Do not prune a noisy first epoch using a single reference trial. Keep warm-up meaningful relative to the trial length.
- Early Stopping follows one run's progress; pruning compares trials. Save the best checkpoint independently of either stopping rule. Restore that checkpoint for evaluation.
- Optuna's study timeout is not an interrupt for a running objective. Track a monotonic deadline inside the training loop at safe batch/epoch boundaries. Stop admitting new trials before the final-training reserve is consumed.
- Distinguish performance pruning, Early Stopping, OOM, numerical failure, and budget interruption in CSV. Keep both Optuna state and a separate stop reason. Do not return a fake score or mark a partial, budget-interrupted trial as normally completed. Define interrupt handling before execution.

## Segmentation losses

Use logits `(N, C, H, W)` and integer targets `(N, H, W)` with the verified project mapping. Weighted Cross-Entropy receives logits, not softmax outputs, and uses `ignore_index=255` for this project's unchanged targets. Unknown is not a ninth class and receives no class weight. Read training-only class weights from the agreed calculation; validation and test labels must not determine weights.

For weighted CE epoch reporting, aggregate its unreduced weighted numerator and the sum of valid target weights. Averaging batch means or dividing by valid pixel count gives a different quantity when weights vary.

For soft Dice, form probabilities and a safe temporary target for one-hot encoding. A replacement of ignore ID 255 with 0 is only an indexing aid: use the original valid mask to remove ignored pixels from predictions, targets, intersections, and both denominator terms. Keep the original target unchanged for CE. Use floating-point probabilities, not argmax labels, for Dice loss.

Document smoothing, class averaging, absent-class behavior, and the fixed CE/Dice coefficient. An absent target class can still receive false-positive probability; do not silently remove that penalty. Keep loss reduction separate from evaluation metric aggregation. Compare segmentation metrics across loss choices, not their raw loss scales.

Check ignored-pixel invariance, all-ignored batches, absent classes, finite gradients, and hand-calculated metrics. Skip all-ignored training batches, including the optimizer step, so weight decay does not update the model without supervision.

## GPU and Mixed Precision

Check the actual PyTorch build, CUDA availability, device memory, and supported dtypes. CPU checks do not establish GPU speed or AMP compatibility. Record versions and measured throughput; do not infer a GPU from a previous run.

Use the installed-version `torch.amp` API. Autocast covers forward/loss computation; backward runs outside that context. CUDA float16 normally uses a fresh GradScaler per run. Keep parameters in their normal dtype rather than manually converting the model to half precision. Use float32 for sensitive Dice reductions when needed. Validate finite losses, gradients, and predictions against a small float32 check before accepting AMP.

Measure peak memory and epoch time. Release trial references between runs. Treat OOM as resource infeasibility, not bad segmentation quality. Do not silently change the effective batch size through fallback or gradient accumulation. Keep CPU fallback available for small checks, not as an automatic replacement for the planned GPU study.

## Modular models and future NAS

Prefer a small configuration and readable functions for model construction, loss construction, one training epoch, and validation. Each architecture must return compatible logits; adapt dictionary outputs explicitly when needed. Keep output class count and preprocessing contracts outside architecture-specific internals.

For pretrained ResNet34 U-Net or DeepLabV3+, verify weight sources, input normalization, output resolution, trainable layers, parameter count, and memory before comparison. Architecture, initialization, and normalization changes are separate sources of performance differences; disclose them. Keep model choice and encoder choice conditional rather than sampling impossible combinations.

NAS is future work. Require an explicit hypothesis, a small permitted set of structural choices, and a separate cost plan. Fix an agreed evaluation budget, reject invalid shapes before training, and consider mIoU alongside memory, parameters, and latency. Re-evaluate selected candidates; do not infer reliable rankings from unequal short runs or introduce weight-sharing search without justification.

## Backward compatibility with checkpoints

Before making a model configurable, inspect the legacy constructor and checkpoint structure, including whether weights are under `model`, `state_dict`, or another verified key. Preserve the original files, constructor defaults, layer names, and tensor shapes, or retain a tested legacy loading path. Do not assume all historical U-Net checkpoints have the same channel width.

Restore the original activation, normalization, class mapping, and preprocessing as well as parameters. Parameter-free changes can alter predictions even when loading succeeds. Load on an explicit device with `map_location`, use the installed-version loading API, and require `load_state_dict(..., strict=True)` for baseline restoration. Do not hide missing keys with `strict=False`. Any necessary key migration must be explicit and tested, without overwriting the source checkpoint.

When authorized to implement the refactor, compare old and new loaders in evaluation mode on fixed inputs: matching keys/shapes, finite logits, and output agreement within a stated numerical tolerance. Missing legacy code or settings is a compatibility gap to report, not permission to guess.

Keep baseline restoration separate from independent search initialization. Resume a trial only from that same trial's compatible model, optimizer, scaler, random state, and settings. Restore epoch progress, elapsed budget, best-score/checkpoint tracking, stopping counters, and scheduler state when applicable. If these are missing, do not claim an exact resume. Store a format version and complete model configuration in new checkpoints; do not invent metadata in old ones.

## CSV evidence and interpretation

Use unique study/run/trial IDs. Keep one epoch table and one trial summary, plus the project brief's existing experiment fields. Add optimization-specific fields only where useful:

| Record | Required information |
|---|---|
| Epoch | IDs, epoch completed, training/validation metrics, elapsed time |
| Trial | Sampled parameters, Optuna state, stop reason, epochs completed, best epoch/score, actual cost, checkpoint path |
| Protocol | Fixed settings, search space, sampler/pruner settings, loss details, device/AMP, versions, split and code identity |

Write completed epoch records as work progresses. Preserve interrupted and failed records, leaving unavailable metrics empty rather than zero. Export `study.trials_dataframe()` as a summary when useful; it does not replace epoch history, checkpoints, or full study state for exact resumption. CSV tracking does not require a cloud service.

Before interpreting results, match run IDs, settings, checkpoint, and metric tables. Recompute validation metrics from the selected checkpoint when authorized. Report absolute mIoU differences in percentage points. Describe unequal epochs, elapsed budgets, precision, capacity, and pretraining; do not call these controlled single-factor comparisons.

Use class/region errors and curves to propose the next test. Low training and validation scores suggest underfitting but do not prove it. Noisy validation is not alone proof of overfitting. Multiple trials reuse validation labels, so a small gain can reflect selection noise. Repeat finalists only if authorized and affordable; otherwise state the single-seed limitation. Five-epoch winners are provisional until the planned final evaluation.

## Official technical references

Check documentation compatible with the installed versions; stable pages may change.

- [Optuna search spaces](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/002_configurations.html)
- [Optuna efficient optimization and pruning](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html)
- [MedianPruner parameters](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.MedianPruner.html)
- [Study optimization, stopping, and CSV export](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)
- [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)
- [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [PyTorch saving and loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [PyTorch Module and load_state_dict](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)

The custom Dice guidance above is a design requirement to verify, not a claim that PyTorch supplies this exact combined loss.
