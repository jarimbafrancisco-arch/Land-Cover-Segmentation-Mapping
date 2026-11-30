---
name: ml-optimization
description: Use when planning, implementing, or reviewing Optuna experiments, segmentation losses, GPU efficiency, or CNN optimization results in this repository, including future architecture search. Not for routine EDA, portfolio edits, or training unrelated to an optimization task.
---

# ML Optimization

Use measured errors and compute costs to choose useful experiments. A search result is evidence about the tested configurations, not proof of an optimal model.

## Project context

Locate the repository root. Read its `AGENTS.md`, `CODEX_PROJECT_BRIEF.md`, and current optimization plan. They own project scope, data rules, evaluation requirements, and action permissions; do not copy their full instructions here. If a required document is missing, ask for it. The two instruction files may be local-only after a clone.

For Iteration 0, read [iteration-0.md](references/iteration-0.md) and the Word plan it links. For technical decisions, read the relevant sections of [optimization-guide.md](references/optimization-guide.md). Later iterations use a separately agreed protocol, not an automatic extension of Iteration 0.

This skill supplies guidance. Invoking it does not authorize installations, training, uploads, or changes to the approved experiment scope.

## Working method

1. Inspect the current notebook, shared loader, model, saved settings, and result files. Identify which checkpoint produced each table. Use observed class errors, curves, and regional results to state a testable hypothesis.
2. Present the smallest useful search: changed factors, fixed factors, allowed values, objective, pruning policy, and cost estimate. Separate measured facts, hypotheses, and missing evidence. Check installed versions against official documentation before choosing APIs.
3. Establish hardware feasibility and reserve time for final training and evaluation. Use functional checks before full trials. If the approved plan cannot fit, present the evidence and request an adjustment; do not silently change resolution, data, trial count, or training budget.
4. When implementation and execution are authorized, use simple reusable model, loss, training, and validation functions. Keep trials independent. Follow the technical guide for checkpoint compatibility, losses, AMP, stopping, and CSV records.
5. Select using validation evidence. Treat short trials as screening. Compare the selected final run with the original baseline under a documented protocol, including compute and pretraining differences.
6. Explain whether the result supports the hypothesis, which classes or regions changed, what remains uncertain, and the next justified experiment. Stop when the remaining budget cannot support a useful comparison.

## Response and evidence

For a proposal, give: evidence, hypothesis, changed and fixed settings, estimated cost, and a clear decision.

For a result, give: run IDs and artifact paths, completed work, metric and cost differences, limitations, and the next decision. Report failed, pruned, and interrupted work separately from completed trials. Never invent missing results or interpret a larger search as proof of better science.

## Skill maintenance

Keep iteration-specific constraints in their reference file. Update guidance only when project decisions or observed failures justify it. Do not turn a new architecture request into an unbounded search.

Format reference: [Official Codex skills documentation](https://learn.chatgpt.com/docs/build-skills).
