# Contract: rattle-train training spec

Rattle is the source of truth for training; Python/PyTorch is a
generated GPU executor only.

## Requires
- effects: none
- Spec in `rattle-train/src/lib.rt`: dataset, model, loss, optimizer,
  held-out gate, checkpoint, promotion/rollback, mirrored by
  `software_factory/rattle_train.py` verdicts.
- `transpile_pytorch(spec)` deterministically generates the GPU script
  (gpu_max shape). Hand-editing generated code is a bug; change the
  spec, regenerate. Spec hash stamps generated files, checkpoints and
  receipts; mismatched checkpoints refuse.
- Teacher is analytic/synthetic licence-clean; never train on student
  renders or restricted assets.

## Ensures
- Promote only if held-out RMSE <= 0.90x ridge AND <= 0.97x incumbent
  AND zero violations; otherwise rollback receipt. Never weaken.
- Exported JSON weights run stdlib (`forward`), no torch in app path.
- Tiny stdlib smoke trainer uses same teacher/ridge/Adam math,
  deterministic, gate verdict real. It is not a training backend.
- Same checkpoint/weights format survives a future native backend swap;
  equivalence tests are the migration gate.

## Failure modes
- Gate missed or violations present: rollback, no promotion.
- Spec hash mismatch on checkpoint/receipt: refuse to load.
- Generated executor edited by hand: regenerate from spec, reject diff.
- Rattle upstream has no GPU backend, tensor library, autodiff, or
  registry today: GPU training executes in generated PyTorch on
  Kaggle/Colab, never claimed as native Rattle execution.

## Assumptions
- @assumed(review-by: 2027-01-20) Rattle .rt core is not compiled by
  the research-preview toolchain yet.
- Path to native: tensor types with shape contracts, autodiff as
  contract-checked graph rewrite, codegen to PTX/CUDA or SPIR-V with
  deterministic reduction order.
