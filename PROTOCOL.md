# Prospective protocol — NMF restart after coefficient quantization

Freeze inputs, runner and independent checker before evaluating. Fixed input subset:512training/128test UCI opticaldigits rows selected by SHA256 in build_inputs.py, preserving the original train/test partition. No model outputs used in selection. Three training seeds11,29,47; rank6; float64; pixels divided by16. Labels are display metadata only.

Train positive W(64×6),H(6×512) from uniform[.1,1] using120alternating Euclidean multiplicative sweeps, H then W. Denominators clipped below1e-12; after each W update normalize its columns to unit L2 norm and compensate H to preserve WH. Dictionary then fixed. On test images run40positive-start multiplicative inference updates from all-one coefficients. Quantization levels: unquantized control,3and15equal steps over each image's own maximum coefficient; floor(x+0.5) rounding. This simulates coefficient persistence, not actual packed-byte storage.

Four arms,120Gram-matrix×coefficient updates each from the same quantized state:
1.MU: unmodified multiplicative continuation.
2.Epsilon+MU: replace exact zeros once by1e-4×per-image maximum (floor1e-12), then120MU updates.
3.One-PG+MU candidate: one projected-gradient step with step1/largest-eigenvalue(WᵀW), then119MU updates.
4.PG control:120projected-gradient steps at the same spectral step. This is a stronger standard control, not a newly invented method.

All arms reuse WᵀV and WᵀW. OneGram×H product per step. Counts equate these dense products, not FLOPs, wall time or hardware energy. Report wall time separately as descriptive implementation measurement only. No parameter tuning after results.

Reference: enumerate all64active supports for rank6; solve each positive-support unconstrained least-squares problem, retain primal/dual feasible solutions, choose lowest SSE. Independent checker uses original-space least squares, not Gram solves, to validate all384reference image/dictionary pairs plus KKT and every saved arm trace. Casecount3seeds×3quantizations×128images=1152, four arms=4608traces,121states each. Save coefficient states and per-image squared residual each step.

Primary: per-case normalized excess SSE over the reference, divided by image squared norm; compare candidate versus epsilon+MU on the768quantized cases. Report mean paired decrease, wins/ties/losses(tolerance1e-8 normalized loss), each seed/quantization subgroup and continuousPG control. This is the fixed finite sample, no population CI or classification claim. Also report locked zero counts and final KKT residuals. Unquantized controls retained. Initial quantized zero is not necessarily a defect; some belong at the optimum.

Gate: nonnegative finite factors; dictionary no test-pixel use during training; objective traces non-increasing after the post-quantization start, except epsilon initial refill is an explicit intervention and its initial loss change must be retained. Candidate firstPG step must not increase SSE beyond1e-9. Original-space independent full traces and all oracle objectives must agree within1e-8 absolute+relative. First outputs preserved before fresh run; compare scientific arrays with1e-10 tolerance, descriptive times excluded. No rerun/tuning based on unfavorable findings.
