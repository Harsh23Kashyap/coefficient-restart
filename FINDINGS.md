# Restarting quantized NMF coefficients

## What actually ran

A fixed, hash-selected subset of UCI Optical Recognition of Handwritten Digits: 512 training and 128 test images, preserving its writer-separated source partitions. Three rank-six dictionaries, three coefficient-persistence settings, four solvers and120updates per solver:1,152cases,4,608traces,557,568saved states. This measures fixed-dictionary reconstruction, not digit recognition or joint-NMF optimality. The source face/text experiments are not reproduced.

On768 quantized cases, a single projected-gradient step followed by119multiplicative steps reduces mean normalized excess squared error versus an epsilon refill followed by 120multiplicative steps by 2.806590397e-5. It wins 338 cases, loses 102 and ties 328 at the frozen 1e-8 tolerance. That is a small finite-sample mean change, with real individual regressions.

**The stronger standard control wins the practical comparison:** 120 projected-gradient steps reach the independently enumerated fixed-dictionary reference within 1e-8 normalized error on all 1,152 cases. Primary quantized mean excess errors: epsilon+MU 4.827437088e-5; one-PG+MU 2.020846691e-5; continuous PG 1.081825016e-15. No claim that our one-step variant is the best solver. The useful application is exposing whether a saved sparse state can resume, and choosing the strong existing method when needed.

Unmodified MU preserves zeros introduced by quantization; some are appropriate optima, others prevent recovery. The one-step method also changes unquantized controls, so its gain cannot be attributed solely to rescuing zeros. Each arm uses 120 dense Gram-matrix/coefficient products; that is not a wall-time, total-FLOP or energy equivalence claim. Epsilon initialization is an explicit intervention with an initial loss change that remains recoverable from the saved quantized state.

## Independent checks and fresh run

All 384 image/dictionary reference solutions independently checked through original-space least squares over 64 active supports, separate from the runner's Gram solve. All 4,608 loss traces recomputed from pixels, monotonicity and nonnegativity checked. Reference maximum SSE difference 2.665e-15; trace difference 0. All 8 sealed inputs unchanged. Fresh scientific arrays have maximum difference 0for every array; summary/check files byte-identical. Wall times are descriptive and excluded from reproduction comparisons.

## Boundaries

Standard optimization components, not a novel NMF algorithm. No author source implementation, faces, encyclopedia data, full paper replication, classification accuracy or user study. One rank, two quantization levels, three seeds and 128 test images limit generality. No parameter tuning after outcomes. Per-writer IDs are unavailable, so no population intervals are manufactured. ContinuousPG is the strongest observed control and must remain prominent on the website.

Dataset: E. Alpaydin and C. Kaynak, UCI 1998, DOI10.24432/C50P49, CC BY4.0. Website images are source test pixels or explicitly labeled modified reconstructions.
