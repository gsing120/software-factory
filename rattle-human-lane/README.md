# rattle-human-lane

Photoreal Human Factory verification lane of `software-factory`, governed by `contracts/rattle-human.md` and `rattle-human-lane/src/lib.rt`.

- **Total Verdict Core (`human_pack_is_win`)**: Ships a human pack ONLY when geometry (G1), anatomy (G2), rigging & cloth (G3), identity lock & determinism (G4), quantitative visual render proofs including eye catchlights and smooth skin shading (G5), optional reference matching (G6), and offline security + Receipt v2.0 crypto (G7) all hold simultaneously.
- **Zero Third-Party Dependencies**: Runs exclusively on the Python 3.11+ standard library.
- **Receipt v2.0 & `PROOF.md`**: Emits canonical SHA-256 (and optional HMAC-SHA256) receipts verified via constant-time comparison alongside human-readable visual proof cards.
- **Loop Forge Integration & Adversarial Suite**: Emits structured `FailurePacket` diagnostics for automated repair loops and ships a 7-case adversarial broken-human test suite enforcing 100% defect catch rate and 0% false positive rate.
