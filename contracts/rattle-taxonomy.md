# Contract: rattle-taxonomy visual technique taxonomy

## Requires
- effects: none
- Image records with metadata, palette hex colours, and composition features supplied by the caller; no image files, network, or ML models are required.
- Technique identifiers must come from the seed knowledge base; unknown identifiers are rejected.

## Ensures
- The technique graph connects every technique to its domain, operation, and effects, with synergy and conflict edges; no technique is an orphan.
- Classification is deterministic and every technique hit carries evidence from metadata cues, palette analysis, composition features, or explicit assertion.
- Images connect only through shared techniques, scored by weighted Jaccard or cosine, and every connection explains which techniques link the pair.
- The recommender ranks by operation, desired effects, goal cues, and synergy with already-chosen techniques, penalises conflicts, and separates two or three standout moves from supporting options.
- Indexed search and indexed connection produce output identical to the naive linear-scan and all-pairs paths before any speedup is reported.
- The verdict core is specified in Rattle (rattle-taxonomy/src/lib.rt) and mirrored by the harness.

## Failure modes
- Unknown technique, operation, style, or palette colour: reject with ValueError or KeyError before scoring.
- A corpus where an image classifies to nothing, hits carry no evidence, no images connect, or a KB technique is orphaned: verdict rejected.

## Assumptions
- Heuristics over caller-supplied features stand in for learned vision; completeness_inventory enumerates the gaps honestly.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
