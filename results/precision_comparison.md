# Paired precision comparison: Step 8 vs Step 9

This report compares the Step 8 labelled sample (`results/precision_review.csv`) with the Step 9 labelled sample (`results/precision_review_v2.csv`). The comparison set is the union of the two 100-edge samples, keyed by `(subject, relation, object, source_file)` and recorded in `results/paired_edges.csv`.

## Input sheets

| sheet | edges | yes | partial | no | strict precision | lenient precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 8 baseline (`results/precision_review.csv`) | 100 | 85 | 12 | 3 | 85.0% (85/100) | 97.0% (97/100) |
| Step 9 sample (`results/precision_review_v2.csv`) | 100 | 87 | 10 | 3 | 87.0% (87/100) | 97.0% (97/100) |

The two 100-edge samples were drawn from different graphs (824 edges before the Step 9 re-extraction, 1,024 edges after it) and only 8 edges are shared, so the raw 85.0% vs 87.0% figures are not a paired before/after comparison.

## Paired edge groups

| group | edges |
| --- | ---: |
| Shared by both sheets | 8 |
| Old only, still present in current graph/extraction output | 58 |
| New only | 92 |
| Removed (old only, no longer present in current graph/extraction output) | 34 |
| **Total union** | **192** |

Old-only edges total 92: 58 retained plus 34 removed.

Both input sheets were already fully labelled, so no previously unlabelled in-graph edge needed a new label. Old-only retained edges keep their Step 8 labels, new-only edges keep their Step 9 labels, and no existing label was changed (`relabel_note` is empty for every row).

One retained old-only edge needs a note on key matching: `Robert H. Dennard — developed → Dynamic random-access memory` (`moores_law.txt`) is present in the current extraction output and in the current graph under the canonical object `dynamic random-access memory`. It matches by `entity_key` but not by exact string because of capitalization, so it is retained rather than marked `removed`. If exact string keys alone were used for graph membership, this edge would appear in a 35-edge exact-key removed count and the old extraction would have 65 rather than 66 present edges; the shared comparison is unaffected.

## Paired precision over edges present in the current graph

Edges marked `removed` are excluded. For each extraction, precision is computed over the edges present in that extraction's sheet and still present in the current graph/extraction output; an edge found only in the other extraction is treated as not present, not as wrong.

| extraction | present edges counted | yes | partial | no | strict precision | lenient precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old (Step 8) | 66 | 60 | 6 | 0 | 90.9% (60/66) | 100.0% (66/66) |
| New (Step 9) | 100 | 87 | 10 | 3 | 87.0% (87/100) | 97.0% (97/100) |

The old and new denominators cover different edge sets (66 vs 100 edges; 8 shared), so these overall paired figures should not be read as a like-for-like improvement either.

## Shared-edge comparison (like-for-like subset)

There are **8** edges present in both sheets. Labels changed on **0** of them: 0 upgraded, 0 downgraded, 8 unchanged, with no transitions.

| shared subset | yes | partial | no | strict precision | lenient precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old labels (8 edges) | 7 | 1 | 0 | 87.5% (7/8) | 100.0% (8/8) |
| New labels (8 edges) | 7 | 1 | 0 | 87.5% (7/8) | 100.0% (8/8) |

The only partial edge on the shared subset is `General Court — part_of → European Court of Justice` (`intel.txt`); the other seven shared edges are labelled `yes`. The single shared edge whose evidence text changed, `Advanced Micro Devices, Inc. — competes_with → Intel`, remains `yes` in both sheets.

## Conclusion

On the like-for-like shared subset there is **no improvement** in strict or lenient precision after the Step 9 re-extraction: precision is identical at 87.5% strict and 100.0% lenient, with zero label changes. The paired comparison therefore does not show that the direction rules improved precision. The raw, non-paired 87.0% vs 85.0% sample figures should not be cited as evidence that the direction rules helped.

## Model difference between the two extraction runs

The Step 9 rebuild did not use the same model for every rebuilt file. The seven files rebuilt in Step 9 used:

| rebuilt file | Step 9 model |
| --- | --- |
| `advanced_micro_devices.txt` | `gemini-3.5-flash-lite` |
| `intel.txt` | `gemini-3.5-flash-lite` |
| `nvidia.txt` | `gemini-3.1-flash-lite` |
| `samsung_electronics.txt` | `gemini-3.1-flash-lite` |
| `silicon_valley.txt` | `gemini-3.5-flash-lite` |
| `texas_instruments.txt` | `gemini-3.5-flash-lite` |
| `tsmc.txt` | `gemini-3.5-flash-lite` |

The previous full-corpus run used `gemini-3.5-flash-lite` for these files. `nvidia.txt` and `samsung_electronics.txt` were rebuilt with `gemini-3.1-flash-lite` after the free-tier quota for `gemini-3.5-flash-lite` was exhausted.

## Reproduce

```bash
python -m src.precision_sample --score-paired
python -m src.precision_sample --score --path results/precision_review.csv
python -m src.precision_sample --score --path results/precision_review_v2.csv
```
