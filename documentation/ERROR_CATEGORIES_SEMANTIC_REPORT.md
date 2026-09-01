# Gold vs Predicted — Exact vs Semantic Matching

Exact match uses canonicalized string equality (case/underscore). **Semantic** match additionally pairs remaining same-kind facts via label similarity (token overlap, edit ratio, acronyms like `SSN`↔`social_security_number`), entity alignment, and cardinality normalization (`one`↔`1`, `many`↔`N`). Thresholds: `{'entity': 0.55, 'attribute': 0.5, 'key': 0.5, 'relationship': 0.5, 'isa': 0.55, 'weak': 0.55, 'weak_relationship': 0.5, 'attribute_role': 0.5, 'default': 0.55}`.

Artifacts: `Experiments/eval_methods/mining/gold_pred_semantic_comparison.json`, `Experiments/eval_methods/mining/gold_pred_errors_semantic.txt`, `Reports/dumps/gold_pred_errors_semantic.txt`.

## Headline comparison

| Condition | n | Exact F1 (micro) | Semantic F1 | Δ F1 | Soft matches | Errors removed | Error ↓ |
|-----------|--:|-----------------:|------------:|-----:|-------------:|---------------:|--------:|
| free_148 | 148 | 0.440 | **0.661** | +0.221 | 1311 | 2622 | 39.5% |
| gemini_326 | 326 | 0.406 | **0.665** | +0.259 | 4200 | 8400 | 43.6% |
| qwen_326 | 324 | 0.411 | **0.655** | +0.244 | 3783 | 7566 | 41.5% |
| gpt_326 | 323 | 0.407 | **0.679** | +0.272 | 4388 | 8776 | 45.8% |

## free_148

n=**148**. Exact micro P/R/F1 = 0.407 / 0.479 / **0.440**. Semantic = 0.612 / 0.719 / **0.661** (+0.221). Macro-mean F1 exact→sem: 0.469→0.663.

Soft recoveries: **1311** (by kind: `{'attribute': 559, 'cardinality': 444, 'relationship': 115, 'key': 74, 'entity': 72, 'isa': 24, 'attribute_role': 14, 'weak': 7, 'weak_relationship': 2}`).

### Soft match reasons

| Reason | Count |
|--------|------:|
| `attribute_label` | 559 |
| `cardinality_value` | 444 |
| `relationship` | 115 |
| `key_label` | 74 |
| `entity_label` | 72 |
| `isa` | 24 |
| `attribute_role` | 14 |
| `weak` | 7 |
| `weak_relationship` | 2 |

### Top remaining error categories (after semantic)

| Rank | Category | Share |
|-----:|----------|------:|
| 1 | `extra_participation` | 21.0% |
| 2 | `extra_cardinality` | 14.9% |
| 3 | `missing_cardinality` | 13.9% |
| 4 | `missing_attribute` | 11.6% |
| 5 | `extra_key` | 7.3% |
| 6 | `extra_attribute` | 6.7% |
| 7 | `missing_relationship` | 6.1% |
| 8 | `extra_relationship` | 5.8% |
| 9 | `missing_key` | 2.0% |
| 10 | `extra_entity` | 1.9% |

### Exact vs semantic missing/extra by kind

| Kind | Exact miss | Exact extra | Sem miss | Sem extra | Soft recovered |
|------|-----------:|------------:|---------:|----------:|---------------:|
| `entity` | 124 | 147 | 52 | 75 | 72 |
| `attribute` | 1026 | 828 | 467 | 269 | 559 |
| `key` | 156 | 367 | 82 | 293 | 74 |
| `relationship` | 359 | 348 | 244 | 233 | 115 |
| `cardinality` | 1003 | 1042 | 559 | 598 | 444 |
| `participation` | 0 | 845 | 0 | 845 | 0 |
| `isa` | 62 | 97 | 38 | 73 | 24 |
| `isa_disjoint` | 0 | 38 | 0 | 38 | 0 |
| `isa_total` | 0 | 38 | 0 | 38 | 0 |
| `weak` | 17 | 8 | 10 | 1 | 7 |
| `weak_relationship` | 30 | 6 | 28 | 4 | 2 |
| `attribute_role` | 68 | 36 | 54 | 22 | 14 |

### Example semantic recoveries

- `books-elmasri_1: attribute: Interview.Dept_date  ↔  attribute: Interview.date  (score=0.9025, attribute_label)`
- `books-elmasri_1: attribute: Company.Cname  ↔  attribute: Company.company_name  (score=0.8375, attribute_label)`
- `books-elmasri_1: key: Interview.Dept_date  ↔  key: Interview.date  (score=0.9025, key_label)`
- `books-elmasri_1: key: Company.Cname  ↔  key: Company.company_name  (score=0.8375, key_label)`
- `books-elmasri_10: cardinality: Lead_Role / Actor = two  ↔  cardinality: Lead_Role / Actor = 2  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Produces / Producer = many  ↔  cardinality: Produces / Producer = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Directs / Director = one  ↔  cardinality: Directs / Director = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Also_A_Director / Actor = one  ↔  cardinality: Also_A_Director / Actor = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Actor_Producer / Producer = one  ↔  cardinality: Actor_Producer / Producer = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Directs / Movie = many  ↔  cardinality: Directs / Movie = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Lead_Role / Movie = many  ↔  cardinality: Lead_Role / Movie = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Produces / Movie = many  ↔  cardinality: Produces / Movie = N  (score=1.0, cardinality_value)`

## gemini_326

n=**326**. Exact micro P/R/F1 = 0.435 / 0.380 / **0.406**. Semantic = 0.713 / 0.623 / **0.665** (+0.259). Macro-mean F1 exact→sem: 0.446→0.678.

Soft recoveries: **4200** (by kind: `{'attribute': 1689, 'cardinality': 1209, 'relationship': 595, 'key': 242, 'entity': 225, 'participation': 197, 'isa': 28, 'attribute_role': 7, 'weak': 6, 'weak_relationship': 2}`).

### Soft match reasons

| Reason | Count |
|--------|------:|
| `attribute_label` | 1689 |
| `cardinality_value` | 1209 |
| `relationship` | 595 |
| `key_label` | 242 |
| `entity_label` | 225 |
| `participation_value` | 197 |
| `isa` | 28 |
| `attribute_role` | 7 |
| `weak` | 6 |
| `weak_relationship` | 2 |

### Top remaining error categories (after semantic)

| Rank | Category | Share |
|-----:|----------|------:|
| 1 | `missing_attribute` | 22.4% |
| 2 | `missing_participation` | 14.5% |
| 3 | `missing_cardinality` | 12.6% |
| 4 | `extra_participation` | 11.1% |
| 5 | `extra_cardinality` | 8.9% |
| 6 | `extra_relationship` | 5.8% |
| 7 | `missing_relationship` | 5.3% |
| 8 | `extra_key` | 5.1% |
| 9 | `extra_attribute` | 3.8% |
| 10 | `missing_key` | 2.5% |

### Exact vs semantic missing/extra by kind

| Kind | Exact miss | Exact extra | Sem miss | Sem extra | Soft recovered |
|------|-----------:|------------:|---------:|----------:|---------------:|
| `entity` | 422 | 475 | 197 | 250 | 225 |
| `attribute` | 4120 | 2099 | 2431 | 410 | 1689 |
| `key` | 509 | 791 | 267 | 549 | 242 |
| `relationship` | 1173 | 1225 | 578 | 630 | 595 |
| `cardinality` | 2579 | 2174 | 1370 | 965 | 1209 |
| `participation` | 1776 | 1408 | 1579 | 1211 | 197 |
| `isa` | 54 | 160 | 26 | 132 | 28 |
| `isa_disjoint` | 0 | 7 | 0 | 7 | 0 |
| `isa_total` | 0 | 10 | 0 | 10 | 0 |
| `weak` | 14 | 75 | 8 | 69 | 6 |
| `weak_relationship` | 17 | 80 | 15 | 78 | 2 |
| `attribute_role` | 58 | 43 | 51 | 36 | 7 |

### Example semantic recoveries

- `books-elmasri_1: attribute: Interview.Dept_date  ↔  attribute: Interview.date  (score=0.9025, attribute_label)`
- `books-elmasri_1: attribute: Company.Cname  ↔  attribute: Company.company name  (score=0.8375, attribute_label)`
- `books-elmasri_1: key: Interview.Dept_date  ↔  key: Interview.date  (score=0.9025, key_label)`
- `books-elmasri_1: key: Company.Cname  ↔  key: Company.company name  (score=0.8375, key_label)`
- `books-elmasri_1: relationship: Results_in (Interview — Job_offer)  ↔  relationship: Interview_Result (Interview — Job_offer)  (score=0.775, relationship)`
- `books-elmasri_10: cardinality: Lead_Role / Actor = two  ↔  cardinality: Lead_Role / Actor = 2  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Produces / Producer = many  ↔  cardinality: Produces / Producer = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Directs / Director = one  ↔  cardinality: Directs / Director = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Also_A_Director / Actor = one  ↔  cardinality: Also_A_Director / Actor = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Actor_Producer / Producer = one  ↔  cardinality: Actor_Producer / Producer = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Directs / Movie = many  ↔  cardinality: Directs / Movie = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Lead_Role / Movie = many  ↔  cardinality: Lead_Role / Movie = N  (score=1.0, cardinality_value)`

## qwen_326

n=**324**. Exact micro P/R/F1 = 0.436 / 0.388 / **0.411**. Semantic = 0.695 / 0.620 / **0.655** (+0.244). Macro-mean F1 exact→sem: 0.443→0.660.

Soft recoveries: **3783** (by kind: `{'attribute': 1601, 'cardinality': 1003, 'relationship': 484, 'participation': 221, 'key': 220, 'entity': 210, 'isa': 27, 'attribute_role': 9, 'weak': 6, 'weak_relationship': 2}`).

### Soft match reasons

| Reason | Count |
|--------|------:|
| `attribute_label` | 1601 |
| `cardinality_value` | 1003 |
| `relationship` | 484 |
| `participation_value` | 221 |
| `key_label` | 220 |
| `entity_label` | 210 |
| `isa` | 27 |
| `attribute_role` | 9 |
| `weak` | 6 |
| `weak_relationship` | 2 |

### Top remaining error categories (after semantic)

| Rank | Category | Share |
|-----:|----------|------:|
| 1 | `missing_attribute` | 22.0% |
| 2 | `missing_cardinality` | 13.3% |
| 3 | `missing_participation` | 12.7% |
| 4 | `extra_participation` | 12.4% |
| 5 | `extra_cardinality` | 10.7% |
| 6 | `extra_relationship` | 5.5% |
| 7 | `missing_relationship` | 5.0% |
| 8 | `extra_key` | 4.2% |
| 9 | `extra_attribute` | 3.8% |
| 10 | `missing_key` | 2.5% |

### Exact vs semantic missing/extra by kind

| Kind | Exact miss | Exact extra | Sem miss | Sem extra | Soft recovered |
|------|-----------:|------------:|---------:|----------:|---------------:|
| `entity` | 398 | 436 | 188 | 226 | 210 |
| `attribute` | 3947 | 2002 | 2346 | 401 | 1601 |
| `key` | 492 | 664 | 272 | 444 | 220 |
| `relationship` | 1019 | 1068 | 535 | 584 | 484 |
| `cardinality` | 2421 | 2146 | 1418 | 1143 | 1003 |
| `participation` | 1579 | 1540 | 1358 | 1319 | 221 |
| `isa` | 57 | 153 | 30 | 126 | 27 |
| `isa_disjoint` | 0 | 30 | 0 | 30 | 0 |
| `isa_total` | 0 | 30 | 0 | 30 | 0 |
| `weak` | 14 | 45 | 8 | 39 | 6 |
| `weak_relationship` | 15 | 49 | 13 | 47 | 2 |
| `attribute_role` | 64 | 65 | 55 | 56 | 9 |

### Example semantic recoveries

- `books-elmasri_1: attribute: Interview.Dept_date  ↔  attribute: Interview.date  (score=0.9025, attribute_label)`
- `books-elmasri_1: attribute: Company.Cname  ↔  attribute: Company.company_name  (score=0.8375, attribute_label)`
- `books-elmasri_1: key: Interview.Dept_date  ↔  key: Interview.date  (score=0.9025, key_label)`
- `books-elmasri_1: key: Company.Cname  ↔  key: Company.company_name  (score=0.8375, key_label)`
- `books-elmasri_10: cardinality: Lead_Role / Actor = two  ↔  cardinality: Lead_Role / Actor = 2  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Produces / Producer = many  ↔  cardinality: Produces / Producer = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Also_A_Director / Actor = one  ↔  cardinality: Also_A_Director / Actor = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Actor_Producer / Producer = one  ↔  cardinality: Actor_Producer / Producer = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Lead_Role / Movie = many  ↔  cardinality: Lead_Role / Movie = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Produces / Movie = many  ↔  cardinality: Produces / Movie = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Performs_in / Movie = many  ↔  cardinality: Performs_in / Movie = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Performs_in / Actor = many  ↔  cardinality: Performs_in / Actor = N  (score=1.0, cardinality_value)`

## gpt_326

n=**323**. Exact micro P/R/F1 = 0.434 / 0.383 / **0.407**. Semantic = 0.725 / 0.638 / **0.679** (+0.272). Macro-mean F1 exact→sem: 0.449→0.702.

Soft recoveries: **4388** (by kind: `{'attribute': 1765, 'cardinality': 1244, 'relationship': 613, 'key': 288, 'entity': 234, 'participation': 202, 'isa': 27, 'attribute_role': 8, 'weak': 6, 'weak_relationship': 1}`).

### Soft match reasons

| Reason | Count |
|--------|------:|
| `attribute_label` | 1765 |
| `cardinality_value` | 1244 |
| `relationship` | 613 |
| `key_label` | 288 |
| `entity_label` | 234 |
| `participation_value` | 202 |
| `isa` | 27 |
| `attribute_role` | 8 |
| `weak` | 6 |
| `weak_relationship` | 1 |

### Top remaining error categories (after semantic)

| Rank | Category | Share |
|-----:|----------|------:|
| 1 | `missing_attribute` | 22.7% |
| 2 | `missing_participation` | 14.9% |
| 3 | `missing_cardinality` | 12.6% |
| 4 | `extra_participation` | 9.8% |
| 5 | `extra_cardinality` | 7.5% |
| 6 | `extra_key` | 6.2% |
| 7 | `extra_relationship` | 6.1% |
| 8 | `missing_relationship` | 5.0% |
| 9 | `extra_attribute` | 5.0% |
| 10 | `extra_entity` | 2.8% |

### Exact vs semantic missing/extra by kind

| Kind | Exact miss | Exact extra | Sem miss | Sem extra | Soft recovered |
|------|-----------:|------------:|---------:|----------:|---------------:|
| `entity` | 415 | 522 | 181 | 288 | 234 |
| `attribute` | 4115 | 2279 | 2350 | 514 | 1765 |
| `key` | 495 | 931 | 207 | 643 | 288 |
| `relationship` | 1132 | 1245 | 519 | 632 | 613 |
| `cardinality` | 2551 | 2024 | 1307 | 780 | 1244 |
| `participation` | 1746 | 1219 | 1544 | 1017 | 202 |
| `isa` | 52 | 169 | 25 | 142 | 27 |
| `isa_disjoint` | 0 | 13 | 0 | 13 | 0 |
| `isa_total` | 0 | 11 | 0 | 11 | 0 |
| `weak` | 14 | 29 | 8 | 23 | 6 |
| `weak_relationship` | 19 | 28 | 18 | 27 | 1 |
| `attribute_role` | 59 | 84 | 51 | 76 | 8 |

### Example semantic recoveries

- `books-elmasri_1: attribute: Interview.Dept_date  ↔  attribute: Interview.date  (score=0.9025, attribute_label)`
- `books-elmasri_1: attribute: Company.Cname  ↔  attribute: Company.company_name  (score=0.8375, attribute_label)`
- `books-elmasri_1: key: Interview.Dept_date  ↔  key: Interview.date  (score=0.9025, key_label)`
- `books-elmasri_1: key: Company.Cname  ↔  key: Company.company_name  (score=0.8375, key_label)`
- `books-elmasri_10: cardinality: Lead_Role / Actor = two  ↔  cardinality: Lead_Role / Actor = 2  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Produces / Producer = many  ↔  cardinality: Produces / Producer = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Directs / Director = one  ↔  cardinality: Directs / Director = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Also_A_Director / Actor = one  ↔  cardinality: Also_A_Director / Actor = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Actor_Producer / Producer = one  ↔  cardinality: Actor_Producer / Producer = 1  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Directs / Movie = many  ↔  cardinality: Directs / Movie = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Lead_Role / Movie = many  ↔  cardinality: Lead_Role / Movie = N  (score=1.0, cardinality_value)`
- `books-elmasri_10: cardinality: Produces / Movie = many  ↔  cardinality: Produces / Movie = N  (score=1.0, cardinality_value)`

## Reading

Semantic matching recovers many rename-style diffs (+4200 soft pairs on gemini_326; micro F1 0.406→0.665, error facts ↓44%). Remaining errors are mostly true omissions/hallucinations (attributes and constraints without a near-name counterpart), not spelling variants. Soft recoveries concentrate in `{'attribute': 1689, 'cardinality': 1209, 'relationship': 595, 'key': 242, 'entity': 225, 'participation': 197, 'isa': 28, 'attribute_role': 7, 'weak': 6, 'weak_relationship': 2}`.

---

## Related

- Exact error categories: [`ERROR_CATEGORIES_REPORT.md`](ERROR_CATEGORIES_REPORT.md)
- Main paper §5.14–§5.15: [`EVAL_METHODS_REPORT.md`](EVAL_METHODS_REPORT.md)
- Q2 verify-then-refine half-pilot: [`Q2_VERIFY_REFINE_REPORT.md`](Q2_VERIFY_REFINE_REPORT.md)
- Status board: [`FOLLOWUP_STATUS.md`](FOLLOWUP_STATUS.md)
