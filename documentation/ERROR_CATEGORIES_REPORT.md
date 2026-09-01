# Gold vs Predicted — Error Category Report

Compares gold EER graphs to model `pipeline.json` canonical predictions using the shared fact vocabulary (`entity`, `attribute`, `relationship`, `cardinality`, `isa`, …). **Missing** = in gold not pred (recall). **Extra** = in pred not gold (precision / hallucination).

Artifact: `Experiments/eval_methods/mining/gold_pred_error_categories.json`

## free_148

n_ok=**148** (skip=0). Missing rate vs gold facts: **52.1%**; extra rate vs pred facts: **59.3%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `extra_cardinality` | 15.7% | 1042 |
| 2 | `missing_attribute` | 15.4% | 1026 |
| 3 | `missing_cardinality` | 15.1% | 1003 |
| 4 | `extra_participation` | 12.7% | 845 |
| 5 | `extra_attribute` | 12.5% | 828 |
| 6 | `extra_key` | 5.5% | 367 |
| 7 | `missing_relationship` | 5.4% | 359 |
| 8 | `extra_relationship` | 5.2% | 348 |
| 9 | `missing_key` | 2.4% | 156 |
| 10 | `extra_entity` | 2.2% | 147 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `cardinality` | 1003 | 1042 |
| `attribute` | 1026 | 828 |
| `participation` | 0 | 845 |
| `relationship` | 359 | 348 |
| `key` | 156 | 367 |
| `entity` | 124 | 147 |
| `isa` | 62 | 97 |
| `attribute_role` | 68 | 36 |
| `isa_disjoint` | 0 | 38 |
| `isa_total` | 0 | 38 |
| `weak_relationship` | 30 | 6 |
| `weak` | 17 | 8 |

### Mean errors per record

- Missing facts: **19.22**; extras: **25.68**  
- Entity miss/extra: 0.84 / 0.99  
- Relationship miss/extra: 2.43 / 2.35  
- Cardinality missing: 6.78; ISA missing: 0.42

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `missing_cardinality` | 56 |
| `missing_attribute` | 37 |
| `extra_cardinality` | 12 |
| `extra_attribute` | 11 |
| `extra_key` | 5 |
| `missing_relationship` | 5 |
| `extra_participation` | 5 |
| `extra_isa` | 5 |

## gemini_326

n_ok=**326** (skip=1). Missing rate vs gold facts: **62.0%**; extra rate vs pred facts: **56.5%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `missing_attribute` | 21.4% | 4120 |
| 2 | `missing_cardinality` | 13.4% | 2579 |
| 3 | `extra_cardinality` | 11.3% | 2174 |
| 4 | `extra_attribute` | 10.9% | 2099 |
| 5 | `missing_participation` | 9.2% | 1776 |
| 6 | `extra_participation` | 7.3% | 1408 |
| 7 | `extra_relationship` | 6.4% | 1225 |
| 8 | `missing_relationship` | 6.1% | 1173 |
| 9 | `extra_key` | 4.1% | 791 |
| 10 | `missing_key` | 2.6% | 509 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `attribute` | 4120 | 2099 |
| `cardinality` | 2579 | 2174 |
| `participation` | 1776 | 1408 |
| `relationship` | 1173 | 1225 |
| `key` | 509 | 791 |
| `entity` | 422 | 475 |
| `isa` | 54 | 160 |
| `attribute_role` | 58 | 43 |
| `weak_relationship` | 17 | 80 |
| `weak` | 14 | 75 |
| `isa_total` | 0 | 10 |
| `isa_disjoint` | 0 | 7 |

### Mean errors per record

- Missing facts: **32.89**; extras: **26.22**  
- Entity miss/extra: 1.29 / 1.46  
- Relationship miss/extra: 3.6 / 3.76  
- Cardinality missing: 7.91; ISA missing: 0.17

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `missing_attribute` | 143 |
| `missing_cardinality` | 63 |
| `extra_cardinality` | 41 |
| `missing_participation` | 32 |
| `extra_attribute` | 13 |
| `extra_relationship` | 8 |
| `extra_key` | 6 |
| `extra_participation` | 6 |

## qwen_326

n_ok=**324** (skip=3). Missing rate vs gold facts: **61.2%**; extra rate vs pred facts: **56.4%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `missing_attribute` | 21.6% | 3947 |
| 2 | `missing_cardinality` | 13.3% | 2421 |
| 3 | `extra_cardinality` | 11.8% | 2146 |
| 4 | `extra_attribute` | 11.0% | 2002 |
| 5 | `missing_participation` | 8.7% | 1579 |
| 6 | `extra_participation` | 8.5% | 1540 |
| 7 | `extra_relationship` | 5.9% | 1068 |
| 8 | `missing_relationship` | 5.6% | 1019 |
| 9 | `extra_key` | 3.6% | 664 |
| 10 | `missing_key` | 2.7% | 492 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `attribute` | 3947 | 2002 |
| `cardinality` | 2421 | 2146 |
| `participation` | 1579 | 1540 |
| `relationship` | 1019 | 1068 |
| `key` | 492 | 664 |
| `entity` | 398 | 436 |
| `isa` | 57 | 153 |
| `attribute_role` | 64 | 65 |
| `weak_relationship` | 15 | 49 |
| `weak` | 14 | 45 |
| `isa_disjoint` | 0 | 30 |
| `isa_total` | 0 | 30 |

### Mean errors per record

- Missing facts: **30.88**; extras: **25.4**  
- Entity miss/extra: 1.23 / 1.35  
- Relationship miss/extra: 3.15 / 3.3  
- Cardinality missing: 7.47; ISA missing: 0.18

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `missing_attribute` | 142 |
| `missing_cardinality` | 64 |
| `extra_cardinality` | 38 |
| `missing_participation` | 34 |
| `extra_attribute` | 13 |
| `extra_participation` | 7 |
| `extra_relationship` | 5 |
| `extra_key` | 4 |

## gpt_326

n_ok=**323** (skip=4). Missing rate vs gold facts: **61.7%**; extra rate vs pred facts: **56.6%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `missing_attribute` | 21.5% | 4115 |
| 2 | `missing_cardinality` | 13.3% | 2551 |
| 3 | `extra_attribute` | 11.9% | 2279 |
| 4 | `extra_cardinality` | 10.6% | 2024 |
| 5 | `missing_participation` | 9.1% | 1746 |
| 6 | `extra_relationship` | 6.5% | 1245 |
| 7 | `extra_participation` | 6.4% | 1219 |
| 8 | `missing_relationship` | 5.9% | 1132 |
| 9 | `extra_key` | 4.9% | 931 |
| 10 | `extra_entity` | 2.7% | 522 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `attribute` | 4115 | 2279 |
| `cardinality` | 2551 | 2024 |
| `participation` | 1746 | 1219 |
| `relationship` | 1132 | 1245 |
| `key` | 495 | 931 |
| `entity` | 415 | 522 |
| `isa` | 52 | 169 |
| `attribute_role` | 59 | 84 |
| `weak_relationship` | 19 | 28 |
| `weak` | 14 | 29 |
| `isa_disjoint` | 0 | 13 |
| `isa_total` | 0 | 11 |

### Mean errors per record

- Missing facts: **32.81**; extras: **26.48**  
- Entity miss/extra: 1.28 / 1.62  
- Relationship miss/extra: 3.5 / 3.85  
- Cardinality missing: 7.9; ISA missing: 0.16

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `missing_attribute` | 133 |
| `missing_cardinality` | 72 |
| `extra_cardinality` | 36 |
| `missing_participation` | 31 |
| `extra_attribute` | 18 |
| `extra_key` | 7 |
| `extra_relationship` | 6 |
| `extra_isa` | 4 |

## cs54_free

n_ok=**54** (skip=0). Missing rate vs gold facts: **45.9%**; extra rate vs pred facts: **62.6%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `extra_attribute` | 21.3% | 467 |
| 2 | `extra_cardinality` | 18.2% | 399 |
| 3 | `missing_attribute` | 11.4% | 250 |
| 4 | `extra_relationship` | 10.0% | 219 |
| 5 | `missing_relationship` | 8.1% | 176 |
| 6 | `missing_key` | 6.4% | 140 |
| 7 | `extra_key` | 5.4% | 118 |
| 8 | `missing_cardinality` | 4.6% | 101 |
| 9 | `extra_entity` | 4.6% | 100 |
| 10 | `extra_participation` | 4.2% | 91 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `attribute` | 250 | 467 |
| `cardinality` | 101 | 399 |
| `relationship` | 176 | 219 |
| `key` | 140 | 118 |
| `entity` | 28 | 100 |
| `participation` | 0 | 91 |
| `isa` | 0 | 43 |
| `weak` | 40 | 2 |
| `attribute_role` | 0 | 8 |
| `isa_disjoint` | 0 | 2 |
| `isa_total` | 0 | 2 |
| `weak_relationship` | 0 | 1 |

### Mean errors per record

- Missing facts: **13.61**; extras: **26.89**  
- Entity miss/extra: 0.52 / 1.85  
- Relationship miss/extra: 3.26 / 4.06  
- Cardinality missing: 1.87; ISA missing: 0.0

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `extra_attribute` | 21 |
| `extra_cardinality` | 14 |
| `missing_attribute` | 10 |
| `missing_cardinality` | 4 |
| `missing_relationship` | 4 |
| `missing_key` | 1 |

## cs54_llama

n_ok=**54** (skip=0). Missing rate vs gold facts: **51.9%**; extra rate vs pred facts: **74.0%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `extra_attribute` | 19.8% | 599 |
| 2 | `extra_participation` | 16.2% | 491 |
| 3 | `extra_cardinality` | 15.9% | 482 |
| 4 | `missing_attribute` | 9.5% | 288 |
| 5 | `extra_relationship` | 8.5% | 257 |
| 6 | `missing_relationship` | 6.6% | 199 |
| 7 | `extra_key` | 5.5% | 168 |
| 8 | `missing_key` | 4.8% | 145 |
| 9 | `extra_entity` | 4.2% | 127 |
| 10 | `missing_cardinality` | 3.6% | 110 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `attribute` | 288 | 599 |
| `cardinality` | 110 | 482 |
| `participation` | 0 | 491 |
| `relationship` | 199 | 257 |
| `key` | 145 | 168 |
| `entity` | 44 | 127 |
| `weak` | 45 | 14 |
| `isa` | 0 | 20 |
| `isa_disjoint` | 0 | 17 |
| `isa_total` | 0 | 17 |
| `attribute_role` | 0 | 6 |

### Mean errors per record

- Missing facts: **15.39**; extras: **40.7**  
- Entity miss/extra: 0.81 / 2.35  
- Relationship miss/extra: 3.69 / 4.76  
- Cardinality missing: 2.04; ISA missing: 0.0

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `extra_attribute` | 30 |
| `extra_cardinality` | 12 |
| `missing_attribute` | 6 |
| `missing_cardinality` | 3 |
| `extra_participation` | 2 |
| `missing_key` | 1 |

## cs54_gemini

n_ok=**54** (skip=0). Missing rate vs gold facts: **46.1%**; extra rate vs pred facts: **67.4%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `extra_cardinality` | 18.2% | 460 |
| 2 | `extra_attribute` | 18.2% | 460 |
| 3 | `extra_participation` | 12.4% | 314 |
| 4 | `missing_attribute` | 10.1% | 254 |
| 5 | `extra_relationship` | 9.4% | 238 |
| 6 | `missing_relationship` | 7.1% | 180 |
| 7 | `missing_key` | 5.8% | 146 |
| 8 | `extra_entity` | 4.4% | 112 |
| 9 | `extra_key` | 4.2% | 105 |
| 10 | `missing_cardinality` | 3.6% | 92 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `attribute` | 254 | 460 |
| `cardinality` | 92 | 460 |
| `relationship` | 180 | 238 |
| `participation` | 0 | 314 |
| `key` | 146 | 105 |
| `entity` | 37 | 112 |
| `isa` | 0 | 51 |
| `weak` | 30 | 7 |
| `weak_relationship` | 0 | 23 |
| `attribute_role` | 0 | 10 |
| `isa_total` | 0 | 3 |
| `isa_disjoint` | 0 | 2 |

### Mean errors per record

- Missing facts: **13.69**; extras: **33.06**  
- Entity miss/extra: 0.69 / 2.07  
- Relationship miss/extra: 3.33 / 4.41  
- Cardinality missing: 1.7; ISA missing: 0.0

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `extra_attribute` | 18 |
| `extra_cardinality` | 17 |
| `missing_attribute` | 9 |
| `missing_cardinality` | 4 |
| `extra_participation` | 2 |
| `missing_key` | 2 |
| `missing_relationship` | 1 |
| `extra_relationship` | 1 |

## cs54_qwen

n_ok=**54** (skip=0). Missing rate vs gold facts: **46.4%**; extra rate vs pred facts: **70.2%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `extra_cardinality` | 20.2% | 564 |
| 2 | `extra_attribute` | 18.4% | 513 |
| 3 | `extra_participation` | 13.3% | 372 |
| 4 | `missing_attribute` | 9.6% | 267 |
| 5 | `extra_relationship` | 9.2% | 257 |
| 6 | `missing_relationship` | 5.9% | 166 |
| 7 | `missing_key` | 5.6% | 155 |
| 8 | `extra_key` | 4.3% | 121 |
| 9 | `extra_entity` | 4.0% | 111 |
| 10 | `missing_cardinality` | 3.4% | 95 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `attribute` | 267 | 513 |
| `cardinality` | 95 | 564 |
| `relationship` | 166 | 257 |
| `participation` | 0 | 372 |
| `key` | 155 | 121 |
| `entity` | 30 | 111 |
| `isa` | 0 | 44 |
| `weak` | 30 | 11 |
| `weak_relationship` | 0 | 17 |
| `isa_disjoint` | 0 | 12 |
| `attribute_role` | 0 | 12 |
| `isa_total` | 0 | 11 |

### Mean errors per record

- Missing facts: **13.76**; extras: **37.87**  
- Entity miss/extra: 0.56 / 2.06  
- Relationship miss/extra: 3.07 / 4.76  
- Cardinality missing: 1.76; ISA missing: 0.0

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `extra_cardinality` | 20 |
| `extra_attribute` | 18 |
| `missing_attribute` | 7 |
| `missing_cardinality` | 4 |
| `extra_participation` | 3 |
| `extra_relationship` | 1 |
| `missing_key` | 1 |

## cs54_gpt

n_ok=**54** (skip=0). Missing rate vs gold facts: **45.6%**; extra rate vs pred facts: **65.4%**.

### Top error categories (% of all mismatched facts)

| Rank | Category | Share | Count |
|-----:|----------|------:|------:|
| 1 | `extra_attribute` | 20.6% | 495 |
| 2 | `extra_cardinality` | 14.5% | 347 |
| 3 | `extra_relationship` | 11.2% | 268 |
| 4 | `missing_attribute` | 10.8% | 259 |
| 5 | `extra_participation` | 8.9% | 213 |
| 6 | `missing_relationship` | 7.3% | 175 |
| 7 | `missing_key` | 6.0% | 145 |
| 8 | `extra_entity` | 5.3% | 128 |
| 9 | `extra_key` | 4.8% | 114 |
| 10 | `missing_cardinality` | 3.5% | 84 |

### Missing vs extra by kind (counts)

| Kind | Missing (gold only) | Extra (pred only) |
|------|--------------------:|------------------:|
| `attribute` | 259 | 495 |
| `relationship` | 175 | 268 |
| `cardinality` | 84 | 347 |
| `key` | 145 | 114 |
| `participation` | 0 | 213 |
| `entity` | 29 | 128 |
| `isa` | 0 | 46 |
| `weak` | 38 | 7 |
| `attribute_role` | 0 | 23 |
| `weak_relationship` | 0 | 15 |
| `isa_disjoint` | 0 | 6 |
| `isa_total` | 0 | 5 |

### Mean errors per record

- Missing facts: **13.52**; extras: **30.87**  
- Entity miss/extra: 0.54 / 2.37  
- Relationship miss/extra: 3.24 / 4.96  
- Cardinality missing: 1.56; ISA missing: 0.0

### Dominant category per record (mode)

| Category | # records |
|----------|----------:|
| `extra_attribute` | 20 |
| `missing_attribute` | 8 |
| `extra_cardinality` | 8 |
| `extra_participation` | 6 |
| `missing_relationship` | 5 |
| `missing_key` | 3 |
| `extra_relationship` | 2 |
| `missing_cardinality` | 2 |

## Cross-model comparison (error mix)

| Condition | n | Miss rate | Extra rate | #1 category | #2 | #3 |
|-----------|--:|----------:|-----------:|-------------|----|----|
| free_148 | 148 | 52.1% | 59.3% | extra_cardinality (16%) | missing_attribute (15%) | missing_cardinality (15%) |
| gemini_326 | 326 | 62.0% | 56.5% | missing_attribute (21%) | missing_cardinality (13%) | extra_cardinality (11%) |
| qwen_326 | 324 | 61.2% | 56.4% | missing_attribute (22%) | missing_cardinality (13%) | extra_cardinality (12%) |
| gpt_326 | 323 | 61.7% | 56.6% | missing_attribute (21%) | missing_cardinality (13%) | extra_attribute (12%) |
| cs54_free | 54 | 45.9% | 62.6% | extra_attribute (21%) | extra_cardinality (18%) | missing_attribute (11%) |
| cs54_llama | 54 | 51.9% | 74.0% | extra_attribute (20%) | extra_participation (16%) | extra_cardinality (16%) |
| cs54_gemini | 54 | 46.1% | 67.4% | extra_cardinality (18%) | extra_attribute (18%) | extra_participation (12%) |
| cs54_qwen | 54 | 46.4% | 70.2% | extra_cardinality (20%) | extra_attribute (18%) | extra_participation (13%) |
| cs54_gpt | 54 | 45.6% | 65.4% | extra_attribute (21%) | extra_cardinality (14%) | extra_relationship (11%) |

## Reading

Across conditions, mismatches concentrate in a few fact kinds. On free n=148, the largest share of mismatched facts is `extra_cardinality` (16%), then `missing_attribute` (15%). On Gemini×326, top is `missing_attribute` (21%). Missing_* categories are gold structure the model omitted; extra_* are predicted structure not in gold (naming variants can inflate extras).
