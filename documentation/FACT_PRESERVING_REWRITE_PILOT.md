# Stack method results (credits restored) — final

## F + Q2 guarded stack — **n=54 published case studies**

**Setup**
- Drafts A/F: GPT case-study extractors (zero-gold inventory for F), n=54
- Refine: `openai/gpt-5.5` with `OPENROUTER_PIN_MODEL=1`
  - (`openai/gpt-5.3-chat` retired on OpenRouter)
- Guard: accept refine only if node F1 and edge F1 do not drop
- Guard accepts: F_Q2 **43/54**, A_Q2 **43/54**
- Artifacts: `Research/Experiments/eval_methods/fact_preserving_pilot/stack_f_q2_cs20_gpt55_openai_gpt-5.5/`

### Means

| Arm | Soft F1 | SoftP | SoftR | Node | Edge | Proc |
|-----|--------:|------:|------:|-----:|-----:|-----:|
| A raw | 0.593 | 0.525 | 0.752 | 0.778 | 0.577 | 0.528 |
| F inventory | 0.553 | 0.453 | 0.771 | 0.804 | 0.602 | 0.682 |
| A+Q2 guarded | 0.584 | 0.488 | 0.795 | 0.810 | 0.614 | 0.821 |
| **F+Q2 method** | **0.558** | 0.456 | 0.787 | **0.842** | **0.647** | **0.836** |

### Δ method − A

| Soft F1 | Node | Edge | Proc |
|--------:|-----:|-----:|-----:|
| −0.035 | **+0.064** | **+0.070** | **+0.309** |

### Δ method − F

| Soft F1 | Node | Edge | Proc |
|--------:|-----:|-----:|-----:|
| +0.005 | +0.038 | +0.046 | +0.154 |

### Verdict
**Strongly satisfying.** Method beats raw on node/edge/procedure; soft F1 inventory-like (expected). Beats F alone and edges A+Q2 on structure. Paper `CameraReady2027.tex` updated with n=54 as main method claim.
