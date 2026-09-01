# Annotation pack — atomic fact verification (scaled)

**Corpus (seed 42):** all books (48) + half internet (50) + 1/4 hard (49)  
**Samples with items:** 139 · **Items:** 960 · **match_mode:** semantic  
**Missing diagrams:** 0

## Quick start

```bash
cd annotation
python3 -m http.server 8765
```

Open http://localhost:8765/annotator.html — one diagram + questions per page.

## Question logic

Items are residuals after **semantic** matching (synonyms already removed).

| Bucket | Yes | No |
|--------|-----|----|
| missed | Confirmed miss | Not in diagram / matcher error |
| extra | Valid / matcher error | Confirmed hallucination |
