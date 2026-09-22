# The Symbolic TypeOracle: Ontology-Guided Constraint Gates for Hard-Constrained KG Decoding

**A mini paper.** Version 1.0 — 2026-09-21. Reference implementation:
[`approach3_symbolic/type_oracle.py`](../approach3_symbolic/type_oracle.py) (stdlib only).
Companion documents: [`SIR_EXPLAINED.md`](SIR_EXPLAINED.md) (metrics),
[`RESEARCH_REFRAMING.md`](RESEARCH_REFRAMING.md) (thesis positioning),
[`PREMISE_TEST.md`](PREMISE_TEST.md) (oracle evaluation).

---

## Abstract

Graph-constrained Reasoning (GCR; Luo et al., ICML 2025) guarantees zero-hallucinated
KG paths by masking decoding against a prefix tree (trie) of *all structurally valid*
paths. For a 3-hop question on Freebase this compiles up to ~24,000 valid paths of
which exactly one is correct: the hard constraint ensures soundness but leaves
*selection* entirely to the model's parametric knowledge. We present the **Symbolic
TypeOracle**, a deterministic, embedding-free constraint oracle that exploits
Freebase's own ontological metadata — entity types (`common.topic.notable_types`) and
relation domains/ranges (`rdf-schema#domain`, `rdf-schema#range`) — through two
complementary gates: an **answer-type gate** applied at the terminal hop and a
**property-range gate** applied at every hop. The oracle is pure set intersection:
O(1) per candidate edge, no encoder, no thresholds, no learned parameters, no GPU.
On the full WebQSP test set (1,628 questions, 4,102,833 candidate paths, L=2) the
gates prune 14.5% of paths (SIR) while blocking only ~3% of gold paths (FNR); at
decode time the filtered trie is 13.3% smaller at a cost of −1.0pp Hits@1
(89.0%→88.0%, beam k=5). We analyze this trade-off in depth, show via an oracle
decomposition (gold-relevance vs. deployed regex-type gate, 300 questions) that the
loss is attributable to *answer-type inference quality*, not to the type signal
itself, and discuss the resulting repositioning of the oracle from a *removal*
filter to a *guidance* signal inside hard-constrained decoding.

---

## 1. Introduction

### 1.1 The selection problem in constrained decoding

Constrained decoding over a knowledge graph compiles a trie of KG paths and masks
the LLM's logits so every generated token extends a valid path. This eliminates one
failure mode completely: the model cannot hallucinate an entity or relation that the
graph does not contain. But structural validity is a weak constraint. DFS from the
question's topic entities within the hop limit yields every path the graph happens
to contain — `telephone → invented_by → Bell` and `telephone → color → black` are
equally admissible. On WebQSP at L=2 the average question enumerates **2,552.7**
candidate paths (4,102,833 across 1,628 test questions); on 3-hop questions GCR
reports up to ~24,000. Exactly one (or few) lead to the answer. The constraint
guarantees the answer is *among* the candidates; it says nothing about which one the
model should pick. The burden falls on the same parametric knowledge that produces
hallucinations in unconstrained decoding.

### 1.2 The proposal

The KG's ontology — the schema triples stored *alongside* the domain facts in every
RoG-processed Freebase subgraph — encodes exactly the missing signal:

- what *type* each entity is (`common.topic.notable_types`, human-readable labels),
- what the *domain and range* of each relation is (`rdf-schema#domain`,
  `rdf-schema#range`, `type.property.expected_type`).

"Who invented the telephone?" asks for a `Person`. A path terminating at `black`
(type `color`) can be ruled out by reading the graph's own metadata — no embeddings,
no similarity threshold, no training. The TypeOracle operationalizes this as two
deterministic gates, evaluated per candidate edge in O(1):

1. **Answer-type gate (terminal hop).** Admit the path only if the terminal
   entity's types intersect the answer types inferred from the question.
2. **Property-range gate (every hop).** Admit the edge only if the tail entity's
   types intersect the relation's declared range.

### 1.3 Contributions

- A fully symbolic, dependency-free (Python stdlib) constraint oracle over Freebase
  ontological metadata, with conservative fallback semantics (§4).
- Automatic mining of relation domain/range schemas from data triples, extending
  coverage from 38 hand-curated relations to *all* relations in a subgraph (§4.4).
- Formal metric definitions — Structural Irrelevance Rate (SIR) and False Negative
  Rate (FNR) — measured on the full WebQSP test set (§6–7).
- A downstream evaluation isolating the oracle's decode-time effect, and an oracle
  decomposition (gold-relevance vs. deployed regex-type gate) that localizes the
  accuracy cost to answer-type inference rather than to type gating per se (§7).
- A failure-mode taxonomy and the resulting reframing: type constraints as
  *guidance* (ordering) rather than *removal* inside hard constraints (§8, §10).

## 2. Positioning

Constrained decoding (GCR, DoG) provides soundness only; semantic scoring
(embedding cosine, learned rerankers) provides relevance but is either
threshold-fragile or requires training data. Planner methods (ToG, BYOKG-RAG)
delegate selection to the LLM in agent loops, losing the soundness guarantee.
The TypeOracle sits in the constrained-decoding paradigm and asks: *what relevance
signal can be read directly from the KG's own metadata, with zero learned
parameters?* The deliberate design bet is determinism over coverage: a gate that
never fires incorrectly but sometimes fails to fire (conservative fallback) is
preferred to a score that is rich but miscalibrated. The empirical record of the
alternative — cosine thresholding collapsed to empty tries for 84% of queries at
τ=0.25 — is the negative result that motivated this design.

## 3. Problem Formulation

### 3.1 Setting

A question *q* has topic entity *e₀* (from the dataset). A candidate path is

> p = (e₀, r₁, e₁, ..., r_k, e_k),  k ≤ L,

enumerated by DFS from *e₀* within hop limit *L* (L=2 for WebQSP, L=4 for CWQ).
GCR compiles all such p into a trie T(q) used as a token mask during decoding.
Let 𝒢(q) ⊆ 𝒫(q) denote the gold paths (those whose terminal matches a gold answer).

### 3.2 Oracle signatures

The oracle defines, from the subgraph alone:

- `types(e)` — the entity's Freebase type set (§4.1),
- `range(r)` / `domain(r)` — relation schema (§4.4),
- `𝒯(q)` — inferred answer-type set (§4.3),

and the per-edge admission predicate:

> admissible(p, q) = typegate(e_k, 𝒯(q), k, L) ∧ ∧ᵢ rangegate(rᵢ, eᵢ)

The filtered trie is T'(q) = trie of admitted paths; decoding is masked against T'(q).

### 3.3 Design desiderata

- **D1 (determinism)**: no random seeds, no thresholds; identical output on re-run.
- **D2 (self-containment)**: all signal from the subgraph itself; no external
  ontology dump, no encoder weights.
- **D3 (conservatism)**: absent metadata ⇒ admit, never block. Blocking may cost
  recall; passing cannot block gold.

## 4. Design

### 4.1 Entity typing: reading types from the subgraph

`TypeOracle.from_graph(graph)` scans the raw subgraph triples once and builds
`types(e)` from three Freebase predicates (all stored as ordinary triples in the
RoG subgraphs):

| Predicate | Role |
|-----------|------|
| `common.topic.notable_types` | the entity's most specific human-readable type (e.g. `Politician`) |
| `freebase.type_hints.included_types` | broader type hints (supertype closure) |
| `freebase.type_profile.strict_included_types` | strict type closure |

The universal supertype `Topic` is discarded (it carries no discriminative power —
every entity has it, so intersecting with it never blocks). Types are stored as
*human-readable strings* because that is how the RoG subgraphs serialize
`notable_types`; no MID→label resolution is needed. The result is frozen into
`Dict[entity, FrozenSet[type]]`.

### 4.2 Coarse type families

Fine-grained Freebase types (16 `Person` variants from `Politician` to
`Olympic athlete`, 7 `Location` variants, 9 `Organization`, 10 `Creative Work`,
plus `Date`, `Language`, `Award`, `Profession`, 6 `Genre` variants) are grouped
into nine coarse families (`_PERSON_TYPES`, `_LOCATION_TYPES`, ...). Gates test
intersection against the *union of families*, so a `Singer` matches a
`Person`-expecting question even though the literal type string differs. This
addresses Freebase's type heterogeneity: the same entity may be typed
`Musical Artist` in one subgraph and `Composer` in another.

### 4.3 Answer-type inference from the question

`infer_answer_types(q)` maps question wording to type families via 18 compiled
regex patterns over 22 keyword keys (`ANSWER_TYPE_MAP`). Examples:

| Pattern | Key | Inferred families |
|---------|-----|-------------------|
| `\bwho\b` | `who` | `Person` |
| `\bwhere\b|\blocation\b|\bplace\b` | `location` | `Location` |
| `\bwhen\b|\bdate\b|\byear\b` | `date` | `Date/Time` |
| `\bfilm\b|\bmovie\b` | `film` | `Creative Work` |
| `\bnationality\b|\bcitizenship\b` | `nationality` | `Person ∪ Location` |

Two details matter. First, multiple matches **union**: "who directed the film"
infers `Person ∪ Creative Work`, and the gate passes an entity matching either —
conservative by design. Second, `_normalize_question` masks quoted spans
(`"...entity..."` → `[ent]`) before pattern matching, so the topic entity's
*name* cannot trigger a spurious type inference (e.g. a film literally titled
"Who").

A second, NLU-free inference path exists: `infer_answer_types_from_paths(paths)`
collects the types of all terminal entities reachable in the candidate set. It is
used as a fallback when the regex path returns ∅; the trade-off is that it is
circular (it re-describes the candidate set rather than constraining it), so its
use is restricted to fallback.

### 4.4 Relation schema: curated + mined

Relation ranges come from two sources, checked in priority order:

1. **Hand-curated schema (`_RELATION_SCHEMA`, 38 relations).** Authoritative
   domain/range pairs for the most common WebQSP/CWQ relations, e.g.
   `people.person.nationality: Person → Location`,
   `film.film.directed_by: Creative Work → Person`,
   `location.country.languages_spoken: Location → Language`.
2. **Auto-mined schema (any relation).** `_mine_relation_schema` aggregates, for
   every non-schema triple (h, r, t), the observed types of h into `domain(r)`
   and of t into `range(r)`. Nine metadata predicates
   (`common.topic.notable_types`, `rdf-schema#domain`, `type.property.expected_type`,
   `type.type.properties`, etc.) are excluded via `_SCHEMA_PREDICATES`.
   This yields a schema for **every** relation in the subgraph, reflecting actual
   usage rather than Freebase's theoretical hierarchy — mined ranges are typically
   narrower and more discriminative than declared ones.

### 4.5 The two gates

**Gate 1 — `type_gate(entity, 𝒯(q), hop, max_hop)`.** Fires only at the terminal
hop (`hop == max_hop`); intermediate hops always pass (intermediate entities are
glue, not answers, and the DFS hop count is known a priori). Pass conditions
(conservative):
`hop < max_hop`, `𝒯(q) = ∅` (no pattern matched), or `types(e) = ∅` (untyped
entity) ⇒ admit. Otherwise admit iff `types(e) ∩ 𝒯(q) ≠ ∅`.

**Gate 2 — `range_gate(relation, tail)`.** Look up the relation's range (mined
first, then curated; unknown relation ⇒ admit). Pass if `range = ∅` or
`types(tail) = ∅`; otherwise admit iff `types(tail) ∩ range ≠ ∅`.

**Combined:** `is_admissible(relation, tail, 𝒯(q), hop, max_hop) = type_gate ∧ range_gate`.
Both gates are monotone set-intersections; there is no score, no ordering, no
state. The oracle holds no GPU tensors and imports only `re`, `collections`,
`typing`.

### 4.6 Worked example

Question: *"What language do they speak in Jamaica?"* — 𝒯(q) = `Language`.
DFS from `Jamaica` (types: `Country`, `Location`):

- `Jamaica → location.country.languages_spoken → Jamaican English` — range gate:
  range = `Language`, tail types = `Language` ✓. Type gate: terminal type
  `Language` ∩ `Language` ✓. **Admitted.**
- `Jamaica → location.country.capital → Kingston` — range gate: range =
  `Location`, tail `City/Town/Village` ⊂ `Location` ✓ at hop 1; at terminal hop
  the type gate blocks (`Location` ∩ `Language` = ∅). **Blocked.**
- `Jamaica → location.statistical_region.population → …` — range unknown in
  curated schema but mined range applies; terminal types are numeric/literal-ish,
  blocked at terminal hop by the type gate. **Blocked.**

## 5. Formal Properties

**Complexity.** Preprocessing (`from_graph`) is a single pass over the subgraph:
O(|E|) with hash-set aggregation; the mined schema adds one more pass. Per-edge
evaluation is two dict lookups and one or two frozenset intersections: O(1)
amortized (intersection cost bounded by the smaller set, in practice < 10
elements per side after family-grouping). Filtering 4.1M paths on the full WebQSP
test set runs on CPU in ~2 minutes (single 4-core i7).

**Determinism (D1).** No RNG, no float thresholds; gates are Boolean over sets.
Re-running the SIR/FNR phase reproduces identical counts (verified 2026-06-04 run,
stable and reused across thesis chapters).

**Safety under missing metadata (D3).** Let U = event "metadata missing" (untyped
entity, unknown relation, empty range, unmatched question). Under U the oracle
degrades to the identity filter (admit everything). Hence:

> P(FNR | U) = 0, and SIR' ≤ SIR ≤ SIR_unconstrained.

All measured FNR is therefore attributable to *present but wrong* metadata —
either a coarse/wrong question→type inference or an entity typed outside its
family (§8).

**Soundness neutrality.** The oracle only removes edges from the trie; it never
adds tokens to the mask. Every token admitted under T'(q) was admissible under
T(q), so constrained decoding under T'(q) remains hallucination-free — the
zero-hallucination guarantee is preserved exactly, modulo recall: gold paths the
oracle removes become unreachable, which is precisely the FNR cost.

**FNR composition.** For gold path g with terminal type t and inferred 𝒯(q):

> P(block(g)) = P(t ∩ 𝒯(q) = ∅) + P(t ∩ range(r_k) = ∅) − P(both)

measured independently as FNR_type = 3.3% and FNR_range = 2.9% (§7.1); the union
bound on their joint effect is ≲ 6.2%, consistent with the observed downstream
degradation of −1pp to −4pp (§7.2) — decode-time beam search recovers many FNR
cases through alternative paths to the same answer.

## 6. Metrics

**Structural Irrelevance Rate** — pruning power on the candidate set:

> SIR_type(q) = |{p ∈ 𝒫(q) : k = L ∧ types(e_L) ∩ 𝒯(q) = ∅}| / |𝒫(q)|
> SIR_traj(q) = |{p ∈ 𝒫(q) : ∃i, types(e_i) ∩ range(r_i) = ∅}| / |𝒫(q)|
> SIR(q)      = |{p : p flagged by either gate}| / |𝒫(q)|  (union, not sum)

**False Negative Rate** — safety on the gold set 𝒢(q):

> FNR_type(q) = |{g ∈ 𝒢(q) : type-flagged}| / |𝒢(q)|
> FNR_traj(q) = |{g ∈ 𝒢(q) : traj-flagged}| / |𝒢(q)|

SIR measures how much decode-time machinery is saved; FNR measures the accuracy
debt. The oracle is useful only if SIR/FNR is favorable — and, as §10 argues, the
downstream evidence says the *ratio alone* was never the binding constraint.

## 7. Empirical Results

### 7.1 Path-level: SIR / FNR (WebQSP full test set, 1,628 q, L=2)

| Metric | Value | Note |
|--------|-------|------|
| Candidate paths (raw) | 4,102,833 | all DFS paths, L=2 |
| Paths after filtering | 3,509,451 | |
| **SIR (overall)** | **14.5%** (593,382 pruned) | union of gates |
| SIR_type | 10.6% (435,897) | type gate does ~3× the work |
| SIR_traj | 3.8% (157,485) | range gate |
| Gold paths | 14,829 | |
| **FNR_type** | **3.3%** (490 gold paths blocked) | |
| **FNR_traj** | **2.9%** (424 gold paths blocked) | |

Readings: (i) 1-in-7 candidate paths is type-inconsistent with the question —
the ontology carries real signal; (ii) ~97% of gold paths survive — the gates are
safe by construction and mostly safe in fact; (iii) the type gate dominates, i.e.
wrong-*terminal* paths are the dominant noise mode, consistent with the intuition
that intermediate entities are heavily shared glue while terminals diverge by
question intent.

### 7.2 Decode-time: downstream Hits@1 (GCR-Llama-3.1-8B, beam k=5)

| Setting | Baseline | Filtered | Δ | Path reduction |
|---------|----------|----------|---|----------------|
| WebQSP (100q, beam k=5) | 89.0% | 88.0% | −1.0pp | 13.3% (2,552.7→2,212.8) |
| CWQ (100q, beam k=5) | 69.0% | 65.0% | −4.0pp | 10.4% (1,969.6→1,764.1) |
| WebQSP (1,627q, greedy) | 80.6% | 78.9% | −1.7pp | 13.3% |

Latency is essentially unchanged (6.71→6.58 s/q WebQSP; 6.32→6.22 s/q CWQ): a 13%
trie reduction is below the noise floor of 8B-model decode time, and the
`prefix_allowed_tokens_fn` cost is dominated by model forward passes, not mask
lookup. **The efficiency claim is not supported at this reduction level.** CWQ's
larger penalty (−4pp) reflects 4-hop structure: deeper graphs have fewer
alternative routes, so each blocked gold path is more likely unrecoverable.

### 7.3 Selection-level oracle decomposition (300 q, frozen GCR k=10 beams)

Re-ranking the *existing* beams offline (`workflow/e3_verifier_rerank.py`)
isolates the value of each oracle component without re-decoding:

| Verifier | Rank-1 Hits | Δ vs T0 |
|----------|-------------|---------|
| T0 — no filter (GCR rank-1) | 77.67% (233/300) | — |
| T1 — gold-relevant terminal (oracle relevance) | **85.67%** (257/300) | **+8.0pp** |
| T2 — gold-derived answer types (ideal ontology) | 77.67% (233/300) | 0.0pp |
| T3 — regex-derived types (deployed oracle) | 71.33% (214/300) | **−6.3pp** |

Mechanism counts: 67 questions had a correct answer *hidden below rank-1* (beam
recall at k=10 is 257/300 = 85.67% — exactly T1's score). Gold-relevance
filtering surfaces 24 of them; gold-derived types surface 0; regex types surface
1 while **dropping 20 already-correct rank-1 answers**.

This is the central diagnostic. The 15.7pp spread between T1 (+8.0) and T3
(−6.3) measures the *entire* value of perfect relevance — and locates the
deployed oracle's failure not in type gating as a mechanism but in the
question→type inference step (regex) and type coverage. Even a *perfect*
ontology (T2) adds nothing, because entity typing alone cannot distinguish
relevant from irrelevant terminals of the right type; relevance is about the
question, not the category.

**Reconciling T3 with the decode-time −1pp/−4pp numbers (§7.2):** they are
different experiments, not inconsistent reports. T3 is the deployed gate
evaluated *post-hoc* on the *frozen* k=10 beam outputs (300 questions, scored
at rank-1; T0 = 77.67% is that same frozen beam scored at rank-1, whereas the
89% headline metric scores the whole beam). The −1pp/−4pp figures are the same
gates applied *pre-decode* to the trie on a *fresh* k=5 decode (100 questions).


### 7.4 Validation mode (post-hoc check, greedy era, 1,627 q)

Used as a verifier instead of a filter, the oracle catches 23.8% of wrong
predictions at 95.5% precision (FPR 1.1%). As a *detector* the signal is
healthier than as a *deleter*: flagging correlates with error, but hard removal
converts a recoverable ranking error into a guaranteed miss.

## 8. Failure Analysis: Why the Deployed Gate Loses Points

Four failure modes, ordered by measured impact:

1. **Question→type inference error (dominant).** The regex matcher covers ~22
   question keywords; everything else yields 𝒯(q)=∅ (pass-through, no harm) —
   but *wrong* matches are harmful. "Who directed the film" unions Person with
   Creative Work (safe); "Which film directed by X won the Palme d'Or" unions
   three families; questions about abstract roles ("president of X") infer
   nothing or the wrong family. T3's −6.3pp (20 correct answers dropped) is
   dominated by this mode.
2. **Type-family coarseness.** Family unions (§4.2) trade precision for safety:
   `Person` admits all 16 subtypes, so a question about an *athlete* cannot
   block a *politician* terminal. Conversely, entities typed with a Freebase
   type outside the nine families fall through.
3. **Typing sparsity and error.** `notable_types` records the *most notable*
   type, not the exhaustive set; untyped entities are admitted (D3), but
   entities *typed* against intuition (a person notable as `Author` when the
   question wants `Politician`) produce FNR. The mined schema partially
   mitigates this by reflecting observed usage.
4. **Mined-schema feedback.** The auto-mined range of r aggregates types of
   entities already connected by r in this subgraph — it cannot exclude a tail
   type the gold path legitimately uses. For any relation r used by a gold path
   with terminal type t, t ∈ range(r), so the range gate never blocks *that*
   gold path (it can still mislead on wrong paths whose types coincidentally
   match).

## 9. Variants and Ablations

- **v2 (step-wise, dynamic).** Rebuilds the trie per hop with gates applied at
  every hop rather than only the terminal. Catastrophic: 54.9% vs 89.0%
  (WebQSP-100), 32.2% vs 53.2% (CWQ-500). Root cause is tokenization
  misalignment between per-hop trie construction and the tokenizer, plus
  compounding of per-hop errors — an architectural result independent of the
  oracle's quality. Lesson: the gates' *position* (terminal-only) matters as
  much as their content.
- **Adaptive budgets (keep top-k by DFS order).** k=500→30.7%, k=100→12.8%,
  k=30→7.9% (vs 80.6% greedy baseline). Not an oracle failure: truncation is
  DFS-ordered, so any k smaller than the candidate count is a biased sample of
  the path space. Motivates relevance-*ranked* budgets (§10).
- **ORT-style label reasoning.** Category-level reverse reasoning (7 categories,
  24 edges) controls path explosion but achieves 33.3% on its 9-question
  processable subset with a 60% skip rate — the auto-mined coarse ontology is
  too sparse. Confirms ORT's dependence on curated ontological relations.
- **Learned reranker (`experiments/learned_pruning/`).** A scorer trained on
  1M (question, path) pairs mined from prior runs — the natural replacement for
  the regex question→type step if relevance is to be approximated without gold
  labels.

## 10. Discussion: From Removal to Guidance

The evidence composes into a coherent account. The oracle *measures* real signal
(SIR 14.5%, FNR ~3%, validation precision 95.5%) but *hard removal* converts that
signal into a strict accuracy tax (−1pp to −4pp decode-time; −6.3pp
selection-level) because removal is unforgiving of inference error: every
question→type mistake is a guaranteed miss with no recourse, while a *ranking*
mistake is recoverable by the beam.

Meanwhile T1 shows +8.0pp of rank-1 headroom is locked inside the beam — the
model *generates* the right answer 85.67% of the time at k=10 but ranks it
wrongly 8 points of the time. Perfect relevance unlocks all of it by ordering;
perfect types unlock none of it (T2). The conclusion is the reframed hypothesis
([RESEARCH_REFRAMING.md](RESEARCH_REFRAMING.md)): **type/relevance constraints
should order and budget the valid path space, not delete from it.** Concrete
mechanisms, in increasing invasiveness:

1. **Selection-level re-ranking** — reorder the k=10 beams by oracle verdict
   (what E3 computes offline; zero decode cost, no FNR risk).
2. **Beam-score shaping** — add λ·relevance(path prefix) to the beam score at
   decode time; the trie mask is untouched, so soundness is preserved and FNR is
   structurally zero.
3. **Relevance-bounded tries** — compile the top-k fraction of paths by
   relevance *when* measured recall(k) ≈ 100%; this is where the efficiency axis
   reopens, since the current 13.3% reduction is too small to affect latency.

The E1/E2 premise test ([PREMISE_TEST.md](PREMISE_TEST.md)) completes this
picture in the *decode-time* setting (E1 ≈ T1 as a trie filter, E2 ≈ T2),
separating "the gates hurt because they prune gold paths" from "the gates hurt
because filtering is inherently the wrong mechanism."

## 11. Limitations

1. **Answer-type inference is the weak link.** 22 keywords + 18 regexes cannot
   cover WebQSP/CWQ question diversity; T3's degradation is dominated by it. An
   LLM-based type inferencer (one cheap call per question) or the learned
   reranker would remove this bottleneck at modest cost.
2. **Terminal-only type gating.** The type gate ignores intermediate hops; v2's
   attempt to gate every hop failed for architectural reasons (tokenization),
   not conceptual ones — a cleaner per-hop mechanism (DoG-style per-beam tries)
   is untested with gates.
3. **Efficiency not yet demonstrated.** 13.3% path reduction does not move
   latency; the efficiency claim requires the relevance-bounded regime (§10.3)
   or larger graphs/hop limits where tries are orders of magnitude larger.
4. **Freebase-specific.** Curated schema and human-readable types assume the RoG
   Freebase serialization; porting to Wikidata requires property→type mappings.
5. **Scale caveats.** Downstream beam results use 100-question subsets (the full
   1,628-question filtered run completed only under greedy decoding); the E1/E2
   premise test at 300q × multiple models is the planned resolution.

## 12. Reproducibility

| Artifact | Location |
|----------|----------|
| Oracle implementation (stdlib only) | `approach3_symbolic/type_oracle.py` |
| Self-contained demo | `approach3_symbolic/algo_demo.py` |
| SIR/FNR phase (CPU, ~2 min) | `python workflow/run_symbolic_experiment.py --phase sir` |
| Full decode-time pipeline (GPU) | `workflow/predict_symbolic_dca_trie.py --dca_mode v1` |
| Selection-level decomposition | `python workflow/e3_verifier_rerank.py` |
| E1/E2 premise test (GPU, Vast.ai) | `bash scripts/run_premise_test.sh` (branch `premise-test`) |
| E3 raw output | `results/e3_verifier_rerank.json` |
| Gold-SIR analysis | `results/gold_sir_results.json` |
| R1 rerank sanity check | `workflow/e5_rerank_sanity.py` / `results/e5_rerank_sanity.json` |

## References

1. Luo, Zhao, Haffari, Li, Gong, Pan. *Graph-constrained Reasoning: Faithful
   Reasoning on Knowledge Graphs with Large Language Models.* ICML 2025.
2. Lin et al. *Decoding on Graphs: Faithful and Sound Reasoning on Knowledge
   Graphs through Generation of Well-Formed Chains.* ACL 2025.
   (`docs/DOG_ANALYSIS.md`)
3. Mavromatis et al. *BYOKG-RAG: Multi-Strategy Graph Retrieval for KGQA.*
   EMNLP 2025.
4. Sun et al. *Think-on-Graph: Deep and Responsible Reasoning of LLM on KG.* 2024.
5. ORT (ontology-guided reverse reasoning) reference — see
   `docs/ORT_IMPROVEMENTS.md`.
6. Internal: `docs/SIR_EXPLAINED.md`, `docs/CHAPTER4_RESULTS.md`,
   `docs/RESEARCH_REFRAMING.md`, `docs/TYPEORACLE_CODE_WALKTHROUGH.md`.

## 13. Addendum (2026-09-21): Two-Tier Reframing and the R1 Sanity Check

The framing in §10 has been superseded in one respect; see
[`RESEARCH_REFRAMING.md`](RESEARCH_REFRAMING.md) **v2** for the current thesis.
The "guidance has zero FNR" position was internally inconsistent (beam width is
itself truncation; top-k tries are explicit removal). The current position is a
**two-tier thesis**:

- **Tier 1 (ordering)**: pure re-ranking, zero FNR by construction,
  accuracy-only, bounded by the +8.0pp E1 ceiling, and *conditional on a
  trained relevance signal*.
- **Tier 2 (budgeting)**: relevance-bounded top-k tries — explicitly removal,
  justified by the swept recall(k)/Hits@1(k)/latency tradeoff, not by zero FNR.

The R1 sanity check (`workflow/e5_rerank_sanity.py`,
`results/e5_rerank_sanity.json`) gated this decision: pure re-scoring of the
frozen GCR k=10 beam with zero-shot MiniLM cosine **destroyed** rank-1
(path-cosine 62.0%, −15.7pp; terminal-cosine 50.3%, −27.3pp, vs T0 = 77.67%).
GCR's implicit beam order is already a strong relevance ranker; the +8.0pp E1
headroom exists but is unreachable without a trained signal. Until the
fine-tuned reranker passes R1, the thesis rests on Tier 2 plus the E1 ceiling
analysis.
