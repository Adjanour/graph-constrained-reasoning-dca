# Research Reframing: Relevance as Guidance, Not Removal

*Documented 2026-09-21. Records a pivotal reframing of the thesis hypothesis, why the
original framing produced negative results by construction, and the experiment ladder
that tests the reframed hypothesis.*

---

## 1. The Two Hypotheses

### Original framing (diagnostic — committed us to removal)

> "Are all the explored paths semantically relevant?"

This quietly commits to **filtering** as the only actionable mechanism: if some paths
are irrelevant, remove them. Every instantiation of this framing failed for the same
structural reason:

| Mechanism | Result | Failure cause |
|-----------|--------|---------------|
| Cosine threshold (approach 1) | threshold collapse at τ=0.25 — 84% empty tries | hard filter FNR |
| Symbolic TypeOracle (approach 3) | −1pp WebQSP, −4pp CWQ (100q) | gate FNR on gold terminals |
| Adaptive budgets | Adaptive500: 30.7%, Adaptive30: 7.9% (vs 80.6% baseline) | budget < gold-path count |
| Step-wise decode (v2) | −21pp CWQ-500 | tokenization misalignment + compounding |

**Any hard filter has a false-negative rate, and an FNR on the gold path is an
unrecoverable accuracy loss.** The E3 analysis states the trap explicitly
(`workflow/e3_verifier_rerank.py`): *if a non-invasive relevance filter cannot improve
rank-1 accuracy, then an invasive decode-time prune cannot either (modulo its FNR
cost).* The old framing therefore doomed the work to a negative result regardless of
how good the relevance signal was.

### Reframed hypothesis (constructive — the actual thesis)

> **What if semantic relevance can simultaneously improve the accuracy, performance,
> and efficiency of hard constrained decoding?**

The key move: relevance becomes **ordering, not removal**. The hard constraint (the
trie) stays intact — GCR's zero-hallucination guarantee is preserved and DoG's
compounding-error problem is avoided. Semantic relevance then acts *inside* the
constrained set:

- **Accuracy** — relevance re-orders / re-weights candidates (selection-level
  re-ranking, beam-score shaping, logit bias on valid continuations). Nothing is
  deleted, so FNR is structurally zero; the mechanism that killed v1/v2 cannot occur.
- **Performance** — relevance concentrates decode capacity (beams, tokens,
  description generation) on high-relevance prefixes instead of spreading it over
  ~24,000 equally-weighted valid paths for a 3-hop question.
- **Efficiency** — relevance-bounded tries (top-k by relevance chosen from the
  recall–k curve, or hard gates only where measured FNR ≈ 0) shrink trie size and
  mask-lookup cost, which GCR never optimizes.

## 2. The GCR ↔ DoG Link

Both GCR (ICML 2025) and DoG (ACL 2025) use **structural constraints only**:

| | Constraint | Semantic signal | Failure mode |
|---|---|---|---|
| GCR | static, global trie (all valid paths) | none | distractor mass, trie bloat |
| DoG | dynamic, local per-beam tries | none | compounding errors; no type/range constraints (see `docs/DOG_ANALYSIS.md` §11) |
| **This work (reframed)** | **static, global (GCR's)** | **relevance as guidance (neither's)** | — |

Soundness comes from structure; relevance decides where to spend the search. This is
the missing axis in both papers, and it is the thesis.

## 3. What the Existing Evidence Says

- **Full-trie baseline wins on accuracy** (89.0% WebQSP / 53.2% CWQ-500) — the LLM is
  better at selecting from a noisy valid set than we are at predicting which paths are
  useful *when the only signal is a coarse hard gate*. This is a statement about gate
  quality, not about the value of relevance.
- **E1 oracle ceiling** — keep only paths whose terminal is a gold answer entity
  (perfect relevance, FNR ≈ 0 by construction). E1 vs GCR_Baseline measures the
  accuracy headroom of relevance *guidance*. Crucially, E1's effect on rank-1 is an
  *ordering* effect — a good learned relevance scorer can reach most of it without
  deleting anything (`experiments/learned_pruning/` already has a reranker trained on
  1M mined (question, path) pairs).
- **E2 gold-types** — isolates the type lever when types are correct; the E1 − E2 gap
  quantifies what a deployable (non-oracle) signal must recover.
- **Deployed-gate loss (T3 −6.3pp)** — pins the earlier negative result on FNR /
  type quality, not on the idea of relevance.

## 4. Experiment Ladder

1. **Run the E1/E2 premise test** (`docs/PREMISE_TEST.md`; branch `premise-test`).
   Not yet run — no `results_from_vast/premise/` exists. This is the decisive
   experiment for the reframed hypothesis.
2. **Interpretation table**:
   - E1 ≫ Baseline → reframe validated; build decode-time relevance guidance
     (re-rank / score shaping), approximating E1 with the learned reranker.
   - E1 ≈ Baseline → selection among valid paths is not the bottleneck; weaken the
     accuracy claim, keep the efficiency/latency claims.
   - E1 − E2 large → type-lever quality is the binding constraint for a deployable gate.
3. **Add efficiency measurements** to every condition (currently accuracy-only):
   trie node count, mask-build time, decode latency, tokens/s, peak GPU memory.
   The tripartite claim needs a Pareto plot (accuracy vs cost), not three numbers.
4. **Relevance-bounded trie sweep**: k ∈ {top-1%, 5%, 10%, 25%, 100%} by learned
   relevance; plot gold-path recall(k) and Hits@1(k) vs trie size / latency. The
   deployable mechanism is the k where recall ≈ 100% but the trie is an order of
   magnitude smaller.

## 5. Thesis Statement (target wording)

> Hard constraints guarantee soundness; semantic relevance decides where to spend the
> search. We inject semantic relevance into trie-constrained decoding as guidance —
> ordering and budgeting the valid path space rather than pruning it — improving
> accuracy at equal or lower computational cost while preserving the zero-hallucination
> guarantee. Filtering-based ablations (cosine, symbolic gates, adaptive budgets)
> demonstrate that *removal* fails through false negatives on gold paths; guidance
> does not.

The v1/v2/adaptive-budget results are retained as **controls** that establish why
removal fails — they support the thesis rather than contradicting it.
