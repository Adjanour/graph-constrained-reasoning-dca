# Research Reframing v2: The Two-Tier Thesis

*Version 2, 2026-09-21. Supersedes `RESEARCH_REFRAMING_v1_superseded.md` (v1's
"guidance has zero FNR" framing was internally inconsistent; see §2). Decision
record of the framing choice and the R1 sanity check that gates it is in §4.*

---

## 1. The Hypothesis (reframed)

> **What if semantic relevance can improve the accuracy, performance, and
> efficiency of hard constrained decoding?**

Relevance acts *inside* the hard constraint (the trie), preserving GCR's
zero-hallucination guarantee. But it acts through **two distinct mechanisms with
two distinct guarantees**, and the thesis claims them separately:

### Tier 1: Relevance as ordering (accuracy mechanism, zero FNR)

Pure re-scoring / re-ranking of the candidate set. Nothing is removed, so
false negatives are structurally zero. This is an **accuracy** claim only: it
can move rank-1 toward the E1 oracle ceiling, and by construction it cannot
cost recall. It delivers **no efficiency win** (the full candidate set is still
decoded), and it is only as good as the relevance signal.

Important honesty note: "beam-score shaping" (adding λ·relevance to the beam
score at decode time) is only zero-FNR if the beam width is not reduced.
Beam width is itself a hard cutoff; any shaping that changes *which* candidates
survive a fixed-width beam is truncation moved earlier, not removal avoided.
Only selection-level re-ranking after the beam, or fixed-width decode with
re-scored output, is genuinely zero-FNR.

### Tier 2: Relevance as budgeting (efficiency mechanism, small measured FNR)

Top-k relevance-bounded tries, adaptive beam allocation. This is explicitly
**removal**: at k = top-5%, 95% of paths are deleted, and if the gold path is
not in that 5%, the loss is exactly the unrecoverable one that killed v1/v2
and the adaptive budgets. Tier 2 is justified not by zero FNR but by an
**empirically swept tradeoff**: measure gold-path recall(k) and Hits@1(k)
against trie size and latency, and show there is a k where the efficiency gain
is large and the FNR cost is negligible. The k-sweep curve is the evidence;
no single operating point is claimed for free.

### What the thesis does NOT claim

- It does not claim all three properties (accuracy, performance, efficiency)
  from one mechanism at once. Tier 1 buys accuracy at zero FNR; Tier 2 buys
  efficiency at small measured FNR.
- It does not claim Tier 1's ordering gain is free to obtain: it requires a
  relevance signal at least as good as GCR's implicit beam ordering (see the
  R1 result in §4: a zero-shot cosine signal is worse than nothing).

## 2. Why v1's framing failed (recorded for the record)

v1 asserted "relevance becomes ordering, not removal, so FNR is structurally
zero" while simultaneously claiming performance wins from "concentrating
decode capacity on high-relevance prefixes" and efficiency wins from
"relevance-bounded tries." Both of those are truncation. Beam width is a hard
cutoff; a top-k trie is a hard filter. The v1 document therefore promised a
free lunch (all three properties, zero FNR) that its own mechanisms could not
deliver. v2 separates the mechanisms and prices each honestly.

## 3. The GCR ↔ DoG Link (unchanged from v1)

Both GCR (ICML 2025) and DoG (ACL 2025) independently arrived at **structural
constraints only**; neither uses semantic relevance inside the decoding loop.

| | Constraint | Semantic signal | Failure mode |
|---|---|---|---|
| GCR | static, global trie (all valid paths) | none | distractor mass, trie bloat |
| DoG | dynamic, local per-beam tries | none | compounding errors; no type/range constraints (`docs/DOG_ANALYSIS.md` §11) |
| **This work** | GCR's static/global constraint | relevance as ordering (T1) + budgeting (T2) | — |

Soundness comes from structure; relevance decides where to spend the search.

## 4. Decision Record: R1 Sanity Check (2026-09-21)

Before committing to Tier 1, a pre-registered sanity check was run
(`workflow/e5_rerank_sanity.py`, results in `results/e5_rerank_sanity.json`):
pure re-scoring of the frozen GCR k=10 beam (300 questions, official eval,
same protocol as E3) with the only deployable relevance signal available,
zero-shot MiniLM cosine over path strings and terminal entities.

| Signal | Rank-1 | Δ vs T0 | Flips (broken/gained) |
|--------|--------|---------|------------------------|
| T0 frozen GCR order | 77.67% | — | — |
| T1 oracle relevance | 85.67% | +8.0pp | — |
| R1 path cosine | 62.00% | **−15.67pp** | 57 / 10 |
| R1 terminal cosine | 50.33% | **−27.33pp** | 88 / 6 |

**Finding: the sanity check is decisively negative for zero-shot Tier 1.**
GCR's own beam ordering is already a strong implicit relevance ranker; a
zero-shot bi-encoder over terse Freebase path strings destroys 15.7 to 27.3pp
of rank-1 rather than recovering any of the +8.0pp ceiling.

**Decision (pre-registered in the framing discussion, applied as written):**

1. The working thesis is the **two-tier framing**, but Tier 1 is now
   *conditional on a trained relevance signal*. The untrained bi-encoder in
   `experiments/learned_pruning/train_reranker.py` (1M minable
   (question, path) pairs exist) is the minimum viable signal; until it is
   trained and re-passes this sanity check, the thesis rests on Tier 2 plus
   the E1 ceiling analysis.
2. If a fine-tuned reranker also fails to beat T0, Tier 1 is dropped entirely
   and the thesis becomes the Tier 2 tradeoff curve plus the
   oracle-decomposition analysis of where the headroom lives and why it is
   hard to reach.

## 5. Experiment Ladder (revised)

1. **Train the reranker** on the mined (question, path) pairs; re-run R1
   with the fine-tuned model. Pipeline (all CPU-runnable, WebQSP train
   split so no leakage with the 300q test beam):

   ```bash
   # Mine pairs: 2.34M pairs (189k pos / 2.15M neg) from 2,826 train questions
   .venv/bin/python experiments/learned_pruning/generate_training_data.py \
     --train-samples 3000 --output results/reranker_data/train_pairs.jsonl

   # Train (CPU config used for the first gate: ~20k pairs, 4:1 neg:pos, 2 epochs)
   .venv/bin/python experiments/learned_pruning/train_reranker.py \
     --data results/reranker_data/train_pairs.jsonl \
     --max-pairs 20000 --neg-ratio 4 --epochs 2 \
     --output-dir results/reranker_trained

   # Re-run the R1 gate with the fine-tuned encoder
   .venv/bin/python workflow/e5_rerank_sanity.py \
     --model results/reranker_trained/model \
     --out results/e5_rerank_sanity_finetuned.json
   ```

   Note: `train_reranker.py` was rewritten for the sentence-transformers v3+
   trainer API (the old `model.fit()` call no longer exists in the installed
   v6.1.0). Gate: R1(fine-tuned) > T0 = 77.67%, ideally closing a meaningful
   fraction of the T0→T1 gap.
2. **Run E1/E2** (`docs/PREMISE_TEST.md`, branch `premise-test`) to establish
   the decode-time oracle ceiling and the type lever, with efficiency
   instrumentation (§6) added *before* the run.
3. **k-sweep (Tier 2 centerpiece)**: k ∈ {top-1%, 5%, 10%, 25%, 100%} by the
   trained reranker; report gold-path recall(k), Hits@1(k), trie node count,
   mask-build time, decode latency. The thesis's efficiency claim lives or
   dies on this curve.
4. **Related-work positioning**: GCR/DoG are independent convergent arrivals
   at structural-only constraint; the TypeOracle gap is shared by the whole
   paradigm, not one paper's oversight.

## 6. Efficiency Instrumentation (required before any further GPU run)

Every condition must log: trie node count, mask-build time, decode wall-clock,
tokens/s, peak GPU memory, and path counts before/after filtering. Without
these the tripartite hypothesis is a described property, not a measured result.

## 7. T3 vs. Approach-3 Numbers (reconciliation)

These are **different experiments**, not a bookkeeping error:

- **T3 (−6.3pp)**: selection-level, post-hoc. The TypeOracle type gate applied
  to the terminals of the *frozen* GCR k=10 beam outputs, 300 questions, scored
  by rank-1 official eval. T0 (77.67%) is the same frozen beam scored at
  rank-1 (the 89% headline scores the whole beam; T0 scores only the top
  answer).
- **Approach-3 / v1 (−1pp WebQSP, −4pp CWQ)**: decode-time. The same gates
  applied to the trie *before* a fresh decode, 100 questions, beam k=5.

One sentence in the paper reconciles them: "T3 is the deployed gate evaluated
post-hoc on a frozen k=10 beam; the −1/−4pp figures are the same gate applied
pre-decode on a fresh k=5 decode."

## 8. Thesis Statement v2 (current working wording)

> Hard constraints guarantee soundness; semantic relevance decides where to
> spend the search. We separate the two roles relevance can play inside
> trie-constrained decoding: **ordering** (re-ranking the candidate set, zero
> false negatives by construction, an accuracy-only mechanism bounded by the
> E1 oracle ceiling of +8.0pp) and **budgeting** (relevance-bounded tries, an
> efficiency mechanism that trades a small, empirically swept false-negative
> rate for trie size and latency). We show the ordering gain is real but
> requires a trained relevance signal (zero-shot semantic similarity is worse
> than the decoder's implicit beam order), and we characterize the budgeting
> tradeoff with a recall(k)/Hits@1(k)/latency sweep that exposes exactly where
> removal begins to cost accuracy.

The v1/v2/adaptive-budget results remain **controls**: they establish that
unprincipled removal (coarse gates, DFS-ordered truncation) sits on the bad
end of the tradeoff curve this thesis maps.
