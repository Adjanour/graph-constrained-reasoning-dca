# Repairing DCA-Trie v2: a global-beam TypeOracle decoder

## Decision

Do **not** tune the current hop-by-hop implementation.  It changes the
probability objective, the stopping rule, and the output language at the same
time as it makes the graph constraint dynamic.  Replace it with a stateful
constraint used by one global beam search.  This is the design already
prototyped by the lazy constraint (v3); a well-formed-chain variant can retain
DoG's ability to revisit any previously mentioned entity.

If an explicitly step-wise reproduction of DoG is wanted, use a custom or
batched *global* triplet-beam loop.  It must never compare scores returned by
separate `generate()` calls as though they came from one beam search.

## What the primary sources actually do

**GCR.** Luo et al. build one question-specific trie from KG paths and pass it
to one constrained `generate()` call.  The paper defines the selected set as
the top paths under the complete-sequence probability, and says beam search
generates the paths and hypotheses in one call.  The public implementation
constructs a `MarisaTrie` over every enumerated path and injects one
`prefix_allowed_tokens_fn` into Hugging Face generation. [GCR paper,
pp. 4--5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/luo25t/luo25t.pdf)
and [official code](https://github.com/RManLuo/graph-constrained-reasoning/blob/main/src/llms/graph_constrained_decoding_model.py).

**DoG.** Li et al. do use a dynamic, candidate-specific graph, but Algorithm 1
does not greedily advance a single path.  For every candidate chain, it emits
triplet candidates, adds each triplet score to that chain's score, then retains
the globally top `bs` chains.  The paper defines a chain score as the
cumulative sum of triplet log probabilities and says it retains the triplet
chains with the highest chain scores.  Its candidate graph expands with every
KG triplet incident to either endpoint of a chosen triple, so a later triple
can attach to any previously visited/query entity. [DoG paper, pp. 4--5 and
Algorithm 1, p. 16](https://aclanthology.org/2025.acl-long.1186.pdf).

This corrects an important interpretation in the existing DoG note: DoG is
dynamic **and** globally ranked.  A per-candidate graph is not a license to
run independent local searches and add their final normalised scores.

## Why the current v2 fails

The following are code-level facts, not conclusions inferred from the result
table.

1. It calls `model.generate()` separately for each surviving parent beam
   (`decoding.py:301--373`).  Each call has a newly created local beam search
   (`:352--362`).
2. It ranks the resulting paths using `res.sequences_scores` and adds one such
   score per hop (`:396--412`).  Hugging Face sequence scores are generation
   scores subject to that call's beam configuration and length-penalty
   convention.  A sum of separately returned segment scores is not the stated
   GCR/DoG cumulative token log probability.  It also makes score comparison
   depend on independently constructed local supports.
3. The Python `for hop in range(1, max_hops + 1)` controls path length
   (`:294`), while every local trie contains a complete one-hop fragment.
   Consequently the model cannot choose to stop after a valid early answer,
   unlike GCR's path trie or DoG's terminal-chain handling.
4. `head_pool` permits a triple from any old entity (`:303--310`), consistent
   with DoG's graph semantics.  But `accumulated_path` serializes the result as
   a *linear* path by discarding the new triple's head (`:390--405`).  If the
   selected triple returns to an earlier entity, the text no longer represents
   the graph transition whose state was scored.
5. An empty trie lookup in the shared GCR wrapper returns the entire vocabulary
   (`src/graph_constrained_decoding.py:41--46`).  That fallback avoids a crash,
   but it is incompatible with a strict constrained decoder: a dead-end must
   retire its candidate, never silently become unconstrained.

Disabling TypeOracle gates did not recover v2, which is consistent with these
mechanism failures being independent of semantic pruning.

## Proposed architecture: TypeOracle Global-State Constraint

Represent decoding as one prefix-conditioned language and let the ordinary
beam search rank all token continuations:

\[
C(y_{<t}) \subseteq V, \qquad
\log P(y_{1:t}\mid q)=\sum_{i=1}^{t}\log P_C(y_i\mid y_{<i},q).
\]

`P_C` is the LLM distribution after masking to the valid tokens returned by
`C`.  The mask is allowed to differ by prefix; that is normal constrained
decoding.  The important property is that every live prefix competes in the
same decoder invocation and its score is an accumulated token score under this
one objective.

At a completed triple boundary, recover a state keyed by the token prefix:

```text
State = (rendered_chain, visited_entities, current_depth, terminal_entity)
```

For a linear-path version, `visited_entities` is optional and the next head is
the terminal entity.  For a DoG-compatible version, it is the candidate graph
state: valid next triples are incident to any entity in `visited_entities`.
Each candidate triple is rendered as an explicit triple, for example
`2. < old-head -> relation -> tail >`; it is never concatenated as though
`old-head` were the preceding tail.  This makes the written sequence, graph
state, and scoring state agree.

At each state boundary the constraint provides:

* tokens for every range-gate-admissible outgoing triple;
* a `</PATH>` continuation when the terminal entity passes the TypeOracle
  answer-type gate; and
* no continuation when the depth budget is exhausted and closing is illegal.

The last case retires that beam.  It must not return the whole vocabulary.
Token candidates must be constructed from canonical token IDs, and overlapping
token prefixes must union valid continuations from all matching anchors.  The
current `LazyGraphConstraint` documents and tests this non-prefix-free case.

### Implementation choices

**Recommended: extend v3/v4, do not revive the old v2 loop.**  Keep one
`model.generate()` call and expose `get(prefix_ids) -> allowed_ids` to the
existing GCR wrapper.  `LazyGraphConstraint` already gives the global linear
path form.  `WellFormedChainConstraint` already gives the DoG-style explicit
triple form and per-chain head pool.  The implementation work is to make the
TypeOracle policy conservative and measurable, not to add another nested
beam-search loop.

**If reproducing DoG step-wise is essential:** maintain a single global pool
of `(text, graph_state, cumulative_raw_logprob, token_count)`.  Expand every
parent, add raw masked token log probabilities for each emitted triple,
globally select the top `B` children, and only then advance the next step.  A
custom token-level loop is clearest; a batched expansion is acceptable only if
it preserves the same per-child state and exact transition scores.  Report
length normalisation, if any, as a deliberate final-ranking rule; do not use
per-call `sequences_scores` as an approximation.

## TypeOracle redesign inside this architecture

The current hard terminal type gate can remove valid paths.  Its role should
be split by confidence rather than applied indiscriminately.

| Decision | Constraint action | Evaluation role |
|---|---|---|
| Range/type metadata absent or ambiguous | admit edge/stop | preserves recall |
| Strong schema contradiction | hard-prune | measure gold-path FNR |
| Plausible but uncertain type/relation match | retain; add a bounded ranking feature | accuracy mechanism, zero pruning FNR |

This turns TypeOracle into a *soundness-preserving controller*: structural KG
membership remains hard, only high-confidence semantic contradictions remove
routes, and softer relevance changes beam ordering or a separately measured
budget.  A learned scorer may rank complete prefixes or decide an explicit
top-k budget, but it must be evaluated against frozen GCR order before it is
allowed to prune.

## Required validation before a full paid run

1. **Ungated language control.** For the linear global-state constraint,
   prove equality with the static GCR trie at the chosen hop bound.  For the
   well-formed-chain grammar, prove every emitted triple is incident to the
   beam's recorded candidate graph and every rendered chain can be replayed.
2. **Score audit.** On a tiny fixed graph, enumerate all complete sequences and
   compare their manually summed masked token log probabilities with decoder
   order.  Verify that one global beam can retain a child from any parent.
3. **Stopping audit.** Include a one-hop gold answer where `max_hops > 1` and
   verify `</PATH>` is available and selected without forced continuation.
4. **TypeOracle audit.** Report gold-path recall/FNR by gate and by confidence
   bucket, plus rank-1 answer hit, any-beam answer hit, candidates
   materialised, trie/mask time, tokens/s, and peak memory.
5. **Ablations.** Compare static GCR, global-state ungated, global-state
   TypeOracle, and (only if implemented) DoG-grammar ungated/gated on identical
   examples and generation settings.

The first result to seek is calibration, not an accuracy claim: the ungated
global linear version should reproduce the static baseline within sampling
noise.  If it does not, semantic-gate results are not interpretable.

## Scope and thesis value

This is a substantive research direction: it tests whether semantic
constraints can reduce search without sacrificing the globally coherent
decoding objective that made GCR strong.  It also gives a clean result either
way.  If conservative TypeOracle policies retain accuracy while reducing
materialisation, the contribution is a measured efficiency/reliability gain.
If they do not, the controlled global-state ablation establishes that the
limitation is semantic false negatives rather than an artefact of broken v2
search.
