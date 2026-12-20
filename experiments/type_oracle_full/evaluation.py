"""Answer-only metrics, preserving the decoder's returned hypothesis order."""

import re

from src.utils.qa_utils import eval_hit, normalize


def extract_answer(completion, mode):
    """Read an explicit answer, or the terminal of a v2 path-only output.

    Unparseable completions count as misses; they never promote a later beam
    to rank 1. Matching uses the repository's normalized substring evaluator.
    """
    marker = re.search(r"(?:#\s*|(?:^|\n)[ \t]*)Answer:[ \t]*", completion, re.IGNORECASE)
    if marker:
        return completion[marker.end():].split("\n#", 1)[0].strip()
    if mode in ("DCA_v2_Dynamic", "DCA_v2_NoGates"):
        path = re.fullmatch(r"\s*<PATH>(.*?)</PATH>\s*", completion, re.DOTALL)
        if path and "->" in path[1]:
            return path[1].rsplit("->", 1)[1].strip()
    return ""


def compute_answer_metrics(records):
    """Return percentages over all supplied records, including empty outputs.

    A string is one hypothesis; a list retains decoder order and duplicates.
    Beam success means any returned hypothesis has a matching extracted answer,
    not that every gold answer was recovered. No fixed beam width is assumed.
    """
    rank1_hits = beam_hits = missing_first = missing_gold = 0
    for record in records:
        prediction = record.get("prediction") or []
        beams = [prediction] if isinstance(prediction, str) else prediction
        answers = [extract_answer(beam, record.get("mode")) for beam in beams]
        gold = [answer for answer in record.get("ground_truth", []) if normalize(answer)]
        missing_gold += not gold
        missing_first += not answers or not answers[0]
        matches = [bool(answer) and bool(gold) and bool(eval_hit(answer, gold))
                   for answer in answers]
        rank1_hits += bool(matches) and matches[0]
        beam_hits += any(matches)
    n = len(records)
    return {
        "evaluation_version": 2,
        "rank1_answer_hits": rank1_hits,
        "rank1_answer_hit_pct": round(100 * rank1_hits / max(1, n), 1),
        "beam_answer_hits": beam_hits,
        "beam_answer_hit_pct": round(100 * beam_hits / max(1, n), 1),
        "n_missing_rank1_answer": missing_first,
        "n_missing_gold": missing_gold,
    }
