"""
type_oracle.py
==============
Purely symbolic type oracle using the Freebase ontology schema.

Entity types are extracted from subgraph type triples when available.
Relation ranges use curated metadata or an independently supplied schema;
candidate edges do not define the schema used to judge themselves.
Question-derived terminal types are heuristic. Missing evidence passes.
Compatibility does not establish relevance or guarantee answer correctness.
The oracle itself requires no embeddings or model dependencies.

Usage
-----
oracle = TypeOracle.from_graph(data["graph"])
answer_types = oracle.infer_answer_types(data["question"])
for each candidate path hop:
    oracle.is_admissible(relation, tail_entity, answer_types, hop, max_hop)
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Human-readable Freebase type constants
# (Extracted from common.topic.notable_types in the WebQSP subgraphs)
# ---------------------------------------------------------------------------

_PERSON_TYPES: FrozenSet[str] = frozenset(
    {
        "Person",
        "Deceased Person",
        "Politician",
        "Musical Artist",
        "Author",
        "Academic",
        "Film director",
        "Film actor",
        "Inventor",
        "Military Person",
        "Religious Leader",
        "TV Actor",
        "Professional Athlete",
        "Olympic athlete",
        "Singer",
        "Composer",
    }
)

_LOCATION_TYPES: FrozenSet[str] = frozenset(
    {
        "Location",
        "Country",
        "City/Town/Village",
        "US State",
        "Administrative Division",
        "US County",
        "Place of interment",
    }
)

_ORGANIZATION_TYPES: FrozenSet[str] = frozenset(
    {
        "Organization",
        "Government Agency",
        "Educational Institution",
        "College/University",
        "School",
        "Sports Team",
        "Sports Facility",
        "Company",
        "Venue",
    }
)

_CREATIVE_WORK_TYPES: FrozenSet[str] = frozenset(
    {
        "Film",
        "Book",
        "Musical Recording",
        "Musical Album",
        "TV Program",
        "TV Series",
        "TV Season",
        "Written Work",
        "Composition",
        "Play",
    }
)

_DATE_TYPES: FrozenSet[str] = frozenset(
    {
        "Date/Time",
    }
)

_LANGUAGE_TYPES: FrozenSet[str] = frozenset(
    {
        "Human Language",
    }
)

_AWARD_TYPES: FrozenSet[str] = frozenset(
    {
        "Award",
        "Award honor",
    }
)

_PROFESSION_TYPES: FrozenSet[str] = frozenset(
    {
        "Profession",
    }
)

_GENRE_TYPES: FrozenSet[str] = frozenset(
    {
        "TV Genre",
        "Music Genre",
        "Musical genre",
        "Film genre",
        "Literary Genre",
        "Media Genre",
    }
)


# ---------------------------------------------------------------------------
# Answer type inference from question words
# ---------------------------------------------------------------------------

ANSWER_TYPE_MAP: Dict[str, FrozenSet[str]] = {
    "nationality": _PERSON_TYPES | _LOCATION_TYPES,
    "country": _LOCATION_TYPES,
    "city": _LOCATION_TYPES,
    "location": _LOCATION_TYPES,
    "director": _PERSON_TYPES,
    "actor": _PERSON_TYPES,
    "person": _PERSON_TYPES,
    "who": _PERSON_TYPES,
    "film": _CREATIVE_WORK_TYPES,
    "movie": _CREATIVE_WORK_TYPES,
    "date": _DATE_TYPES,
    "when": _DATE_TYPES,
    "year": _DATE_TYPES,
    "organization": _ORGANIZATION_TYPES,
    "company": _ORGANIZATION_TYPES,
    "language": _LANGUAGE_TYPES,
    "award": _AWARD_TYPES,
    "prize": _AWARD_TYPES,
    "genre": _GENRE_TYPES,
    "sport": frozenset({"Sports Team", "Sport"}),
    "team": frozenset({"Sports Team"}),
    "profession": _PROFESSION_TYPES,
    "job": _PROFESSION_TYPES,
    "occupation": _PROFESSION_TYPES,
}

_QUESTION_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bnationality\b|\bcitizenship\b", re.I), "nationality"),
    (re.compile(r"\bcountry\b|\bnation\b", re.I), "country"),
    (re.compile(r"\bcity\b|\btown\b|\bvillage\b", re.I), "city"),
    (re.compile(r"\blocation\b|\bwhere\b|\bplace\b", re.I), "location"),
    (re.compile(r"\bdirector\b|\bdirected by\b", re.I), "director"),
    (re.compile(r"\bactor\b|\bstarred\b|\bplayed by\b", re.I), "actor"),
    (re.compile(r"\bwho\b", re.I), "who"),
    (re.compile(r"\bfilm\b|\bmovie\b", re.I), "film"),
    (re.compile(r"\bwhen\b|\bdate\b|\byear\b", re.I), "date"),
    (re.compile(r"\baward\b|\bpriz\b|\bhonor\b", re.I), "award"),
    (re.compile(r"\blanguage\b|\bspoken\b|\bspeak\b", re.I), "language"),
    (re.compile(r"\bgenre\b|\bstyle\b", re.I), "genre"),
    (re.compile(r"\bteam\b|\bclub\b", re.I), "team"),
    (re.compile(r"\bsport\b", re.I), "sport"),
    (re.compile(r"\bcompany\b|\bbusiness\b|\bcorporation\b", re.I), "company"),
    (re.compile(r"\borganization\b|\binstitution\b", re.I), "organization"),
    (re.compile(r"\bprofession\b|\bjob\b|\boccupation\b", re.I), "profession"),
    (re.compile(r"\bwhat.*profession|what.*do\b", re.I), "profession"),
]


# ---------------------------------------------------------------------------
# Relation schema: domain and range constraints
# ---------------------------------------------------------------------------
# Key: Freebase relation ID (e.g., "people.person.place_of_birth")
# Values: human-readable type names that appear in the subgraph

_RELATION_SCHEMA: Dict[str, Dict[str, FrozenSet[str]]] = {
    # People
    "people.person.nationality": {
        "domain": _PERSON_TYPES,
        "range": _LOCATION_TYPES,
    },
    "people.person.place_of_birth": {
        "domain": _PERSON_TYPES,
        "range": _LOCATION_TYPES,
    },
    "people.person.profession": {
        "domain": _PERSON_TYPES,
        "range": _PROFESSION_TYPES,
    },
    "people.person.gender": {
        "domain": _PERSON_TYPES,
        "range": frozenset({"Gender"}),
    },
    "people.person.children": {
        "domain": _PERSON_TYPES,
        "range": _PERSON_TYPES,
    },
    "people.person.parents": {
        "domain": _PERSON_TYPES,
        "range": _PERSON_TYPES,
    },
    "people.person.spouse_s": {
        "domain": _PERSON_TYPES,
        "range": _PERSON_TYPES,
    },
    "people.deceased_person.place_of_death": {
        "domain": frozenset({"Deceased Person"}),
        "range": _LOCATION_TYPES,
    },
    "people.person.education": {
        "domain": _PERSON_TYPES,
        "range": frozenset({"Education"}),
    },
    "people.person.languages": {
        "domain": _PERSON_TYPES,
        "range": _LANGUAGE_TYPES,
    },
    "people.ethnicity.people": {
        "domain": frozenset({"Ethnicity"}),
        "range": _PERSON_TYPES,
    },
    # Film / TV
    "film.film.directed_by": {
        "domain": _CREATIVE_WORK_TYPES,
        "range": _PERSON_TYPES,
    },
    "film.film.starring": {
        "domain": _CREATIVE_WORK_TYPES,
        "range": _PERSON_TYPES,
    },
    "film.performance.actor": {
        "domain": frozenset({"Film performance"}),
        "range": _PERSON_TYPES,
    },
    "film.film.country": {
        "domain": _CREATIVE_WORK_TYPES,
        "range": _LOCATION_TYPES,
    },
    "film.film.language": {
        "domain": _CREATIVE_WORK_TYPES,
        "range": _LANGUAGE_TYPES,
    },
    "film.film.genre": {
        "domain": _CREATIVE_WORK_TYPES,
        "range": _GENRE_TYPES,
    },
    # Broadcast/TV
    "tv.tv_program.country_of_origin": {
        "domain": frozenset({"TV Program"}),
        "range": _LOCATION_TYPES,
    },
    "tv.tv_program.genre": {
        "domain": frozenset({"TV Program"}),
        "range": _GENRE_TYPES,
    },
    "tv.tv_program.languages": {
        "domain": frozenset({"TV Program"}),
        "range": _LANGUAGE_TYPES,
    },
    # Location
    "location.location.containedby": {
        "domain": _LOCATION_TYPES,
        "range": _LOCATION_TYPES,
    },
    "location.location.contains": {
        "domain": _LOCATION_TYPES,
        "range": _LOCATION_TYPES,
    },
    "location.country.capital": {
        "domain": _LOCATION_TYPES,
        "range": _LOCATION_TYPES,
    },
    "location.country.languages_spoken": {
        "domain": _LOCATION_TYPES,
        "range": _LANGUAGE_TYPES,
    },
    "location.country.administrative_divisions": {
        "domain": _LOCATION_TYPES,
        "range": _LOCATION_TYPES,
    },
    "location.country.form_of_government": {
        "domain": _LOCATION_TYPES,
        "range": frozenset({"Form of government"}),
    },
    "location.country.currency_used": {
        "domain": _LOCATION_TYPES,
        "range": frozenset({"Currency"}),
    },
    # Organization
    "organization.organization.headquarters": {
        "domain": _ORGANIZATION_TYPES,
        "range": _LOCATION_TYPES,
    },
    "organization.organization.founders": {
        "domain": _ORGANIZATION_TYPES,
        "range": _PERSON_TYPES,
    },
    "organization.organization.place_founded": {
        "domain": _ORGANIZATION_TYPES,
        "range": _LOCATION_TYPES,
    },
    # Government
    "government.politician.government_positions_held": {
        "domain": _PERSON_TYPES,
        "range": frozenset({"Government Position Held"}),
    },
    "government.politician.party": {
        "domain": _PERSON_TYPES,
        "range": frozenset({"Political Party"}),
    },
    # Sports
    "sports.pro_athlete.teams": {
        "domain": frozenset({"Professional Athlete"}),
        "range": frozenset({"Sports Team", "Sports Team Roster"}),
    },
    "sports.sports_team.sport": {
        "domain": frozenset({"Sports Team"}),
        "range": frozenset({"Sport"}),
    },
    # Music
    "music.artist.genre": {
        "domain": frozenset({"Musical Artist"}),
        "range": _GENRE_TYPES,
    },
    "music.composition.composer": {
        "domain": frozenset({"Composition"}),
        "range": _PERSON_TYPES,
    },
    # Award
    "award.award_honor.award_winner": {
        "domain": _AWARD_TYPES,
        "range": _PERSON_TYPES,
    },
    "award.award_honor.honored_for": {
        "domain": _AWARD_TYPES,
        "range": _CREATIVE_WORK_TYPES,
    },
    # Book
    "book.written_work.author": {
        "domain": frozenset({"Written Work", "Book"}),
        "range": _PERSON_TYPES,
    },
    "book.written_work.original_language": {
        "domain": frozenset({"Written Work", "Book"}),
        "range": _LANGUAGE_TYPES,
    },
}


# ---------------------------------------------------------------------------
# Schema predicate detection (for auto-mining)
# ---------------------------------------------------------------------------
# These predicates are Freebase schema/metadata, not data relations that
# carry entity-to-entity connectivity.  We skip them when mining relation
# domain/range from the graph.

_SCHEMA_PREDICATES: FrozenSet[str] = frozenset({
    "common.topic.notable_types",
    "freebase.type_hints.included_types",
    "freebase.type_profile.strict_included_types",
    "rdf-schema#domain",
    "rdf-schema#range",
    "type.property.expected_type",
    "type.property.schema",
    "type.type.properties",
    "type.type.expected_by",
    "type.type.domain",
    "freebase.type_profile.published",
    "freebase.type_profile.kind",
    "freebase.type_profile.equivalent_topic",
    "freebase.equivalent_topic.equivalent_type",
    "freebase.type_kind.types",
    "freebase.type_profile.tasks",
    "freebase.valuenotation.is_reviewed",
    "freebase.valuenotation.has_value",
})


def _is_schema_predicate(r: str) -> bool:
    """Return True if *r* is a Freebase schema/metadata predicate (not a data relation)."""
    if r in _SCHEMA_PREDICATES:
        return True
    if r.startswith("type."):
        return True
    if r.startswith("base.") and "schema" in r:
        return True
    return False


# ---------------------------------------------------------------------------
# TypeOracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateDecision:
    """Inspectable outcome of one semantic gate."""

    admit: bool
    active: bool
    source: str
    reason: str
    expected_types: FrozenSet[str] = frozenset()
    entity_types: FrozenSet[str] = frozenset()


class TypeOracle:
    """
    Purely symbolic type oracle using the Freebase ontology schema.

    Relation domain/range evidence is independent of the candidate subgraph:
      1. Hand-curated ``_RELATION_SCHEMA`` (38 relations, high precision)
      2. Optional externally learned schema, which overrides curated entries

    Candidate edges are never used to infer the schema that judges them.

    Usage
    -----
    oracle = TypeOracle.from_graph(data["graph"])
    oracle.is_admissible(relation, tail_entity, answer_types, hop, max_hop)
    """

    def __init__(
        self,
        entity_type_map: Dict[str, FrozenSet[str]] | None = None,
        relation_schema: Dict[str, Dict[str, FrozenSet[str]]] | None = None,
        schema_sources: Dict[str, str] | None = None,
        hard_type_gate: bool = True,
    ):
        self._entity_types: Dict[str, FrozenSet[str]] = entity_type_map or {}
        if relation_schema is None:
            self._schema = dict(_RELATION_SCHEMA)
            default_source = "curated"
        else:
            self._schema = relation_schema
            default_source = "external"
        self._schema_sources = schema_sources or {
            relation: default_source for relation in self._schema
        }
        self._hard_type_gate = hard_type_gate

    # ------------------------------------------------------------------
    # Construction from raw graph
    # ------------------------------------------------------------------

    @classmethod
    def from_graph(
        cls,
        graph_triples: List[List[str]],
        relation_schema: Dict[str, Dict[str, FrozenSet[str]]] | None = None,
        hard_type_gate: bool = True,
    ) -> "TypeOracle":
        """
        Build a TypeOracle from a Freebase subgraph.

        Extracts:
          - Entity types from ``common.topic.notable_types`` triples
          - Entity type aliases from ``freebase.type_hints.included_types``
          - Relation domain/range from the built-in curated schema plus an
            optional schema learned from independent training data

        Parameters
        ----------
        graph_triples : list of [head, relation, tail]
            The raw graph from dataset["graph"]
        """
        frozen = cls._entity_types_from_graph(graph_triples)

        independent_schema = dict(_RELATION_SCHEMA)
        schema_sources = {relation: "curated" for relation in independent_schema}
        if relation_schema:
            independent_schema.update(relation_schema)
            schema_sources.update({relation: "external" for relation in relation_schema})

        return cls(
            entity_type_map=frozen,
            relation_schema=independent_schema,
            schema_sources=schema_sources,
            hard_type_gate=hard_type_gate,
        )

    @staticmethod
    def _entity_types_from_graph(
        graph_triples: List[List[str]],
    ) -> Dict[str, FrozenSet[str]]:
        entity_types: Dict[str, Set[str]] = defaultdict(set)
        for head, relation, tail in graph_triples:
            if relation == "common.topic.notable_types":
                entity_types[head].add(tail)
            elif relation in {
                "freebase.type_hints.included_types",
                "freebase.type_profile.strict_included_types",
            } and tail != "Topic":
                entity_types[head].add(tail)
        return {entity: frozenset(types) for entity, types in entity_types.items()}

    @classmethod
    def learn_relation_schema(
        cls,
        training_graphs: Iterable[List[List[str]]],
        min_support: int = 3,
    ) -> Dict[str, Dict[str, FrozenSet[str]]]:
        """Learn a conservative relation schema from training graphs only.

        A type enters a relation's domain or range only after appearing on at
        least ``min_support`` distinct training edges. This schema must be
        supplied separately to ``from_graph`` at evaluation time; the graph
        being decoded is never included here.
        """
        if min_support < 1:
            raise ValueError("min_support must be at least one")

        counts: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(
            lambda: {"domain": defaultdict(int), "range": defaultdict(int)}
        )
        for graph_triples in training_graphs:
            entity_types = cls._entity_types_from_graph(graph_triples)
            for head, relation, tail in graph_triples:
                if _is_schema_predicate(relation):
                    continue
                for type_name in entity_types.get(head, frozenset()):
                    counts[relation]["domain"][type_name] += 1
                for type_name in entity_types.get(tail, frozenset()):
                    counts[relation]["range"][type_name] += 1

        return {
            relation: {
                field: frozenset(
                    type_name
                    for type_name, count in values.items()
                    if count >= min_support
                )
                for field, values in fields.items()
            }
            for relation, fields in counts.items()
        }

    # ------------------------------------------------------------------
    # Entity type access
    # ------------------------------------------------------------------

    def get_types(self, entity_name: str) -> FrozenSet[str]:
        """Return the known Freebase types for an entity."""
        return self._entity_types.get(entity_name, frozenset())

    # ------------------------------------------------------------------
    # Answer type inference from question (regex) + KG fallback
    # ------------------------------------------------------------------

    def infer_answer_types(self, question: str) -> FrozenSet[str]:
        """
        Infer expected answer types from the question string.

        Returns frozenset of human-readable type strings.
        Returns empty set (unconstrained) if no pattern matches.
        """
        q = self._normalize_question(question)
        matched: Set[str] = set()

        for pattern, type_key in _QUESTION_PATTERNS:
            if pattern.search(q):
                matched.update(ANSWER_TYPE_MAP.get(type_key, frozenset()))

        return frozenset(matched)

    @staticmethod
    def _normalize_question(question: str) -> str:
        """Mask quoted entity mentions to avoid matching on them."""
        q = re.sub(r'"[^"]+"', " [ent] ", question)
        q = re.sub(r"'[^']+'", " [ent] ", q)
        return q

    # ------------------------------------------------------------------
    # Answer type inference from KG (no regex, no NLU)
    # ------------------------------------------------------------------

    def infer_answer_types_from_paths(
        self,
        paths: List[List[Tuple[str, str, str]]],
    ) -> FrozenSet[str]:
        """
        Infer answer types purely from the KG — no regex, no NLU.

        Uses the entity types of all terminal entities in the candidate
        *paths*.  This naturally reflects what types of answers are
        reachable from the topic entities via the KG schema.

        This is used as a fallback when ``infer_answer_types()`` returns
        empty.  Because it relies on actual KG entities (not question
        wording), it's robust to unusual question phrasing.

        Parameters
        ----------
        paths : list of list of (head, relation, tail) tuples
            Candidate KG paths (e.g., from DFS).

        Returns
        -------
        frozenset of human-readable type strings.
        """
        answer_types: Set[str] = set()
        for path in paths:
            terminal = path[-1][2]
            etypes = self._entity_types.get(terminal, frozenset())
            answer_types.update(etypes)
        return frozenset(answer_types)

    # ------------------------------------------------------------------
    # Gate 1: Answer type gate (terminal hop only)
    # ------------------------------------------------------------------

    def type_decision(
        self,
        entity_name: str,
        answer_types: FrozenSet[str],
        hop: int,
        max_hop: int,
    ) -> GateDecision:
        """Return the terminal-type signal and the configured hard action."""
        if hop < max_hop:
            return GateDecision(True, False, "none", "intermediate_hop")
        if not answer_types:
            return GateDecision(True, False, "none", "missing_answer_types")

        entity_types = self._entity_types.get(entity_name, frozenset())
        if not entity_types:
            return GateDecision(
                True,
                False,
                "question_type",
                "missing_entity_types",
                expected_types=answer_types,
            )

        compatible = bool(entity_types & answer_types)
        if compatible:
            return GateDecision(
                True,
                True,
                "question_type",
                "compatible_types",
                expected_types=answer_types,
                entity_types=entity_types,
            )
        return GateDecision(
            not self._hard_type_gate,
            True,
            "question_type",
            "incompatible_types" if self._hard_type_gate else "incompatible_types_soft",
            expected_types=answer_types,
            entity_types=entity_types,
        )

    def type_gate(
        self,
        entity_name: str,
        answer_types: FrozenSet[str],
        hop: int,
        max_hop: int,
    ) -> bool:
        """
        Check entity type compatibility at the terminal hop.

        At intermediate hops: always allow.
        At terminal hop: allow if entity's types intersect answer_types.
        If entity has no recorded types: allow (conservative).
        If answer_types is empty (no pattern matched): allow.
        """
        return self.type_decision(entity_name, answer_types, hop, max_hop).admit

    # ------------------------------------------------------------------
    # Gate 2: Property range gate
    # ------------------------------------------------------------------

    def range_decision(self, relation: str, tail_entity: str) -> GateDecision:
        """Return an inspectable conservative range decision."""
        rel_schema = self._schema.get(relation)
        if rel_schema is None:
            return GateDecision(True, False, "none", "missing_relation_schema")

        source = self._schema_sources.get(relation, "external")
        range_types = rel_schema.get("range", frozenset())
        if not range_types:
            return GateDecision(True, False, source, "missing_range_types")

        entity_types = self._entity_types.get(tail_entity, frozenset())
        if not entity_types:
            return GateDecision(
                True,
                False,
                source,
                "missing_entity_types",
                expected_types=range_types,
            )

        admit = bool(entity_types & range_types)
        return GateDecision(
            admit,
            True,
            source,
            "compatible_types" if admit else "incompatible_types",
            expected_types=range_types,
            entity_types=entity_types,
        )

    def range_gate(self, relation: str, tail_entity: str) -> bool:
        """
        Check whether tail_entity's type is compatible with the
        relation's declared range.

        Checks independent evidence in order:
          1. Hand-curated ``_RELATION_SCHEMA`` (38 relations, authoritative)
          2. An optional schema learned from a disjoint training split

        Returns True if:
          - relation not in any known schema (conservative)
          - tail entity has no recorded types (conservative)
          - tail entity types intersect the relation's range
        """
        return self.range_decision(relation, tail_entity).admit

    # ------------------------------------------------------------------
    # Combined admission check
    # ------------------------------------------------------------------

    def is_admissible(
        self,
        relation: str,
        tail_entity: str,
        answer_types: FrozenSet[str],
        hop: int,
        max_hop: int,
    ) -> bool:
        """
        Full symbolic admission check for a candidate edge.

        A candidate (relation, tail_entity) is admitted iff it
        passes ALL active gates.

        This replaces the product cosine score entirely.
        No embeddings, no forward passes, no threshold tuning.
        """
        # Gate 1: answer type constraint at terminal hop
        if not self.type_gate(tail_entity, answer_types, hop, max_hop):
            return False

        # Gate 2: property range constraint
        if not self.range_gate(relation, tail_entity):
            return False

        return True

    def audit_paths(
        self,
        paths: List[List[Tuple[str, str, str]]],
        gold_entities: Set[str],
        answer_types: FrozenSet[str],
    ) -> dict:
        """Measure independent and combined gate effects on candidate paths."""
        n_gold = sum(
            1 for path in paths if path and path[-1][2] in gold_entities
        )
        counts = {
            "range": {"blocked_paths": 0, "blocked_gold_paths": 0},
            "type": {"blocked_paths": 0, "blocked_gold_paths": 0},
            "combined": {"blocked_paths": 0, "blocked_gold_paths": 0},
        }
        range_by_source: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"blocked_paths": 0, "blocked_gold_paths": 0}
        )
        soft_type_mismatches = 0
        soft_type_gold_mismatches = 0

        for path in paths:
            if not path:
                continue
            is_gold = path[-1][2] in gold_entities
            range_blocks = []
            for _, relation, tail in path:
                decision = self.range_decision(relation, tail)
                if not decision.admit:
                    range_blocks.append(decision)

            type_decision = self.type_decision(
                path[-1][2], answer_types, len(path), len(path)
            )
            range_blocked = bool(range_blocks)
            type_blocked = not type_decision.admit
            type_mismatch = type_decision.reason.startswith("incompatible_types")

            if range_blocked:
                counts["range"]["blocked_paths"] += 1
                counts["range"]["blocked_gold_paths"] += int(is_gold)
                for source in {decision.source for decision in range_blocks}:
                    range_by_source[source]["blocked_paths"] += 1
                    range_by_source[source]["blocked_gold_paths"] += int(is_gold)
            if type_blocked:
                counts["type"]["blocked_paths"] += 1
                counts["type"]["blocked_gold_paths"] += int(is_gold)
            if range_blocked or type_blocked:
                counts["combined"]["blocked_paths"] += 1
                counts["combined"]["blocked_gold_paths"] += int(is_gold)
            if type_mismatch and not type_blocked:
                soft_type_mismatches += 1
                soft_type_gold_mismatches += int(is_gold)

        for gate_counts in counts.values():
            gate_counts["gold_fnr"] = round(
                gate_counts["blocked_gold_paths"] / max(1, n_gold), 6
            )
        for source_counts in range_by_source.values():
            source_counts["gold_fnr"] = round(
                source_counts["blocked_gold_paths"] / max(1, n_gold), 6
            )

        return {
            "n_paths": len(paths),
            "n_gold_paths": n_gold,
            **counts,
            "range_by_source": dict(range_by_source),
            "soft_type_mismatch_paths": soft_type_mismatches,
            "soft_type_mismatch_gold_paths": soft_type_gold_mismatches,
        }


# ---------------------------------------------------------------------------
# SIR type component helper
# ---------------------------------------------------------------------------


def compute_type_irrelevance(
    paths: List[tuple],
    oracle: TypeOracle,
    answer_types: FrozenSet[str],
    max_hop: int,
) -> float:
    """
    Compute SIR*_type for a set of candidate paths.

    SIR*_type = fraction of paths whose terminal entity type
    is incompatible with the inferred answer types.
    """
    if not paths or not answer_types:
        return 0.0

    n_irrelevant = 0
    for path in paths:
        terminal = path[-1]
        terminal_name = (
            terminal if isinstance(terminal, str) else terminal.get("id", "")
        )
        if not oracle.type_gate(terminal_name, answer_types, max_hop, max_hop):
            n_irrelevant += 1

    return n_irrelevant / len(paths)
