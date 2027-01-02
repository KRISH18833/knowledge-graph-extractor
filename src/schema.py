"""Extraction schema: entity types, relation types, signatures and validation."""

import re
import unicodedata

ENTITY_TYPES = ["Person", "Organisation", "Place", "Product", "Technology", "Event"]

RELATION_TYPES = [
    "founded",
    "works_at",
    "led",
    "acquired",
    "invested_in",
    "located_in",
    "manufactures",
    "invented",
    "competes_with",
    "partner_of",
    "part_of",
    "developed",
    "succeeded_by",
]

# Allowed (subject_type, object_type) pairs for every relation type.
RELATION_SIGNATURES: dict[str, list[tuple[str, str]]] = {
    "founded": [
        ("Person", "Organisation"),
        ("Organisation", "Organisation"),
    ],
    "works_at": [
        ("Person", "Organisation"),
    ],
    "led": [
        ("Person", "Organisation"),
    ],
    "acquired": [
        ("Organisation", "Organisation"),
        ("Person", "Organisation"),
    ],
    "invested_in": [
        ("Person", "Organisation"),
        ("Organisation", "Organisation"),
    ],
    "located_in": [
        ("Organisation", "Place"),
        ("Place", "Place"),
    ],
    "manufactures": [
        ("Organisation", "Product"),
        ("Organisation", "Technology"),
    ],
    "invented": [
        ("Person", "Product"),
        ("Person", "Technology"),
        ("Organisation", "Product"),
        ("Organisation", "Technology"),
    ],
    "competes_with": [
        ("Organisation", "Organisation"),
        ("Product", "Product"),
        ("Technology", "Technology"),
    ],
    "partner_of": [
        ("Organisation", "Organisation"),
    ],
    "part_of": [
        ("Organisation", "Organisation"),
        ("Place", "Place"),
        ("Product", "Product"),
        ("Product", "Technology"),
        ("Technology", "Technology"),
    ],
    "developed": [
        ("Person", "Product"),
        ("Person", "Technology"),
        ("Organisation", "Product"),
        ("Organisation", "Technology"),
    ],
    "succeeded_by": [
        ("Person", "Person"),
        ("Organisation", "Organisation"),
        ("Product", "Product"),
        ("Technology", "Technology"),
    ],
}

# Known extraction errors to drop at validation time. Each tuple is
# (relation, subject_pattern, object_pattern, reason); matching is
# case-insensitive substring matching on the entity_key-normalised names.
KNOWN_BAD_PATTERNS: list[tuple[str, str, str, str]] = [
    ("acquired", "intel", "marvell", "Intel sold XScale to Marvell; direction/relation wrong"),
    ("acquired", "intel", "realsense", "RealSense was spun off, not acquired"),
    ("acquired", "intel", "tower semiconductor", "Intel terminated the Tower acquisition"),
    ("acquired", "sk hynix", "intel", "SK Hynix acquired only Intel's NAND business"),
    ("competes_with", "tsmc", "intel", "Evidence is a market-cap comparison only"),
    ("competes_with", "intel", "transmeta", "Evidence is a licence and lawsuit settlement"),
]


def entity_key(name: str) -> str:
    """Normalise an entity name for matching.

    Lowercases the name, strips punctuation (including Unicode punctuation) and
    collapses whitespace, so ``"Intel Corp."`` and ``"intel corp"`` match.
    """
    lowered = name.lower()
    without_punctuation = "".join(
        ch for ch in lowered if not unicodedata.category(ch).startswith("P")
    )
    return " ".join(without_punctuation.split())


_SELLER_CUE_RE = re.compile(
    r"\b(?:sold|divest(?:ed|s|ing)?|spun[\s-]+off|spin[\s-]+off)\b",
    re.IGNORECASE,
)
_SUCCESSION_CUE_RE = re.compile(
    r"\b(?:handed\s+over|handed\s+the|took\s+over)\b",
    re.IGNORECASE,
)


def _appears_after(text: str, phrase: str, position: int) -> bool:
    """Return whether ``phrase`` occurs in ``text`` after ``position``."""
    needle = phrase.strip().casefold()
    if not needle:
        return False
    return text.casefold().find(needle, position) != -1


def direction_warnings(relations: list[dict]) -> list[str]:
    """Return warnings for relations whose evidence suggests a reversed direction.

    This is a deliberately simple, explainable heuristic and never drops
    relations. It checks two patterns:

    - ``acquired`` evidence containing a whole-word seller cue (``sold``,
      ``divest``/``divested``, ``spun off``, ``spin off``) where the subject does
      not appear after the cue, i.e. the subject is probably the seller rather
      than the buyer.
    - ``succeeded_by`` evidence containing ``handed over``, ``handed the`` or
      ``took over`` where the object does not appear after the cue, i.e. the
      object is probably the predecessor rather than the successor.
    """
    warnings: list[str] = []
    for relation in relations:
        if not isinstance(relation, dict):
            continue
        relation_type = relation.get("relation")
        subject = relation.get("subject")
        obj = relation.get("object")
        evidence = relation.get("evidence")
        if not all(isinstance(value, str) for value in (subject, obj, evidence)):
            continue

        if relation_type == "acquired":
            match = _SELLER_CUE_RE.search(evidence)
            if match and not _appears_after(evidence, subject, match.end()):
                warnings.append(
                    f"Direction warning: {subject!r} -[acquired]-> {obj!r}: "
                    f"evidence uses sale/divestiture wording ({match.group(0)!r}); "
                    "check that the subject is the buyer, not the seller."
                )
        elif relation_type == "succeeded_by":
            match = _SUCCESSION_CUE_RE.search(evidence)
            if match and not _appears_after(evidence, obj, match.end()):
                warnings.append(
                    f"Direction warning: {subject!r} -[succeeded_by]-> {obj!r}: "
                    f"object does not appear after {match.group(0)!r}; check that "
                    "the subject is the predecessor and the object is the successor."
                )
    return warnings


def validate_extraction(data: dict) -> tuple[dict, list[str]]:
    """Validate and clean a raw extraction.

    Drops entities without a non-empty name or with a type outside
    ``ENTITY_TYPES``. Drops relations with an unknown relation type, a subject
    or object that is not among the kept entities, a (subject_type, object_type)
    pair not allowed by ``RELATION_SIGNATURES``, subject and object being the
    same entity, or a relation matching ``KNOWN_BAD_PATTERNS``.

    Returns:
        ``(cleaned, reasons)`` where ``cleaned`` is
        ``{"entities": [...], "relations": [...]}`` and ``reasons`` holds one
        human-readable message per dropped entity or relation.
    """
    reasons: list[str] = []

    if not isinstance(data, dict):
        return {"entities": [], "relations": []}, [
            f"Dropped entire extraction: expected a JSON object, got {type(data).__name__}"
        ]

    raw_entities = data.get("entities", [])
    raw_relations = data.get("relations", [])
    if not isinstance(raw_entities, list):
        reasons.append(
            f"Dropped 'entities': expected a list, got {type(raw_entities).__name__}"
        )
        raw_entities = []
    if not isinstance(raw_relations, list):
        reasons.append(
            f"Dropped 'relations': expected a list, got {type(raw_relations).__name__}"
        )
        raw_relations = []

    # --- Entities -----------------------------------------------------------
    entities: list[dict] = []
    type_by_key: dict[str, str] = {}
    for entity in raw_entities:
        if not isinstance(entity, dict):
            reasons.append(f"Dropped entity {entity!r}: not an object")
            continue

        name = entity.get("name")
        entity_type = entity.get("type")
        if isinstance(name, str):
            name = name.strip()
        if not isinstance(name, str) or not name:
            reasons.append(f"Dropped entity {entity!r}: missing or empty name")
            continue
        if isinstance(entity_type, str):
            entity_type = entity_type.strip()
        if entity_type not in ENTITY_TYPES:
            reasons.append(
                f"Dropped entity {name!r}: unknown entity type {entity_type!r}"
            )
            continue

        entities.append({"name": name, "type": entity_type})
        # First valid occurrence of a name wins when resolving relation types.
        type_by_key.setdefault(entity_key(name), entity_type)

    # --- Relations ----------------------------------------------------------
    relations: list[dict] = []
    for relation in raw_relations:
        if not isinstance(relation, dict):
            reasons.append(f"Dropped relation {relation!r}: not an object")
            continue

        subject = relation.get("subject")
        relation_type = relation.get("relation")
        obj = relation.get("object")
        if isinstance(subject, str):
            subject = subject.strip()
        if isinstance(relation_type, str):
            relation_type = relation_type.strip()
        if isinstance(obj, str):
            obj = obj.strip()

        if not all(isinstance(value, str) and value for value in (subject, relation_type, obj)):
            reasons.append(
                f"Dropped relation {relation!r}: missing subject, relation or object"
            )
            continue

        label = f"{subject!r} -[{relation_type}]-> {obj!r}"

        if relation_type not in RELATION_TYPES:
            reasons.append(
                f"Dropped relation {label}: unknown relation type {relation_type!r}"
            )
            continue

        if entity_key(subject) == entity_key(obj):
            reasons.append(f"Dropped relation {label}: self-relation")
            continue

        subject_type = type_by_key.get(entity_key(subject))
        object_type = type_by_key.get(entity_key(obj))
        if subject_type is None:
            reasons.append(
                f"Dropped relation {label}: subject {subject!r} is not among the kept entities"
            )
            continue
        if object_type is None:
            reasons.append(
                f"Dropped relation {label}: object {obj!r} is not among the kept entities"
            )
            continue

        if (subject_type, object_type) not in RELATION_SIGNATURES[relation_type]:
            reasons.append(
                f"Dropped relation {label}: type pair ({subject_type}, {object_type}) "
                f"is not allowed for {relation_type!r}"
            )
            continue

        subject_key = entity_key(subject)
        object_key = entity_key(obj)
        bad_reason = next(
            (
                reason
                for bad_relation, subject_pattern, object_pattern, reason in KNOWN_BAD_PATTERNS
                if relation_type == bad_relation
                and subject_pattern.lower() in subject_key
                and object_pattern.lower() in object_key
            ),
            None,
        )
        if bad_reason is not None:
            reasons.append(
                f"Dropped relation {label}: known bad pattern ({bad_reason})"
            )
            continue

        evidence = relation.get("evidence", "")
        if not isinstance(evidence, str):
            evidence = "" if evidence is None else str(evidence)
        relations.append(
            {
                "subject": subject,
                "relation": relation_type,
                "object": obj,
                "evidence": evidence.strip(),
            }
        )

    return {"entities": entities, "relations": relations}, reasons
