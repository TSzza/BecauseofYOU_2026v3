from __future__ import annotations

import copy
import hashlib
import re
from collections import defaultdict
from typing import Any


def build_entity_registry(index: dict[str, Any]) -> dict[str, Any]:
    """Build a conservative, ID-first person registry from NLP evidence."""
    entities: dict[str, dict[str, Any]] = {}
    surface_index: dict[str, set[str]] = defaultdict(set)
    profiles = index.get("character_profiles", [])
    resolution = index.get("character_resolution", {})

    for profile in profiles:
        entity_id = str(profile.get("character_id", ""))
        name = str(profile.get("name", "")).strip()
        if not entity_id or not name:
            continue
        forms = _strings([name, *profile.get("surface_forms", [])])
        entity = {
            "entity_id": entity_id,
            "entity_type": "person",
            "canonical_name": name,
            "allowed_surface_forms": forms,
            "contextual_forms": {
                "first_introduction": name,
                "subsequent_reference": name,
            },
            "relationships": copy.deepcopy(profile.get("relationships", [])),
            "source_evidence": copy.deepcopy(profile.get("source_spans", [])),
            "ambiguous_forms": [],
            "forbidden_forms": [],
            "resolution_status": "confirmed",
        }
        entities[entity_id] = entity
        for form in forms:
            surface_index[form].add(entity_id)

    # Only explicit canonical groups are authoritative at the NLP stage.
    for group in resolution.get("canonical_alias_groups", []):
        ids = _candidate_ids(group)
        target_id = next((value for value in ids if value in entities), "")
        if not target_id:
            continue
        forms = _strings(_candidate_forms(group))
        entities[target_id]["allowed_surface_forms"] = _strings(
            [*entities[target_id]["allowed_surface_forms"], *forms]
        )
        entities[target_id]["source_evidence"].extend(copy.deepcopy(group.get("source_spans", [])))
        for form in forms:
            surface_index[form].add(target_id)

    # Candidate aliases remain ambiguous until Designer confirms them.
    for candidate in [
        *resolution.get("alias_candidates", []),
        *resolution.get("title_alias_candidates", []),
    ]:
        ids = [value for value in _candidate_ids(candidate) if value in entities]
        forms = _strings(_candidate_forms(candidate))
        for entity_id in ids:
            entities[entity_id]["ambiguous_forms"] = _strings(
                [*entities[entity_id]["ambiguous_forms"], *forms]
            )
        for form in forms:
            for entity_id in ids:
                surface_index[form].add(entity_id)

    for position, chain in enumerate(resolution.get("unnamed_role_chains", []), 1):
        entity_id = str(chain.get("local_entity_id") or f"ROLE_{position:05d}")
        if entity_id in entities:
            continue
        forms = _strings(_candidate_forms(chain))
        if not forms:
            continue
        entities[entity_id] = {
            "entity_id": entity_id,
            "entity_type": "person",
            "canonical_name": forms[0],
            "allowed_surface_forms": [],
            "contextual_forms": {"first_introduction": forms[0], "subsequent_reference": forms[0]},
            "relationships": [],
            "source_evidence": copy.deepcopy(chain.get("source_spans", [])),
            "ambiguous_forms": forms,
            "forbidden_forms": [],
            "resolution_status": "candidate",
        }
        for form in forms:
            surface_index[form].add(entity_id)

    # Any surface shared by multiple entities is never safe without context.
    for form, ids in surface_index.items():
        if len(ids) <= 1:
            continue
        for entity_id in ids:
            entity = entities[entity_id]
            entity["allowed_surface_forms"] = [x for x in entity["allowed_surface_forms"] if x != form]
            entity["ambiguous_forms"] = _strings([*entity["ambiguous_forms"], form])

    return {
        "schema_version": "entity-registry-1.0",
        "entities": list(entities.values()),
        "surface_index": {key: sorted(value) for key, value in sorted(surface_index.items())},
        "authority": "entity_id",
        "candidate_policy": "candidate aliases remain ambiguous until Designer confirms cited evidence",
    }


def apply_entity_revisions(registry: dict[str, Any], revisions: list[dict[str, Any]]) -> dict[str, Any]:
    result = copy.deepcopy(registry)
    by_id = {row["entity_id"]: row for row in result.get("entities", []) if row.get("entity_id")}
    for revision in revisions:
        if revision.get("target_type") not in {"entity_registry", "alias_relation", "role_coreference"}:
            continue
        patch = revision.get("patch", {})
        target_id = str(patch.get("entity_id") or revision.get("target_id", ""))
        if target_id.startswith("NEW_"):
            target_id = "ROLE_" + re.sub(r"\W+", "_", target_id[4:]).strip("_").upper()
        entity = by_id.get(target_id)
        if entity is None and target_id:
            entity = {
                "entity_id": target_id, "entity_type": "person", "canonical_name": "",
                "allowed_surface_forms": [], "contextual_forms": {}, "relationships": [],
                "source_evidence": [], "ambiguous_forms": [], "forbidden_forms": [],
                "resolution_status": "unresolved",
            }
            result.setdefault("entities", []).append(entity)
            by_id[target_id] = entity
        if entity is None:
            continue
        for key in ("canonical_name", "resolution_status", "entity_type"):
            if key in patch:
                entity[key] = copy.deepcopy(patch[key])
        for key in ("allowed_surface_forms", "ambiguous_forms", "forbidden_forms", "relationships", "source_evidence"):
            if key in patch and isinstance(patch[key], list):
                entity[key] = copy.deepcopy(patch[key])
        if isinstance(patch.get("contextual_forms"), dict):
            entity["contextual_forms"] = copy.deepcopy(patch["contextual_forms"])
    return rebuild_surface_index(result)


def rebuild_surface_index(registry: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(registry)
    index: dict[str, set[str]] = defaultdict(set)
    for entity in result.get("entities", []):
        for form in _strings([
            entity.get("canonical_name"),
            *entity.get("allowed_surface_forms", []),
            *entity.get("ambiguous_forms", []),
        ]):
            index[form].add(entity["entity_id"])
    result["surface_index"] = {key: sorted(value) for key, value in sorted(index.items())}
    return result


def add_source_name_candidates(registry: dict[str, Any], novel: str) -> dict[str, Any]:
    """Recover explicit English person-name candidates missed by conservative NER."""
    result = copy.deepcopy(registry)
    known = {
        form.lower() for row in result.get("entities", [])
        for form in [row.get("canonical_name"), *row.get("allowed_surface_forms", [])]
        if isinstance(form, str)
    }
    stop = {"the", "this", "that", "when", "where", "then", "there", "but", "and", "chapter", "book", "part", "master", "mrs", "mr", "miss", "sir", "lord", "god", "english", "school", "well", "yes", "no", "now", "how", "why", "what", "here", "however", "for", "they", "you", "we", "he", "she", "it"}
    evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    non_sentence_initial: set[str] = set()
    for match in re.finditer(r"(?<![A-Za-z])([A-Z][a-z]{2,})(?![A-Za-z])", novel):
        name = match.group(1)
        if name.lower() in stop or name.lower() in known:
            continue
        evidence[name].append({"start": match.start(), "end": match.end(), "text": name})
        prefix = novel[max(0, match.start() - 3):match.start()]
        if prefix and not re.search(r"[.!?\n]\s*$", prefix):
            non_sentence_initial.add(name)
    ranked = sorted(
        ((name, spans) for name, spans in evidence.items() if len(spans) >= 2 and name in non_sentence_initial),
        key=lambda pair: (-len(pair[1]), pair[0]),
    )[:160]
    for name, spans in ranked:
        entity_id = "SRC_" + hashlib.sha1(name.lower().encode("utf-8")).hexdigest()[:10].upper()
        result.setdefault("entities", []).append({
            "entity_id": entity_id, "entity_type": "person", "canonical_name": name,
            "allowed_surface_forms": [name],
            "contextual_forms": {"first_introduction": name, "subsequent_reference": name},
            "relationships": [], "source_evidence": spans[:20], "ambiguous_forms": [],
            "forbidden_forms": [], "resolution_status": "candidate",
        })
    return rebuild_surface_index(result)


def resolve_surface(registry: dict[str, Any], surface: str) -> str | None:
    ids = registry.get("surface_index", {}).get(surface, [])
    if len(ids) != 1:
        return None
    entity = next((row for row in registry.get("entities", []) if row.get("entity_id") == ids[0]), None)
    if not entity or surface in entity.get("ambiguous_forms", []) or surface in entity.get("forbidden_forms", []):
        return None
    return ids[0]


def resolve_source_quote(registry: dict[str, Any], source_quote: str) -> str | None:
    """Resolve only when an exact source-language form uniquely occurs in cited text."""
    quote = str(source_quote or "")
    matches: set[str] = set()
    for entity in registry.get("entities", []):
        forms = [entity.get("canonical_name"), *entity.get("allowed_surface_forms", []), *entity.get("ambiguous_forms", [])]
        if any(
            isinstance(form, str) and len(form.strip()) >= 3
            and re.search(rf"(?<![A-Za-z]){re.escape(form.strip())}(?![A-Za-z])", quote, re.I)
            for form in forms
        ):
            matches.add(str(entity.get("entity_id")))
    return next(iter(matches)) if len(matches) == 1 else None


def _strings(values: list[Any]) -> list[str]:
    return list(dict.fromkeys(str(value).strip() for value in values if isinstance(value, (str, int)) and str(value).strip()))


def _candidate_ids(row: dict[str, Any]) -> list[str]:
    values = []
    for key in ("character_id", "canonical_character_id", "entity_id", "left_id", "right_id", "source_id", "target_id"):
        if row.get(key):
            values.append(str(row[key]))
    for key in ("character_ids", "entity_ids", "members"):
        if isinstance(row.get(key), list):
            values.extend(str(value) for value in row[key] if isinstance(value, (str, int)))
    return list(dict.fromkeys(values))


def _candidate_forms(row: dict[str, Any]) -> list[Any]:
    values: list[Any] = []
    for key in ("alias", "title", "role", "name", "surface", "surface_form", "canonical_name"):
        if row.get(key):
            values.append(row[key])
    for key in ("aliases", "surface_forms", "mentions", "forms"):
        if isinstance(row.get(key), list):
            for value in row[key]:
                values.append(value.get("text") if isinstance(value, dict) else value)
    return values
