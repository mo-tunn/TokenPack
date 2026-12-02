from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PackProfile:
    """Named end-to-end packing configuration.

    Profiles bundle the chunk size, candidate pool, and context ordering that
    were used for a specific evaluation setting. They intentionally leave the
    scoring profile and selector at their evidence-backed defaults.
    """

    name: str
    chunk_size_preset: str
    candidate_pool: int
    context_order: str
    description: str


PACK_PROFILES: dict[str, PackProfile] = {
    "production": PackProfile(
        name="production",
        chunk_size_preset="low-budget",
        candidate_pool=250,
        context_order="source",
        description="Current interactive default: 250/40/320 chunks, source order, pool 250.",
    ),
    "paper-180": PackProfile(
        name="paper-180",
        chunk_size_preset="default",
        candidate_pool=300,
        context_order="score",
        description="180-case evidence profile: 650/120/900 chunks, score order, pool 300.",
    ),
}

DEFAULT_PACK_PROFILE = "production"


def resolve_pack_profile(name: str) -> PackProfile:
    try:
        return PACK_PROFILES[name]
    except KeyError as exc:
        choices = ", ".join(PACK_PROFILES)
        raise ValueError(f"Unknown pack profile: {name}. Choose one of: {choices}.") from exc
