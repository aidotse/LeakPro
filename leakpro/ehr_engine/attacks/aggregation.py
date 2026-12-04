#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Linkage on compressed structural features (specification experiment 4).

The same ranking task as record-level linkage, with the structural feature
space passed through one of three views:

none:
    The uncompressed matrix, scored with the same cosine metric. This is the
    control: each compressed number is compared against it and the
    uncompressed row is the one that answers the privacy question.

pca:
    One principal-component basis fitted on the pooled query and candidate
    matrix and applied to both sides. The explained-variance share travels in
    the result so a reader can see how much of the space the compression kept.

copula:
    Per-column Gaussian-copula scores (mid-ranks through the probit), fitted on
    the pooled matrix. Dependence structure without linear scale.

A drop relative to none means compression discarded distinguishing
information evidence lost, not privacy gained. The runner needs to report
the two side by side.

Nothing here imports the answer key; attribution happens above the lineage wall.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from leakpro.ehr_engine.evaluate import AttackResult
from leakpro.ehr_engine.features.aggregate import (
    PatientFeatureTables,
    cosine_matrix,
    fit_patient_tables,
    fit_pca,
    fit_structural_matrices,
    gaussian_copula,
)

# Compression views this module can apply to the structural matrix.
METHODS: tuple[str, ...] = ("none", "pca", "copula")

_ROUTE_TRUTH = {
    "profile": "profile_parents",
    "story": "story_parents",
}


def aggregation_linkage(
    queries: Sequence,
    candidates: Sequence,
    *,
    method: str = "pca",
    n_components: int = 25,
    route: str = "profile",
    k_values: Sequence[int] = (1, 5, 10),
    representation: str = "structural",
    patient_tables: PatientFeatureTables | None = None,
) -> AttackResult:
    """Rank candidates after structural or bottom-up patient-table aggregation.

    Args:
        queries (Sequence): Synthetic records.

        candidates (Sequence): Mock records forming the candidate pool.

        method (str): One of :data: METHODS.

        n_components (int): Requested PCA rank; ignored unless method="pca".

        route (str): "profile" or "story" selects the answer key above
            the wall; the features themselves are identical for both.

        k_values (Sequence[int]): Cut-offs for Hit@K.
        representation (str): "structural" keeps the prior feature-space
            experiment; "patient_multimodal" aggregates text, event and
            structural features to one patient row before the transform.

        patient_tables (PatientFeatureTables | None): Precomputed multimodal
            tables. Supplying them avoids refitting the pooled feature vocab for
            every route and transform.

    Returns:
        AttackResult: Cosine similarities, higher means more similar.

    Raises:
        ValueError: If method or route is unknown.

    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}.")
    if route not in _ROUTE_TRUTH:
        raise ValueError(f"unknown route {route!r}; expected one of {sorted(_ROUTE_TRUTH)}.")
    if representation not in {"structural", "patient_multimodal"}:
        raise ValueError(
            "unknown representation "
            f"{representation!r}; expected 'structural' or 'patient_multimodal'."
        )

    metadata: dict = {}
    if representation == "structural":
        x_query, x_candidate = fit_structural_matrices(queries, candidates)
    else:
        tables = patient_tables or fit_patient_tables(queries, candidates)
        if tables.query_ids != [r.record_id for r in queries] or tables.candidate_ids != [r.record_id for r in candidates]:
            raise ValueError("precomputed patient tables do not match query/candidate order.")
        x_query, x_candidate = tables.queries, tables.candidates
        metadata = dict(tables.metadata)
    pooled = np.vstack([x_query, x_candidate])
    n_query = x_query.shape[0]

    explained: float | None = None
    label = method
    if method == "none":
        z_query, z_candidate = x_query, x_candidate
    elif method == "copula":
        # One transform over the pooled matrix, then the same slice split back.
        z_pooled = gaussian_copula(pooled)
        z_query, z_candidate = z_pooled[:n_query], z_pooled[n_query:]
    else:
        z_pooled, explained = fit_pca(pooled, n_components)
        z_query, z_candidate = z_pooled[:n_query], z_pooled[n_query:]
        label = f"pca{z_query.shape[1]}"

    return AttackResult(
        attack="aggregation",
        route=f"{route}/{label}",
        scores=cosine_matrix(z_query, z_candidate),
        query_ids=[r.record_id for r in queries],
        candidate_ids=[r.record_id for r in candidates],
        truth_key=_ROUTE_TRUTH[route],
        k_values=tuple(k_values),
        features=f"aggregation/{representation}/{label}",
        extra={
            "method": method,
            "variant": label,
            "route_base": route,
            "representation": representation,
            "context_row": False,
            "n_components": int(z_query.shape[1]) if method == "pca" else None,
            "explained_variance": explained,
            "n_query_features": int(x_query.shape[1]),
            "n_candidate_features": int(x_candidate.shape[1]),
            "n_queries": len(queries),
            "n_candidates": len(candidates),
            **metadata,
        },
    )
