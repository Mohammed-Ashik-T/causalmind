
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from causalmind.causal.relationships import (
    SIMULATOR_RELATIONSHIPS,
    CausalRelationship,
    CausalVariable,
    EvidenceSource,
    RelationshipType,
)


@dataclass(frozen=True, slots=True)
class CausalNode:
    variable: CausalVariable
    label: str


class CausalGraph:
    """Queryable directed graph of documented causal relationships."""

    def __init__(
        self,
        relationships: Iterable[CausalRelationship] = SIMULATOR_RELATIONSHIPS,
        variables: Iterable[CausalVariable] | None = None,
    ) -> None:
        self._relationships = tuple(relationships)

        relationship_ids = [
            relationship.relationship_id
            for relationship in self._relationships
        ]

        if len(relationship_ids) != len(set(relationship_ids)):
            raise ValueError("Relationship IDs must be unique.")

        if variables is None:
            graph_variables = set(CausalVariable)
        else:
            graph_variables = set(variables)

        for relationship in self._relationships:
            graph_variables.add(relationship.source)
            graph_variables.add(relationship.target)

        self._nodes = tuple(
            CausalNode(
                variable=variable,
                label=variable.value.replace("_", " ").title(),
            )
            for variable in sorted(
                graph_variables,
                key=lambda item: item.value,
            )
        )

        self._node_by_variable = {
            node.variable: node for node in self._nodes
        }

        self._relationship_by_id = {
            relationship.relationship_id: relationship
            for relationship in self._relationships
        }

    @property
    def nodes(self) -> tuple[CausalNode, ...]:
        return self._nodes

    @property
    def relationships(self) -> tuple[CausalRelationship, ...]:
        return self._relationships

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def relationship_count(self) -> int:
        return len(self._relationships)

    def _resolve_variable(
        self,
        variable: CausalVariable | str,
    ) -> CausalVariable:
        try:
            resolved = (
                variable
                if isinstance(variable, CausalVariable)
                else CausalVariable(variable)
            )
        except ValueError as exc:
            raise ValueError(
                f"Unknown causal variable: {variable!r}"
            ) from exc

        if resolved not in self._node_by_variable:
            raise KeyError(
                f"Variable {resolved.value!r} is not present in this graph."
            )

        return resolved

    def get_node(
        self,
        variable: CausalVariable | str,
    ) -> CausalNode:
        resolved = self._resolve_variable(variable)
        return self._node_by_variable[resolved]

    def get_relationship(
        self,
        relationship_id: str,
    ) -> CausalRelationship:
        try:
            return self._relationship_by_id[relationship_id]
        except KeyError as exc:
            raise KeyError(
                f"Unknown relationship ID: {relationship_id!r}"
            ) from exc

    def incoming(
        self,
        variable: CausalVariable | str,
    ) -> tuple[CausalRelationship, ...]:
        target = self._resolve_variable(variable)

        return tuple(
            relationship
            for relationship in self._relationships
            if relationship.target == target
        )

    def outgoing(
        self,
        variable: CausalVariable | str,
    ) -> tuple[CausalRelationship, ...]:
        source = self._resolve_variable(variable)

        return tuple(
            relationship
            for relationship in self._relationships
            if relationship.source == source
        )

    def relationships_between(
        self,
        source: CausalVariable | str,
        target: CausalVariable | str,
    ) -> tuple[CausalRelationship, ...]:
        source_variable = self._resolve_variable(source)
        target_variable = self._resolve_variable(target)

        return tuple(
            relationship
            for relationship in self._relationships
            if (
                relationship.source == source_variable
                and relationship.target == target_variable
            )
        )

    def filter_relationships(
        self,
        relationship_type: RelationshipType | str | None = None,
        evidence_source: EvidenceSource | str | None = None,
    ) -> tuple[CausalRelationship, ...]:
        if relationship_type is not None:
            relationship_type = RelationshipType(relationship_type)

        if evidence_source is not None:
            evidence_source = EvidenceSource(evidence_source)

        return tuple(
            relationship
            for relationship in self._relationships
            if (
                relationship_type is None
                or relationship.relationship_type == relationship_type
            )
            and (
                evidence_source is None
                or relationship.evidence_source == evidence_source
            )
        )

    def to_dict(self) -> dict:
        return {
            "nodes": [
                {
                    "id": node.variable.value,
                    "label": node.label,
                }
                for node in self._nodes
            ],
            "relationships": [
                {
                    "id": relationship.relationship_id,
                    "source": relationship.source.value,
                    "target": relationship.target.value,
                    "type": relationship.relationship_type.value,
                    "evidence_source": relationship.evidence_source.value,
                    "mechanism": relationship.mechanism,
                    "explanation": relationship.explanation,
                    "limitations": relationship.limitations,
                }
                for relationship in self._relationships
            ],
            "metadata": {
                "node_count": self.node_count,
                "relationship_count": self.relationship_count,
                "graph_type": "simulator_informed",
            },
        }


def build_simulator_causal_graph() -> CausalGraph:
    return CausalGraph(SIMULATOR_RELATIONSHIPS)
