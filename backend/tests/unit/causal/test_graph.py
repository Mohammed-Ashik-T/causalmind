
import pytest

from causalmind.causal.graph import CausalGraph, build_simulator_causal_graph
from causalmind.causal.relationships import (
    SIMULATOR_RELATIONSHIPS,
    CausalVariable,
    RelationshipType,
)


@pytest.fixture
def graph() -> CausalGraph:
    return build_simulator_causal_graph()


def test_default_graph_contains_expected_nodes_and_relationships(
    graph: CausalGraph,
) -> None:
    assert graph.node_count == 11
    assert graph.relationship_count == 25
    assert len(graph.nodes) == 11
    assert len(graph.relationships) == 25


def test_graph_nodes_have_readable_labels(graph: CausalGraph) -> None:
    node = graph.get_node(CausalVariable.OPERATING_LOAD)

    assert node.variable == CausalVariable.OPERATING_LOAD
    assert node.label == "Operating Load"


def test_get_node_accepts_string_identifier(graph: CausalGraph) -> None:
    node = graph.get_node("temperature_c")

    assert node.variable == CausalVariable.TEMPERATURE
    assert node.label == "Temperature C"


def test_unknown_node_raises_value_error(graph: CausalGraph) -> None:
    with pytest.raises(ValueError, match="Unknown causal variable"):
        graph.get_node("unknown_sensor")


def test_valid_but_unregistered_node_raises_key_error() -> None:
    custom_graph = CausalGraph(
        relationships=(SIMULATOR_RELATIONSHIPS[0],),
        variables=(
            CausalVariable.OPERATING_LOAD,
            CausalVariable.TEMPERATURE,
        ),
    )

    with pytest.raises(KeyError, match="not present"):
        custom_graph.get_node(CausalVariable.BEARING_HEALTH)


def test_get_relationship_returns_correct_relationship(
    graph: CausalGraph,
) -> None:
    relationship = graph.get_relationship("load_to_temperature")

    assert relationship.source == CausalVariable.OPERATING_LOAD
    assert relationship.target == CausalVariable.TEMPERATURE
    assert relationship.relationship_type == RelationshipType.DIRECT


def test_unknown_relationship_raises_key_error(graph: CausalGraph) -> None:
    with pytest.raises(KeyError, match="Unknown relationship ID"):
        graph.get_relationship("unknown_relationship")


def test_incoming_relationships_for_temperature(
    graph: CausalGraph,
) -> None:
    relationships = graph.incoming("temperature_c")

    relationship_ids = {
        relationship.relationship_id for relationship in relationships
    }

    assert relationship_ids == {
        "load_to_temperature",
        "ambient_temperature_to_temperature",
        "failure_severity_to_temperature",
        "precursor_severity_to_temperature",
        "failure_mode_to_temperature",
    }


def test_outgoing_relationships_for_operating_load(
    graph: CausalGraph,
) -> None:
    relationships = graph.outgoing("operating_load")

    relationship_ids = {
        relationship.relationship_id for relationship in relationships
    }

    assert relationship_ids == {
        "load_to_temperature",
        "load_to_current",
    }


def test_relationships_between_two_nodes(
    graph: CausalGraph,
) -> None:
    relationships = graph.relationships_between(
        "operating_load",
        "temperature_c",
    )

    assert len(relationships) == 1
    assert relationships[0].relationship_id == "load_to_temperature"


def test_relationships_between_unconnected_nodes(
    graph: CausalGraph,
) -> None:
    relationships = graph.relationships_between(
        "lubrication_quality",
        "temperature_c",
    )

    assert relationships == ()


def test_filter_by_direct_relationship_type(
    graph: CausalGraph,
) -> None:
    relationships = graph.filter_relationships(
        relationship_type=RelationshipType.DIRECT
    )

    assert len(relationships) == 18
    assert all(
        relationship.relationship_type == RelationshipType.DIRECT
        for relationship in relationships
    )


def test_filter_by_scenario_driver_type(
    graph: CausalGraph,
) -> None:
    relationships = graph.filter_relationships(
        relationship_type="scenario_driver"
    )

    assert len(relationships) == 7

    relationship_ids = {
        relationship.relationship_id for relationship in relationships
    }

    assert relationship_ids == {
        "failure_mode_to_machine_state",
        "failure_mode_to_lubrication",
        "failure_mode_to_cooling",
        "failure_mode_to_load",
        "failure_mode_to_temperature",
        "failure_mode_to_vibration",
        "failure_mode_to_current",
    }


def test_filter_by_evidence_source(graph: CausalGraph) -> None:
    relationships = graph.filter_relationships(
        evidence_source="simulator_scenario"
    )

    assert len(relationships) == 7
    assert all(
        relationship.source == CausalVariable.FAILURE_MODE
        for relationship in relationships
    )


def test_filter_by_multiple_criteria(graph: CausalGraph) -> None:
    relationships = graph.filter_relationships(
        relationship_type="direct",
        evidence_source="simulator_equation",
    )

    assert len(relationships) == 18


def test_filter_without_criteria_returns_all_relationships(
    graph: CausalGraph,
) -> None:
    assert graph.filter_relationships() == graph.relationships


def test_graph_export_contains_metadata(graph: CausalGraph) -> None:
    exported = graph.to_dict()

    assert exported["metadata"] == {
        "node_count": 11,
        "relationship_count": 25,
        "graph_type": "simulator_informed",
    }

    assert len(exported["nodes"]) == 11
    assert len(exported["relationships"]) == 25


def test_graph_export_preserves_evidence_and_limitations(
    graph: CausalGraph,
) -> None:
    exported = graph.to_dict()

    relationship = next(
        item
        for item in exported["relationships"]
        if item["id"] == "bearing_health_to_vibration"
    )

    assert relationship["source"] == "bearing_health"
    assert relationship["target"] == "vibration_mm_s"
    assert relationship["evidence_source"] == "simulator_equation"
    assert relationship["mechanism"]
    assert relationship["explanation"]
    assert relationship["limitations"]


def test_duplicate_relationship_ids_are_rejected() -> None:
    relationship = SIMULATOR_RELATIONSHIPS[0]

    with pytest.raises(ValueError, match="must be unique"):
        CausalGraph(relationships=(relationship, relationship))
