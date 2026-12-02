from causalmind.causal.relationships import (
    CausalVariable,
    EvidenceSource,
    RelationshipType,
    SIMULATOR_RELATIONSHIPS,
)


def test_relationship_ids_are_unique():
    relationship_ids = [
        relationship.relationship_id
        for relationship in SIMULATOR_RELATIONSHIPS
    ]

    assert len(relationship_ids) == len(set(relationship_ids))


def test_all_relationships_have_valid_variables():
    valid_variables = set(CausalVariable)

    for relationship in SIMULATOR_RELATIONSHIPS:
        assert relationship.source in valid_variables
        assert relationship.target in valid_variables


def test_all_relationships_have_explanations_and_limitations():
    for relationship in SIMULATOR_RELATIONSHIPS:
        assert relationship.mechanism.strip()
        assert relationship.explanation.strip()
        assert relationship.limitations.strip()


def test_load_has_direct_temperature_and_current_effects():
    relationships = {
        relationship.relationship_id: relationship
        for relationship in SIMULATOR_RELATIONSHIPS
    }

    temperature = relationships["load_to_temperature"]
    current = relationships["load_to_current"]

    assert temperature.source == CausalVariable.OPERATING_LOAD
    assert temperature.target == CausalVariable.TEMPERATURE
    assert temperature.relationship_type == RelationshipType.DIRECT

    assert current.source == CausalVariable.OPERATING_LOAD
    assert current.target == CausalVariable.MOTOR_CURRENT
    assert current.relationship_type == RelationshipType.DIRECT


def test_bearing_health_directly_contributes_to_vibration():
    relationship = next(
        item
        for item in SIMULATOR_RELATIONSHIPS
        if item.relationship_id == "bearing_health_to_vibration"
    )

    assert relationship.source == CausalVariable.BEARING_HEALTH
    assert relationship.target == CausalVariable.VIBRATION
    assert relationship.relationship_type == RelationshipType.DIRECT
    assert relationship.evidence_source == EvidenceSource.SIMULATOR_EQUATION


def test_failure_mode_relationships_are_scenario_drivers():
    relationships = [
        item
        for item in SIMULATOR_RELATIONSHIPS
        if item.source == CausalVariable.FAILURE_MODE
    ]

    assert len(relationships) == 7

    assert all(
        item.relationship_type == RelationshipType.SCENARIO_DRIVER
        for item in relationships
    )

    assert all(
        item.evidence_source == EvidenceSource.SIMULATOR_SCENARIO
        for item in relationships
    )


def test_failure_severity_has_all_seven_direct_effects():
    expected_targets = {
        CausalVariable.BEARING_HEALTH,
        CausalVariable.LUBRICATION_QUALITY,
        CausalVariable.COOLING_EFFECTIVENESS,
        CausalVariable.OPERATING_LOAD,
        CausalVariable.TEMPERATURE,
        CausalVariable.VIBRATION,
        CausalVariable.MOTOR_CURRENT,
    }

    relationships = [
        item
        for item in SIMULATOR_RELATIONSHIPS
        if item.source == CausalVariable.FAILURE_SEVERITY
    ]

    assert len(relationships) == 7
    assert {item.target for item in relationships} == expected_targets

    assert all(
        item.relationship_type == RelationshipType.DIRECT
        for item in relationships
    )


def test_precursor_severity_has_all_seven_direct_effects():
    expected_targets = {
        CausalVariable.BEARING_HEALTH,
        CausalVariable.LUBRICATION_QUALITY,
        CausalVariable.COOLING_EFFECTIVENESS,
        CausalVariable.OPERATING_LOAD,
        CausalVariable.TEMPERATURE,
        CausalVariable.VIBRATION,
        CausalVariable.MOTOR_CURRENT,
    }

    relationships = [
        item
        for item in SIMULATOR_RELATIONSHIPS
        if item.source == CausalVariable.PRECURSOR_SEVERITY
    ]

    assert len(relationships) == 7
    assert {item.target for item in relationships} == expected_targets

    assert all(
        item.relationship_type == RelationshipType.DIRECT
        for item in relationships
    )


def test_ambient_temperature_is_not_a_sensor_measurement_relationship():
    relationship = next(
        item
        for item in SIMULATOR_RELATIONSHIPS
        if item.relationship_id == "ambient_temperature_to_temperature"
    )

    assert relationship.source == CausalVariable.AMBIENT_TEMPERATURE
    assert relationship.target == CausalVariable.TEMPERATURE
    assert relationship.relationship_type == RelationshipType.DIRECT

    assert "not a generated sensor column" in relationship.limitations


def test_cooling_effectiveness_is_not_directly_connected_to_temperature():
    direct_relationships = [
        item
        for item in SIMULATOR_RELATIONSHIPS
        if (
            item.source == CausalVariable.COOLING_EFFECTIVENESS
            and item.target == CausalVariable.TEMPERATURE
        )
    ]

    assert direct_relationships == []


def test_registry_contains_expected_relationship_count():
    assert len(SIMULATOR_RELATIONSHIPS) == 25