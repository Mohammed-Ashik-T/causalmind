
"use client";

import { useMemo, useState } from "react";
import {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";

type RelationshipType = "direct" | "scenario_driver";

type Relationship = {
  id: string;
  source: string;
  target: string;
  type: RelationshipType;
  mechanism: string;
  explanation: string;
  limitations: string;
};

const nodeDefinitions = [
  { id: "failure_mode", label: "Failure mode", group: "driver", x: 30, y: 40 },
  { id: "failure_severity", label: "Failure severity", group: "driver", x: 30, y: 180 },
  { id: "precursor_severity", label: "Precursor severity", group: "driver", x: 30, y: 320 },
  { id: "ambient_temperature_c", label: "Ambient temperature", group: "driver", x: 30, y: 490 },
  { id: "operating_load", label: "Operating load", group: "state", x: 390, y: 490 },
  { id: "bearing_health", label: "Bearing health", group: "state", x: 390, y: 100 },
  { id: "lubrication_quality", label: "Lubrication quality", group: "state", x: 390, y: 260 },
  { id: "cooling_effectiveness", label: "Cooling effectiveness", group: "state", x: 390, y: 390 },
  { id: "temperature_c", label: "Temperature", group: "sensor", x: 820, y: 100 },
  { id: "vibration_mm_s", label: "Vibration", group: "sensor", x: 820, y: 260 },
  { id: "motor_current_a", label: "Motor current", group: "sensor", x: 820, y: 420 },
] as const;

const relationships: Relationship[] = [
  {
    id: "load_to_temperature",
    source: "operating_load",
    target: "temperature_c",
    type: "direct",
    mechanism: "Temperature includes 8 × (load − base_load).",
    explanation: "Operating load directly contributes to simulated motor temperature.",
    limitations: "This describes the current simplified simulator equation, not an industrially validated relationship.",
  },
  {
    id: "load_to_current",
    source: "operating_load",
    target: "motor_current_a",
    type: "direct",
    mechanism: "Motor current includes 5 × (load − base_load).",
    explanation: "Operating load directly contributes to simulated motor current.",
    limitations: "This describes the current simplified simulator equation, not an industrially validated relationship.",
  },
  {
    id: "bearing_health_to_vibration",
    source: "bearing_health",
    target: "vibration_mm_s",
    type: "direct",
    mechanism: "Vibration includes 1.5 × max(0, 1 − bearing_health).",
    explanation: "Decreasing bearing health increases the vibration contribution in the simulator.",
    limitations: "Failure severity also independently contributes to vibration.",
  },
  {
    id: "ambient_temperature_to_temperature",
    source: "ambient_temperature_c",
    target: "temperature_c",
    type: "direct",
    mechanism: "Reported temperature is bounded below by ambient temperature.",
    explanation: "Ambient temperature acts as a lower bound on reported simulated temperature.",
    limitations: "Ambient temperature is a simulator configuration parameter, not a generated sensor column.",
  },
  {
    id: "failure_mode_to_machine_state",
    source: "failure_mode",
    target: "bearing_health",
    type: "scenario_driver",
    mechanism: "Failure mode selects the degradation equations that modify bearing health.",
    explanation: "Bearing degradation and lubrication scenarios modify simulated bearing health.",
    limitations: "This relationship applies only to selected failure modes.",
  },
  {
    id: "failure_mode_to_lubrication",
    source: "failure_mode",
    target: "lubrication_quality",
    type: "scenario_driver",
    mechanism: "The lubrication failure scenario modifies lubrication quality.",
    explanation: "The selected failure scenario determines whether lubrication quality degrades.",
    limitations: "The simulator changes lubrication quality only in the lubrication failure scenario.",
  },
  {
    id: "failure_mode_to_cooling",
    source: "failure_mode",
    target: "cooling_effectiveness",
    type: "scenario_driver",
    mechanism: "The cooling failure scenario modifies cooling effectiveness.",
    explanation: "The selected failure scenario determines whether cooling effectiveness degrades.",
    limitations: "The simulator changes cooling effectiveness only in the cooling failure scenario.",
  },
  {
    id: "failure_mode_to_load",
    source: "failure_mode",
    target: "operating_load",
    type: "scenario_driver",
    mechanism: "The overload scenario modifies operating load.",
    explanation: "The selected overload scenario increases simulated operating load.",
    limitations: "Other scenarios use the configured base load.",
  },
  {
    id: "failure_mode_to_temperature",
    source: "failure_mode",
    target: "temperature_c",
    type: "scenario_driver",
    mechanism: "Failure mode selects the mode-specific temperature degradation equation.",
    explanation: "Different failure scenarios apply different temperature contributions.",
    limitations: "This effect applies only to failure modes whose simulator equations modify temperature.",
  },
  {
    id: "failure_mode_to_vibration",
    source: "failure_mode",
    target: "vibration_mm_s",
    type: "scenario_driver",
    mechanism: "Failure mode selects the mode-specific vibration degradation equation.",
    explanation: "Different failure scenarios apply different vibration contributions.",
    limitations: "This effect applies only to failure modes whose simulator equations modify vibration.",
  },
  {
    id: "failure_mode_to_current",
    source: "failure_mode",
    target: "motor_current_a",
    type: "scenario_driver",
    mechanism: "Failure mode selects the mode-specific motor-current degradation equation.",
    explanation: "Different failure scenarios apply different motor-current contributions.",
    limitations: "This effect applies only to failure modes whose simulator equations modify motor current.",
  },
  {
    id: "failure_severity_to_bearing_health",
    source: "failure_severity",
    target: "bearing_health",
    type: "direct",
    mechanism: "Bearing and lubrication failure equations reduce bearing health as severity increases.",
    explanation: "Failure severity modifies simulated bearing health in selected failure modes.",
    limitations: "This effect is conditional on the selected failure mode.",
  },
  {
    id: "failure_severity_to_lubrication",
    source: "failure_severity",
    target: "lubrication_quality",
    type: "direct",
    mechanism: "Lubrication quality is reduced by 0.75 × failure severity during lubrication failure.",
    explanation: "Increasing lubrication failure severity reduces simulated lubrication quality.",
    limitations: "This effect applies only during lubrication failure.",
  },
  {
    id: "failure_severity_to_cooling",
    source: "failure_severity",
    target: "cooling_effectiveness",
    type: "direct",
    mechanism: "Cooling effectiveness is reduced by 0.70 × failure severity during cooling failure.",
    explanation: "Increasing cooling failure severity reduces simulated cooling effectiveness.",
    limitations: "This effect applies only during cooling failure.",
  },
  {
    id: "failure_severity_to_load",
    source: "failure_severity",
    target: "operating_load",
    type: "direct",
    mechanism: "Operating load increases by up to 0.30 × failure severity during overload.",
    explanation: "Increasing overload severity increases simulated operating load.",
    limitations: "Load is clipped at 1.0; this effect applies only during overload.",
  },
  {
    id: "failure_severity_to_temperature",
    source: "failure_severity",
    target: "temperature_c",
    type: "direct",
    mechanism: "Mode-specific temperature increments depend directly on failure severity.",
    explanation: "Increasing failure severity contributes directly to simulated temperature.",
    limitations: "The contribution varies by failure mode; load and ambient temperature also influence reported temperature.",
  },
  {
    id: "failure_severity_to_vibration",
    source: "failure_severity",
    target: "vibration_mm_s",
    type: "direct",
    mechanism: "Mode-specific vibration increments depend directly on failure severity.",
    explanation: "Increasing failure severity contributes directly to simulated vibration.",
    limitations: "Bearing health also contributes to vibration through a separate equation.",
  },
  {
    id: "failure_severity_to_current",
    source: "failure_severity",
    target: "motor_current_a",
    type: "direct",
    mechanism: "Mode-specific current increments depend directly on failure severity.",
    explanation: "Increasing failure severity contributes directly to simulated motor current.",
    limitations: "Operating load also contributes to motor current.",
  },
  {
    id: "precursor_severity_to_bearing_health",
    source: "precursor_severity",
    target: "bearing_health",
    type: "direct",
    mechanism: "Bearing and lubrication precursor equations reduce bearing health.",
    explanation: "Increasing precursor severity reduces simulated bearing health in selected failure modes.",
    limitations: "This effect is conditional on the selected failure mode.",
  },
  {
    id: "precursor_severity_to_lubrication",
    source: "precursor_severity",
    target: "lubrication_quality",
    type: "direct",
    mechanism: "Lubrication quality is reduced by 0.15 × precursor severity during lubrication failure.",
    explanation: "Increasing lubrication precursor severity reduces simulated lubrication quality.",
    limitations: "This effect applies only during lubrication failure.",
  },
  {
    id: "precursor_severity_to_cooling",
    source: "precursor_severity",
    target: "cooling_effectiveness",
    type: "direct",
    mechanism: "Cooling effectiveness is reduced by 0.12 × precursor severity during cooling failure.",
    explanation: "Increasing cooling precursor severity reduces simulated cooling effectiveness.",
    limitations: "This effect applies only during cooling failure.",
  },
  {
    id: "precursor_severity_to_load",
    source: "precursor_severity",
    target: "operating_load",
    type: "direct",
    mechanism: "Operating load increases by up to 0.05 × precursor severity during overload.",
    explanation: "Increasing overload precursor severity increases simulated operating load.",
    limitations: "This effect applies only during overload.",
  },
  {
    id: "precursor_severity_to_temperature",
    source: "precursor_severity",
    target: "temperature_c",
    type: "direct",
    mechanism: "Mode-specific temperature increments depend directly on precursor severity.",
    explanation: "Pre-failure degradation contributes directly to simulated temperature before the defined failure onset.",
    limitations: "This effect is conditional on the selected failure mode.",
  },
  {
    id: "precursor_severity_to_vibration",
    source: "precursor_severity",
    target: "vibration_mm_s",
    type: "direct",
    mechanism: "Mode-specific vibration increments depend directly on precursor severity.",
    explanation: "Pre-failure degradation contributes directly to simulated vibration before the defined failure onset.",
    limitations: "This effect is conditional on the selected failure mode.",
  },
  {
    id: "precursor_severity_to_current",
    source: "precursor_severity",
    target: "motor_current_a",
    type: "direct",
    mechanism: "Mode-specific current increments depend directly on precursor severity.",
    explanation: "Pre-failure degradation contributes directly to simulated motor current before the defined failure onset.",
    limitations: "This effect is conditional on the selected failure mode.",
  },
];

const labelFor = (id: string) =>
  nodeDefinitions.find((node) => node.id === id)?.label ?? id;

interface CausalGraphExplorerProps {
  relationshipIds?: string[];
}

export default function CausalGraphExplorer({
  relationshipIds = [],
}: CausalGraphExplorerProps) {
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);

  const activeIds = useMemo(
    () => new Set(relationshipIds),
    [relationshipIds],
  );

  const nodes = useMemo<Node[]>(
    () =>
      nodeDefinitions.map((item) => ({
        id: item.id,
        position: { x: item.x, y: item.y },
        sourcePosition: Position.Right,
        targetPosition: Position.Left,
        data: { label: item.label },
        style: {
          width: 190,
          minHeight: 54,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: "12px 14px",
          borderRadius: 10,
          border:
            item.group === "driver"
              ? "1px solid #a87936"
              : item.group === "sensor"
                ? "1px solid #347f91"
                : "1px solid #657080",
          background:
            item.group === "driver"
              ? "#30271d"
              : item.group === "sensor"
                ? "#172b32"
                : "#252b34",
          color: "#f1eee7",
          fontSize: 12,
          fontWeight: 600,
          letterSpacing: "0.01em",
          boxShadow: "0 8px 22px rgba(0,0,0,.18)",
        },
      })),
    [],
  );

  const edges = useMemo<Edge[]>(
    () =>
      relationships.map((relationship) => {
        const active = activeIds.has(relationship.id);
        const selected = selectedEdgeId === relationship.id;

        return {
          id: relationship.id,
          source: relationship.source,
          target: relationship.target,
          type: "smoothstep",
          animated: active,
          label: relationship.type === "scenario_driver" ? "scenario" : undefined,
          labelStyle: {
            fill: active ? "#f5c36b" : "#89919c",
            fontSize: 9,
          },
          labelBgStyle: {
            fill: "#171b21",
            fillOpacity: 0.92,
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: active ? "#f5bd58" : "#697481",
            width: 15,
            height: 15,
          },
          style: {
            stroke: active ? "#f5bd58" : selected ? "#d7e0e8" : "#66717e",
            strokeWidth: active ? 3 : selected ? 2.5 : 1.25,
            opacity: active ? 1 : 0.62,
          },
        };
      }),
    [activeIds, selectedEdgeId],
  );

  const selectedRelationship =
    relationships.find((item) => item.id === selectedEdgeId) ?? null;

  return (
    <section className="cg-shell">
      <div className="cg-heading">
        <div>
          <div className="cg-eyebrow">SIMULATOR MODEL / CAUSAL STRUCTURE</div>
          <h2>Relationship explorer</h2>
          <p>
            Explore documented dependencies in the machine simulator. Select
            an edge to inspect its equation and constraints.
          </p>
        </div>
        <div className="cg-counts">
          <span><strong>11</strong> variables</span>
          <span><strong>25</strong> relationships</span>
        </div>
      </div>

      <div className="cg-legend">
        <span><i className="cg-dot cg-driver" /> Scenario / severity inputs</span>
        <span><i className="cg-dot cg-state" /> Machine state</span>
        <span><i className="cg-dot cg-sensor" /> Sensor outputs</span>
        <span><i className="cg-line cg-active" /> Selected hypothesis links</span>
      </div>

      {relationshipIds.length > 0 ? (
        <div className="cg-highlight-note">
          <span className="cg-highlight-pulse" />
          {relationshipIds.length} relationship
          {relationshipIds.length === 1 ? "" : "s"} referenced by the selected
          hypothesis are highlighted
        </div>
      ) : (
        <div className="cg-highlight-note cg-muted-note">
          No hypothesis-specific relationships to highlight. Select a
          hypothesis with supporting relationship references above.
        </div>
      )}

      <div className="cg-canvas">
        <div className="cg-column-labels">
          <span>INPUTS</span>
          <span>MACHINE STATE</span>
          <span>SENSOR OUTPUTS</span>
        </div>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          fitViewOptions={{ padding: 0.18 }}
          minZoom={0.35}
          maxZoom={1.4}
          onEdgeClick={(_, edge) => setSelectedEdgeId(edge.id)}
          onPaneClick={() => setSelectedEdgeId(null)}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable
          proOptions={{ hideAttribution: true }}
        >
          <Background color="#59616d" gap={22} size={1} />
          <Controls showInteractive={false} />
          <MiniMap
            pannable
            zoomable
            nodeColor={(node) => {
              const definition = nodeDefinitions.find(
                (item) => item.id === node.id,
              );
              if (definition?.group === "driver") return "#a87936";
              if (definition?.group === "sensor") return "#347f91";
              return "#657080";
            }}
            maskColor="rgba(8, 11, 15, 0.72)"
          />
        </ReactFlow>
      </div>

      <div className="cg-detail">
        {selectedRelationship ? (
          <>
            <div className="cg-detail-top">
              <div>
                <div className="cg-eyebrow">SELECTED RELATIONSHIP</div>
                <h3>
                  {labelFor(selectedRelationship.source)}
                  <span> → </span>
                  {labelFor(selectedRelationship.target)}
                </h3>
              </div>
              <span
                className={
                  selectedRelationship.type === "scenario_driver"
                    ? "cg-type cg-scenario"
                    : "cg-type"
                }
              >
                {selectedRelationship.type === "scenario_driver"
                  ? "Scenario driver"
                  : "Direct"}
              </span>
            </div>
            <p className="cg-explanation">
              {selectedRelationship.explanation}
            </p>
            <div className="cg-detail-grid">
              <div>
                <span>SIMULATOR MECHANISM</span>
                <p>{selectedRelationship.mechanism}</p>
              </div>
              <div>
                <span>LIMITATIONS</span>
                <p>{selectedRelationship.limitations}</p>
              </div>
            </div>
            <div className="cg-relationship-id">
              Relationship ID: <code>{selectedRelationship.id}</code>
            </div>
          </>
        ) : (
          <div className="cg-empty-detail">
            <span className="cg-detail-icon">↗</span>
            <div>
              <strong>Inspect a relationship</strong>
              <p>
                Click any connection in the graph to see its simulator
                mechanism, explanation, and limitations.
              </p>
            </div>
          </div>
        )}
      </div>

      <div className="cg-disclaimer">
        <strong>Interpretation boundary</strong>
        <p>
          These directed links document dependencies in the current
          simplified simulator implementation. They are not proof of
          real-world causation and have not been validated against
          industrial equipment. Scenario-driver links describe which
          equations a selected failure mode activates.
        </p>
      </div>
    </section>
  );
}
