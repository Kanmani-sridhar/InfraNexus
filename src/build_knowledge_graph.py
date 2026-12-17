
import pandas as pd
import networkx as nx
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "data"
GRAPH_DIR = BASE_DIR / "knowledge_graph"
OUTPUT_DIR = BASE_DIR / "outputs"

GRAPH_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

G = nx.MultiDiGraph()


def add_node(node_id, label, node_type, **properties):
    G.add_node(
        node_id,
        label=str(label),
        node_type=node_type,
        **{k: str(v) for k, v in properties.items()}
    )


def add_edge(source, target, relationship):
    add_node_if_missing(source)
    add_node_if_missing(target)
    G.add_edge(source, target, relationship=relationship)


def add_node_if_missing(node_id):
    if node_id not in G:
        G.add_node(
            node_id,
            label=str(node_id),
            node_type="Measurement Unit"
        )


def read_csv(folder, filename):
    path = DATA_DIR / folder / filename
    return pd.read_csv(path)


print("BUILDING CONSTRUCTION KNOWLEDGE GRAPH")

# 1. CSI Divisions
divisions = read_csv("classification", "csi-divisions.csv")

for _, row in divisions.iterrows():
    division = str(row["division"])
    node_id = f"division:{division}"

    add_node(
        node_id, row["title"], "CSI Division",
        division=division,
        group=row["group"]
    )

# 2. Cost Codes
cost_codes = read_csv("cost-codes", "starter-cost-code-taxonomy.csv")

for _, row in cost_codes.iterrows():
    code = str(row["cost_code"])
    node_id = f"cost_code:{code}"

    add_node(
        node_id, row["description"], "Cost Code",
        cost_code=code,
        cost_type=row["cost_type"],
        unit=row["unit"],
        notes=row["notes"]
    )

    division_id = f"division:{row['csi_division']}"

    if division_id in G:
        add_edge(node_id, division_id, "BELONGS_TO")

# 3. Construction Glossary
glossary = read_csv("glossary", "glossary.csv")

for _, row in glossary.iterrows():
    term_id = f"term:{row['term']}"

    add_node(
        term_id, row["term"], "Construction Term",
        category=row["category"],
        definition=row["definition"],
        used_in=row["used_in"]
    )

# 4. Waste Factors
waste = read_csv("measures", "waste-factors.csv")

for _, row in waste.iterrows():
    material_id = f"material:{row['material']}"

    add_node(
        material_id, row["material"], "Material",
        planning_low_percent=row["planning_low_percent"],
        planning_high_percent=row["planning_high_percent"],
        basis=row["basis"],
        drivers=row["drivers"],
        notes=row["notes"]
    )

# 5. Earthwork Factors
earthwork = read_csv("measures", "earthwork-volume-factors.csv")

for _, row in earthwork.iterrows():
    material_id = f"earthwork:{row['material']}"

    add_node(
        material_id, row["material"], "Earthwork Material",
        bank_to_loose_low_percent=row["bank_to_loose_low_percent"],
        bank_to_loose_high_percent=row["bank_to_loose_high_percent"],
        compacted_shrink_low_percent=row["compacted_shrink_low_percent"],
        compacted_shrink_high_percent=row["compacted_shrink_high_percent"],
        notes=row["notes"]
    )

# 6. Unit Conversions
units = read_csv("measures", "unit-conversions.csv")

for index, row in units.iterrows():
    conversion_id = f"conversion:{index}"

    from_unit_id = f"unit:{row['from_unit']}"
    to_unit_id = f"unit:{row['to_unit']}"

    # Create measurement-unit nodes BEFORE adding edges
    add_node(
        from_unit_id, row["from_unit"], "Measurement Unit"
    )

    add_node(
        to_unit_id, row["to_unit"], "Measurement Unit"
    )

    add_node(
        conversion_id,
        f"{row['from_unit']} to {row['to_unit']}",
        "Unit Conversion",
        category=row["category"],
        factor=row["factor"],
        applies_to=row["applies_to"],
        notes=row["notes"]
    )

    add_edge(conversion_id, from_unit_id, "FROM_UNIT")
    add_edge(conversion_id, to_unit_id, "TO_UNIT")

# 7. Metric Formulas
metrics = read_csv("metrics", "metric-formulas.csv")

for _, row in metrics.iterrows():
    metric_id = f"metric:{row['metric']}"

    add_node(
        metric_id, row["metric"], "Construction Metric",
        formula=row["formula"],
        inputs=row["inputs"],
        unit=row["unit"],
        interpretation=row["interpretation"],
        caveats=row["caveats"]
    )

# 8. Trade Sequences
trades = read_csv("schedule", "typical-trade-sequence.csv")

for _, row in trades.iterrows():
    activity_id = f"activity:{row['step']}"

    add_node(
        activity_id, row["activity"], "Construction Activity",
        step=row["step"],
        trade=row["trade"],
        predecessor=row["typical_predecessor"],
        duration_driver=row["duration_driver"],
        common_constraint=row["common_constraint"]
    )

activity_lookup = {
    str(row["activity"]).strip().casefold(): f"activity:{row['step']}"
    for _, row in trades.iterrows()
}

for _, row in trades.iterrows():
    predecessor = str(row["typical_predecessor"]).strip()
    current_id = f"activity:{row['step']}"

    if predecessor.casefold() in activity_lookup:
        predecessor_id = activity_lookup[predecessor.casefold()]
        add_edge(current_id, predecessor_id, "HAS_PREDECESSOR")

# 9. Pay Units
pay_units = read_csv("scope", "pay-units.csv")

for index, row in pay_units.iterrows():
    pay_id = f"pay_unit:{index}"

    add_node(
        pay_id, row["scope_item"], "Pay Unit",
        csi_division=row["csi_division"],
        trade=row["trade"],
        pay_unit=row["pay_unit"],
        measure_basis=row["measure_basis"],
        notes=row["notes"]
    )

    division_id = f"division:{row['csi_division']}"

    if division_id in G:
        add_edge(pay_id, division_id, "CLASSIFIED_UNDER")

# 10. Validate all nodes
for node_id, data in G.nodes(data=True):
    if "node_type" not in data:
        raise ValueError(f"Node is missing node_type: {node_id}")

# 11. Save Knowledge Graph
graph_path = GRAPH_DIR / "construction_graph.graphml"
nx.write_graphml(G, graph_path)

# 12. Save JSON representation
graph_data = nx.node_link_data(G)

with open(
    GRAPH_DIR / "construction_graph.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(graph_data, file, indent=2)

# 13. Generate graph statistics
statistics = {
    "Total Nodes": G.number_of_nodes(),
    "Total Relationships": G.number_of_edges(),
    "Node Types": {}
}

for _, data in G.nodes(data=True):
    node_type = data["node_type"]

    statistics["Node Types"][node_type] = (
        statistics["Node Types"].get(node_type, 0) + 1
    )

with open(
    OUTPUT_DIR / "graph_statistics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(statistics, file, indent=2)

# 14. Display results
print("\nKNOWLEDGE GRAPH CREATED SUCCESSFULLY")
print("Total Nodes:", G.number_of_nodes())
print("Total Relationships:", G.number_of_edges())

print("\nNode Types:")

for node_type, count in statistics["Node Types"].items():
    print(f"{node_type}: {count}")

print("\nSaved files:")
print(graph_path)
print(GRAPH_DIR / "construction_graph.json")
print(OUTPUT_DIR / "graph_statistics.json")
