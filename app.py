
import streamlit as st
import networkx as nx
import pandas as pd
from pathlib import Path

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="InfraNexus | Construction Intelligence",
    page_icon="🏗️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
GRAPH_PATH = BASE_DIR / "knowledge_graph" / "construction_graph.graphml"


# ---------------------------------
# LOAD KNOWLEDGE GRAPH
# ---------------------------------

@st.cache_resource
def load_graph():
    if not GRAPH_PATH.exists():
        return None
    return nx.read_graphml(GRAPH_PATH)


G = load_graph()


# ---------------------------------
# BRANDING
# ---------------------------------

st.title("🏗️ InfraNexus")

st.subheader(
    "Construction Knowledge & Intelligence Platform"
)

st.markdown(
    """
    Explore connected construction knowledge, discover
    technical information, and gain insights from
    construction reference data.
    """
)

st.caption(
    "Connecting Construction Knowledge Through Intelligence"
)

st.divider()


if G is None:
    st.error("Knowledge graph file not found.")
    st.info("Run: python src/build_knowledge_graph.py")
    st.stop()


# ---------------------------------
# GRAPH STATISTICS
# ---------------------------------

total_nodes = G.number_of_nodes()
total_edges = G.number_of_edges()

node_types = {}

for node, data in G.nodes(data=True):
    node_type = data.get("node_type", "Unknown")
    node_types[node_type] = node_types.get(node_type, 0) + 1


col1, col2, col3 = st.columns(3)

col1.metric("Knowledge Nodes", total_nodes)
col2.metric("Relationships", total_edges)
col3.metric("Knowledge Categories", len(node_types))


st.divider()


# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.title("🏗️ InfraNexus")

st.sidebar.caption("Construction Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Explore Knowledge Graph",
        "Search Construction Data",
        "View Relationships"
    ]
)


# ---------------------------------
# DASHBOARD
# ---------------------------------

if page == "Dashboard":

    st.header("Platform Overview")

    st.write(
        "InfraNexus organizes construction reference "
        "information into an interconnected knowledge graph."
    )

    st.subheader("Knowledge Category Distribution")

    distribution = pd.DataFrame(
        list(node_types.items()),
        columns=["Knowledge Category", "Number of Records"]
    )

    st.bar_chart(
        distribution.set_index("Knowledge Category")
    )

    st.subheader("Available Construction Knowledge")

    st.dataframe(
        distribution,
        use_container_width=True,
        hide_index=True
    )


# ---------------------------------
# EXPLORE KNOWLEDGE GRAPH
# ---------------------------------

elif page == "Explore Knowledge Graph":

    st.header("Explore Construction Knowledge")

    selected_type = st.selectbox(
        "Select a construction category",
        sorted(node_types.keys())
    )

    records = []

    for node_id, data in G.nodes(data=True):

        if data.get("node_type") == selected_type:

            records.append({
                "Node ID": node_id,
                "Name": data.get("label", ""),
                "Details": str({
                    key: value
                    for key, value in data.items()
                    if key not in ["label", "node_type"]
                })
            })

    if records:

        st.success(
            f"Found {len(records)} records in {selected_type}."
        )

        st.dataframe(
            pd.DataFrame(records),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("No records found.")


# ---------------------------------
# SEARCH CONSTRUCTION DATA
# ---------------------------------

elif page == "Search Construction Data":

    st.header("Search Construction Knowledge")

    search_text = st.text_input(
        "Search construction terms, materials, cost codes or keywords",
        placeholder="Example: concrete, excavation, cost code..."
    )

    if search_text:

        results = []

        for node_id, data in G.nodes(data=True):

            searchable_text = " ".join(
                [str(node_id)] +
                [str(value) for value in data.values()]
            )

            if search_text.casefold() in searchable_text.casefold():

                results.append({
                    "Node ID": node_id,
                    "Name": data.get("label", ""),
                    "Category": data.get("node_type", "Unknown"),
                    "Details": str({
                        key: value
                        for key, value in data.items()
                        if key not in ["label", "node_type"]
                    })
                })

        if results:

            st.success(
                f"{len(results)} matching records found."
            )

            st.dataframe(
                pd.DataFrame(results),
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning("No matching records found.")


# ---------------------------------
# VIEW RELATIONSHIPS
# ---------------------------------

elif page == "View Relationships":

    st.header("Explore Knowledge Connections")

    node_options = {
        data.get("label", node_id): node_id
        for node_id, data in G.nodes(data=True)
    }

    selected_label = st.selectbox(
        "Select a construction entity",
        sorted(node_options.keys())
    )

    selected_node = node_options[selected_label]

    node_data = G.nodes[selected_node]

    st.subheader("Selected Entity")

    st.write("**Name:**", node_data.get("label", ""))
    st.write("**Category:**", node_data.get("node_type", "Unknown"))

    st.subheader("Connected Entities")

    relationships = []

    for _, target, edge_data in G.out_edges(
        selected_node, data=True
    ):

        relationships.append({
            "Relationship": edge_data.get("relationship", ""),
            "Connected Entity": G.nodes[target].get("label", target),
            "Connected Category": G.nodes[target].get("node_type", "Unknown"),
            "Direction": "Outgoing"
        })

    for source, _, edge_data in G.in_edges(
        selected_node, data=True
    ):

        relationships.append({
            "Relationship": edge_data.get("relationship", ""),
            "Connected Entity": G.nodes[source].get("label", source),
            "Connected Category": G.nodes[source].get("node_type", "Unknown"),
            "Direction": "Incoming"
        })

    if relationships:

        st.dataframe(
            pd.DataFrame(relationships),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No connected relationships found for this entity.")


# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.markdown(
    "**InfraNexus** | Construction Knowledge & Intelligence Platform"
)

st.caption(
    "Powered by Python, Pandas, NetworkX and Streamlit"
)
