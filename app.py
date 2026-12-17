
import streamlit as st
import networkx as nx
import pandas as pd
from pathlib import Path
from google import genai
import re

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

GEMINI_MODEL = "gemini-3.5-flash-lite"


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
# GEMINI CLIENT
# ---------------------------------

def get_gemini_client():
    try:
        api_key = st.secrets["GEMINI_API_KEY"]

        if not api_key:
            return None

        return genai.Client(api_key=api_key)

    except Exception:
        return None


# ---------------------------------
# KNOWLEDGE CATEGORY HELPERS
# ---------------------------------

def normalise_type(value):
    """Convert a graph node type into a comparable lowercase phrase."""
    return re.sub(
        r"[_\-]+",
        " ",
        str(value)
    ).strip().casefold()


def get_node_types(graph):

    counts = {}

    for _, data in graph.nodes(data=True):

        node_type = str(data.get("node_type", "Unknown"))

        counts[node_type] = counts.get(node_type, 0) + 1

    return counts


CATEGORY_SYNONYMS = {

    "material": [
        "material",
        "materials",
        "construction material",
        "construction materials",
        "earthwork material",
        "earthwork materials"
    ],

    "construction term": [
        "term",
        "terms",
        "construction term",
        "construction terms",
        "definition",
        "definitions",
        "glossary"
    ],

    "measurement unit": [
        "measurement unit",
        "measurement units",
        "unit",
        "units"
    ],

    "unit conversion": [
        "unit conversion",
        "unit conversions",
        "conversion",
        "conversions",
        "convert"
    ],

    "cost code": [
        "cost code",
        "cost codes",
        "csi code",
        "csi codes"
    ],

    "csi division": [
        "csi division",
        "csi divisions",
        "division",
        "divisions"
    ],

    "construction activity": [
        "construction activity",
        "construction activities",
        "activity",
        "activities"
    ],

    "construction metric": [
        "construction metric",
        "construction metrics",
        "metric",
        "metrics"
    ],

    "pay unit": [
        "pay unit",
        "pay units",
        "payment unit",
        "payment units"
    ]
}


def contains_phrase(text, phrase):
    """Check for a whole phrase rather than an accidental substring."""

    text = normalise_type(text)
    phrase = normalise_type(phrase)

    if not text or not phrase:
        return False

    return re.search(
        rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])",
        text
    ) is not None


def detect_requested_categories(question, graph):

    q = normalise_type(question)

    available_types = get_node_types(graph)

    requested = []

    for actual_type in available_types:

        actual_normal = normalise_type(actual_type)

        if contains_phrase(q, actual_normal):
            requested.append(actual_type)

    for category_key, synonyms in CATEGORY_SYNONYMS.items():

        if any(contains_phrase(q, synonym) for synonym in synonyms):

            for actual_type in available_types:

                actual_normal = normalise_type(actual_type)

                if category_key == "material":

                    if actual_normal in {
                        "material",
                        "earthwork material"
                    }:
                        requested.append(actual_type)

                elif category_key in actual_normal:

                    requested.append(actual_type)

    return list(dict.fromkeys(requested))


# ---------------------------------
# KNOWLEDGE GRAPH RETRIEVAL
# ---------------------------------

STOP_WORDS = {
    "what", "which", "where", "when", "who", "why", "how",
    "the", "is", "are", "was", "were", "a", "an", "and",
    "or", "of", "to", "in", "on", "for", "with", "from",
    "about", "explain", "describe", "tell", "me", "please",
    "does", "do", "can", "could", "would", "should",
    "give", "show", "find", "information", "details",
    "available", "list", "include", "included", "construction"
}


def retrieve_knowledge(question, graph, limit=40):
    """
    Retrieve category lists when a category is requested.

    For entity questions:
    1. Prioritise exact node-label matches.
    2. Identify related label matches separately.
    3. Use attribute keyword matches only as a fallback.
    """

    requested_categories = detect_requested_categories(
        question,
        graph
    )

    # Category-list questions should return every record
    # in the requested category.

    if requested_categories:

        category_results = []

        for node_id, data in graph.nodes(data=True):

            if data.get("node_type") in requested_categories:

                category_results.append({

                    "score": 100,

                    "match_type": "category",

                    "node_id": str(node_id),

                    "label": str(data.get("label", "")),

                    "node_type": str(
                        data.get("node_type", "Unknown")
                    ),

                    "attributes": {
                        key: str(value)
                        for key, value in data.items()
                        if key not in ["label", "node_type"]
                    }
                })

        if category_results:
            return category_results

    # Identify graph labels explicitly mentioned
    # in the user's question.

    question_normal = normalise_type(question)

    mentioned_labels = []

    for node_id, data in graph.nodes(data=True):

        label = str(data.get("label", "")).strip()

        normal_label = normalise_type(label)

        if normal_label and contains_phrase(
            question_normal,
            normal_label
        ):

            mentioned_labels.append(
                (len(normal_label.split()), node_id, data)
            )

    mentioned_labels.sort(
        key=lambda item: item[0],
        reverse=True
    )

    # Use the longest explicitly mentioned labels
    # as the entity anchors.

    anchor_labels = []

    if mentioned_labels:

        longest_length = mentioned_labels[0][0]

        anchor_labels = [
            (node_id, data)
            for length, node_id, data in mentioned_labels
            if length == longest_length
        ]

    if anchor_labels:

        anchor_terms = set()

        for _, data in anchor_labels:

            anchor_terms.update(
                re.findall(
                    r"[a-z0-9]+",
                    normalise_type(data.get("label", ""))
                )
            )

        generic_terms = {
            "and", "the", "for", "with", "from",
            "unit", "units", "material", "materials",
            "construction", "system", "systems"
        }

        anchor_terms = {
            term for term in anchor_terms
            if len(term) > 2 and term not in generic_terms
        }

        results = []

        anchor_ids = {
            str(node_id)
            for node_id, _ in anchor_labels
        }

        for node_id, data in graph.nodes(data=True):

            label = str(data.get("label", "")).strip()

            label_terms = set(
                re.findall(
                    r"[a-z0-9]+",
                    normalise_type(label)
                )
            )

            if str(node_id) in anchor_ids:

                match_type = "direct"
                score = 100

            elif anchor_terms and anchor_terms.intersection(label_terms):

                match_type = "related"

                score = (
                    30 +
                    len(anchor_terms.intersection(label_terms))
                )

            else:
                continue

            results.append({

                "score": score,

                "match_type": match_type,

                "node_id": str(node_id),

                "label": label,

                "node_type": str(
                    data.get("node_type", "Unknown")
                ),

                "attributes": {
                    key: str(value)
                    for key, value in data.items()
                    if key not in ["label", "node_type"]
                }
            })

        results.sort(
            key=lambda item: (
                0 if item["match_type"] == "direct" else 1,
                -item["score"],
                item["label"].casefold()
            )
        )

        return results[:limit]

    # Fallback keyword search.
    # Uses whole-word matching instead of accidental
    # substring matches.

    words = {
        word.casefold()
        for word in re.findall(
            r"[a-zA-Z0-9_]+",
            question
        )
    }

    keywords = {
        word
        for word in words
        if len(word) > 2 and word not in STOP_WORDS
    }

    if not keywords:
        return []

    results = []

    for node_id, data in graph.nodes(data=True):

        label = str(data.get("label", ""))

        attributes = {
            key: str(value)
            for key, value in data.items()
            if key not in ["label", "node_type"]
        }

        searchable_text = (
            str(node_id) + " " +
            label + " " +
            str(data.get("node_type", "")) + " " +
            " ".join(attributes.values())
        ).casefold()

        searchable_words = set(
            re.findall(
                r"[a-z0-9]+",
                searchable_text
            )
        )

        matched_keywords = keywords.intersection(
            searchable_words
        )

        score = len(matched_keywords) * 2

        if score > 0:

            results.append({

                "score": score,

                "match_type": "keyword",

                "node_id": str(node_id),

                "label": label,

                "node_type": str(
                    data.get("node_type", "Unknown")
                ),

                "attributes": attributes
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:limit]


# ---------------------------------
# PREPARE GRAPH EVIDENCE
# ---------------------------------

def prepare_evidence(results, graph):

    evidence = []

    for item in results:

        node_id = item["node_id"]

        record = {

            "Match type": item.get(
                "match_type",
                "keyword"
            ),

            "Node ID": node_id,

            "Name": item["label"],

            "Category": item["node_type"],

            "Details": item["attributes"]
        }

        evidence.append(str(record))

        if node_id not in graph:
            continue

        # Outgoing relationships

        for source, target, edge_data in graph.out_edges(
            node_id,
            data=True
        ):

            connected = graph.nodes[target]

            evidence.append(
                "Related graph relationship: "
                + str(graph.nodes[source].get("label", source))
                + " --"
                + str(edge_data.get("relationship", "connected to"))
                + "--> "
                + str(connected.get("label", target))
                + " | Category: "
                + str(connected.get("node_type", "Unknown"))
            )

        # Incoming relationships

        for source, target, edge_data in graph.in_edges(
            node_id,
            data=True
        ):

            connected = graph.nodes[source]

            evidence.append(
                "Related graph relationship: "
                + str(connected.get("label", source))
                + " --"
                + str(edge_data.get("relationship", "connected to"))
                + "--> "
                + str(graph.nodes[target].get("label", target))
                + " | Category: "
                + str(connected.get("node_type", "Unknown"))
            )

    return list(dict.fromkeys(evidence))


# ---------------------------------
# ASK GEMINI AND CLASSIFY COVERAGE
# ---------------------------------

def ask_gemini(question, evidence):

    client = get_gemini_client()

    if client is None:

        raise ValueError(
            "Gemini API key is missing or could not be loaded. "
            "Check .streamlit/secrets.toml."
        )

    context = "\n".join(evidence)

    prompt = f"""
You are the AI assistant of InfraNexus,
a Construction Knowledge and Intelligence Platform.

Your task is to answer the user's question using ONLY
the supplied construction knowledge graph evidence.

FIRST, classify how much of the question is supported.

Use exactly one of these three statuses:

SUPPORTED:
The evidence contains enough information to answer
all important parts of the user's question.

PARTIALLY_SUPPORTED:
The evidence answers some important parts of the
question, but other requested information is missing.

NOT_SUPPORTED:
The evidence does not contain enough relevant
information to answer the question.

STRICT RULES:

1. Use only the supplied knowledge graph evidence.
2. Never invent construction data, values, formulas,
   definitions, units or relationships.
3. Never use outside knowledge to fill missing information.
4. Check every important part of the user's question.
5. A matching keyword alone does not prove that
   the question is supported.
6. If only a material name is available, do not invent
   its applications or functions.
7. Clearly explain which information is available
   and which information is missing.
8. Treat records marked DIRECT as direct matches to
   the entity explicitly named in the question.
9. Treat records marked RELATED as related records,
   not as the same entity. Put them in a separate
   Related records section when useful.
10. Do not describe a related material as the exact
    material asked about. For example, Asphalt concrete
    and Precast concrete are not the same record as Concrete.
11. Use graph relationships as supporting context,
    and identify them as relationships.
12. If the evidence contains a list of records,
    list the actual names found in those records.
13. Do not claim that information is missing when
    the supplied evidence actually contains it.
14. Explain in simple language.

Return your response in this exact format:

STATUS: SUPPORTED

ANSWER:
Direct matches:
- Explain information from direct matches.

Related records:
- Include only useful related records, clearly labelled.
- Omit this section if there are no useful related records.

OR

STATUS: PARTIALLY_SUPPORTED

ANSWER:
Explain what information is available and what is missing.

OR

STATUS: NOT_SUPPORTED

ANSWER:
Explain that the knowledge graph does not contain
enough relevant information to answer.

KNOWLEDGE GRAPH EVIDENCE:

{context}

USER QUESTION:

{question}
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    result = response.text

    if not result:

        raise ValueError(
            "Gemini returned an empty response."
        )

    result = result.strip()

    # Extract the status returned by Gemini.

    status_match = re.search(
        r"STATUS\s*:\s*(SUPPORTED|PARTIALLY_SUPPORTED|NOT_SUPPORTED)",
        result,
        re.IGNORECASE
    )

    if status_match:

        status_value = status_match.group(1).upper()

        status_mapping = {

            "SUPPORTED": "Supported",

            "PARTIALLY_SUPPORTED": "Partially Supported",

            "NOT_SUPPORTED": "Not Supported"
        }

        status = status_mapping[status_value]

    else:

        # If Gemini does not return a valid status,
        # do not incorrectly claim full support.

        status = "Partially Supported"

    # Extract the answer separately from the status.

    answer_match = re.search(
        r"ANSWER\s*:\s*(.*)",
        result,
        re.IGNORECASE | re.DOTALL
    )

    if answer_match:

        answer = answer_match.group(1).strip()

    else:

        answer = result

    return status, answer


# ---------------------------------
# SUGGESTED QUESTIONS
# ---------------------------------

def build_suggested_questions(graph):

    types = get_node_types(graph)

    questions = []

    suggestion_templates = {

        "Material":
            "What construction materials are available in the knowledge graph?",

        "Earthwork Material":
            "What earthwork materials are available?",

        "Construction Term":
            "What construction terms are available?",

        "Measurement Unit":
            "What measurement units are available?",

        "Unit Conversion":
            "What unit conversions are available?",

        "Cost Code":
            "What cost codes are available?",

        "CSI Division":
            "What CSI divisions are available?",

        "Construction Activity":
            "What construction activities are available?",

        "Construction Metric":
            "What construction metrics are available?",

        "Pay Unit":
            "What pay units are available?"
    }

    for actual_type in types:

        for template_type, question in suggestion_templates.items():

            if normalise_type(actual_type) == normalise_type(
                template_type
            ):

                questions.append(question)

    if not questions:

        questions.append(
            "What categories of information are available?"
        )

    return questions[:8]


# ---------------------------------
# BRANDING
# ---------------------------------

st.title("🏗️ InfraNexus")

st.subheader(
    "Construction Knowledge & Intelligence Platform"
)

st.markdown(
    """
    Explore connected construction knowledge, discover technical
    information, and gain insights from construction reference data.
    """
)

st.caption(
    "Connecting Construction Knowledge Through Intelligence"
)

st.divider()


if G is None:

    st.error("Knowledge graph file not found.")

    st.info(
        "Run: python src/build_knowledge_graph.py"
    )

    st.stop()


# ---------------------------------
# GRAPH STATISTICS
# ---------------------------------

total_nodes = G.number_of_nodes()

total_edges = G.number_of_edges()

node_types = get_node_types(G)

col1, col2, col3 = st.columns(3)

col1.metric("Knowledge Nodes", total_nodes)

col2.metric("Relationships", total_edges)

col3.metric("Knowledge Categories", len(node_types))

st.divider()


# ---------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.title("🏗️ InfraNexus")

st.sidebar.caption(
    "Construction Intelligence Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Explore Knowledge Graph",
        "Search Construction Data",
        "View Relationships",
        "AI Assistant"
    ]
)


# ---------------------------------
# DASHBOARD
# ---------------------------------

if page == "Dashboard":

    st.header("Platform Overview")

    st.write(
        "InfraNexus organizes construction reference information "
        "into an interconnected knowledge graph."
    )

    st.subheader("Knowledge Category Distribution")

    distribution = pd.DataFrame(
        list(node_types.items()),
        columns=[
            "Knowledge Category",
            "Number of Records"
        ]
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

        str(data.get("label", node_id)): node_id

        for node_id, data in G.nodes(data=True)
    }

    selected_label = st.selectbox(
        "Select a construction entity",
        sorted(node_options.keys())
    )

    selected_node = node_options[selected_label]

    node_data = G.nodes[selected_node]

    st.subheader("Selected Entity")

    st.write(
        "**Name:**",
        node_data.get("label", "")
    )

    st.write(
        "**Category:**",
        node_data.get("node_type", "Unknown")
    )

    st.subheader("Connected Entities")

    relationships = []

    for _, target, edge_data in G.out_edges(
        selected_node,
        data=True
    ):

        relationships.append({

            "Relationship": edge_data.get("relationship", ""),

            "Connected Entity": G.nodes[target].get(
                "label",
                target
            ),

            "Connected Category": G.nodes[target].get(
                "node_type",
                "Unknown"
            ),

            "Direction": "Outgoing"
        })

    for source, _, edge_data in G.in_edges(
        selected_node,
        data=True
    ):

        relationships.append({

            "Relationship": edge_data.get("relationship", ""),

            "Connected Entity": G.nodes[source].get(
                "label",
                source
            ),

            "Connected Category": G.nodes[source].get(
                "node_type",
                "Unknown"
            ),

            "Direction": "Incoming"
        })

    if relationships:

        st.dataframe(
            pd.DataFrame(relationships),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No connected relationships found for this entity."
        )


# ---------------------------------
# AI ASSISTANT
# ---------------------------------

elif page == "AI Assistant":

    st.header("🤖 InfraNexus AI Assistant")

    st.write(
        "Ask questions about the construction knowledge stored in "
        "InfraNexus. Answers are generated using retrieved graph records."
    )

    st.info(
        "InfraNexus answers using information available in its "
        "knowledge graph. If information is missing, the assistant "
        "will identify the limitation instead of inventing an answer."
    )

    # ---------------------------------
    # KNOWLEDGE GRAPH COVERAGE
    # ---------------------------------

    with st.expander(
        "📚 Knowledge Graph Coverage",
        expanded=True
    ):

        coverage_df = pd.DataFrame(
            [
                {
                    "Category": category,
                    "Available records": count
                }

                for category, count in sorted(node_types.items())
            ]
        )

        st.dataframe(
            coverage_df,
            use_container_width=True,
            hide_index=True
        )

    # ---------------------------------
    # SUGGESTED QUESTIONS
    # ---------------------------------

    st.subheader("💡 Suggested Questions")

    st.caption(
        "These examples are based on categories currently present "
        "in the knowledge graph. You can also type your own question below."
    )

    suggestions = build_suggested_questions(G)

    suggestion_columns = st.columns(2)

    for index, suggestion in enumerate(suggestions):

        with suggestion_columns[index % 2]:

            if st.button(
                suggestion,
                key=f"suggested_question_{index}"
            ):

                st.session_state["pending_question"] = suggestion

    # ---------------------------------
    # CHAT HISTORY
    # ---------------------------------

    if "chat_history" not in st.session_state:

        st.session_state.chat_history = []

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # ---------------------------------
    # USER QUESTION
    # ---------------------------------

    typed_question = st.chat_input(
        "Ask a construction-related question..."
    )

    question = typed_question or st.session_state.pop(
        "pending_question",
        None
    )

    if question:

        st.session_state.chat_history.append({

            "role": "user",

            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching the knowledge graph and preparing your answer..."
            ):

                try:

                    retrieved = retrieve_knowledge(
                        question,
                        G
                    )

                    # ---------------------------------
                    # NO RELEVANT RECORDS FOUND
                    # ---------------------------------

                    if not retrieved:

                        status = "Not Supported"

                        answer = (
                            "I couldn't find relevant information for this "
                            "question in the current InfraNexus knowledge graph. "
                            "Try a question about one of the categories shown "
                            "in Knowledge Graph Coverage, or use a suggested "
                            "question."
                        )

                    # ---------------------------------
                    # RECORDS FOUND - ASK GEMINI
                    # ---------------------------------

                    else:

                        evidence = prepare_evidence(
                            retrieved,
                            G
                        )

                        status, answer = ask_gemini(
                            question,
                            evidence
                        )

                        direct_count = sum(
                            1 for item in retrieved
                            if item.get("match_type") == "direct"
                        )

                        related_count = sum(
                            1 for item in retrieved
                            if item.get("match_type") == "related"
                        )

                        st.caption(
                            f"Retrieved {len(retrieved)} knowledge graph records. "
                            f"Direct matches: {direct_count} | "
                            f"Related matches: {related_count}. "
                            "Retrieved records do not guarantee that every part "
                            "of the question is covered."
                        )

                    # ---------------------------------
                    # DISPLAY COVERAGE STATUS
                    # ---------------------------------

                    if status == "Supported":

                        st.success(
                            "Coverage Status: Supported"
                        )

                    elif status == "Partially Supported":

                        st.warning(
                            "Coverage Status: Partially Supported"
                        )

                    else:

                        st.error(
                            "Coverage Status: Not Supported"
                        )

                    # ---------------------------------
                    # DISPLAY ANSWER
                    # ---------------------------------

                    st.markdown(answer)

                    st.session_state.chat_history.append({

                        "role": "assistant",

                        "content": (
                            f"**Coverage Status: {status}**\n\n"
                            + answer
                        )
                    })

                except Exception as error:

                    st.error(
                        "Unable to generate an AI response. "
                        "Please check your API configuration and try again."
                    )

                    st.caption(str(error))

    # ---------------------------------
    # CLEAR CHAT
    # ---------------------------------

    if st.session_state.chat_history:

        if st.button("Clear conversation"):

            st.session_state.chat_history = []

            st.rerun()


# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.markdown(
    "**InfraNexus** | Construction Knowledge & Intelligence Platform"
)

st.caption(
    "Powered by Python, Pandas, NetworkX, Streamlit and Google Gemini"
)
