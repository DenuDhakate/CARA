from sentence_transformers import SentenceTransformer, util
import pandas as pd
import os
import re
from datetime import datetime


# ============================================================
# FILE PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

INITIAL_DATA_FILE = os.path.join(
    DATA_DIR,
    "evaluated_routing_data.csv"
)

MEMORY_FILE = os.path.join(
    DATA_DIR,
    "cara_memory.csv"
)


# ============================================================
# CREATE DATA DIRECTORY
# ============================================================

os.makedirs(
    DATA_DIR,
    exist_ok=True
)


# ============================================================
# LOAD HISTORICAL ROUTING DATA
# IMPORTANT:
# ONLY evaluated_routing_data.csv is used as evidence.
# ============================================================

comparison = pd.read_csv(
    INITIAL_DATA_FILE
)


# Make sure required columns exist

if "query" not in comparison.columns:

    raise ValueError(
        "evaluated_routing_data.csv must contain a 'query' column."
    )


if "small_sufficient" not in comparison.columns:

    raise ValueError(
        "evaluated_routing_data.csv must contain a "
        "'small_sufficient' column."
    )


comparison = comparison[
    [
        "query",
        "small_sufficient"
    ]
].copy()


comparison["query"] = (
    comparison["query"]
    .astype(str)
    .str.strip()
)


comparison["small_sufficient"] = pd.to_numeric(
    comparison["small_sufficient"],
    errors="coerce"
).fillna(0).astype(int)


queries = comparison[
    "query"
].tolist()


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# CREATE EMBEDDINGS FOR HISTORICAL QUERIES
# ============================================================

query_embeddings = embedding_model.encode(
    queries,
    convert_to_tensor=True
)


# ============================================================
# MEMORY FILE
# ============================================================

MEMORY_COLUMNS = [
    "query",
    "route",
    "fired_rule",
    "local_reliability",
    "evidence_strength",
    "familiarity",
    "shift_penalty",
    "cara_confidence",
    "small_sufficient",
    "timestamp"
]


if not os.path.exists(
    MEMORY_FILE
):

    pd.DataFrame(
        columns=MEMORY_COLUMNS
    ).to_csv(
        MEMORY_FILE,
        index=False
    )


# Add the new column to existing memory without inventing old rule values.
if os.path.exists(MEMORY_FILE):
    existing_memory = pd.read_csv(MEMORY_FILE)
    if "fired_rule" not in existing_memory.columns:
        existing_memory["fired_rule"] = ""
        existing_memory.to_csv(MEMORY_FILE, index=False)


# ============================================================
# LOAD MEMORY
# IMPORTANT:
# Memory is NOT used for historical evidence.
# It is only used for storing feedback.
# ============================================================

def load_memory():

    try:

        memory = pd.read_csv(
            MEMORY_FILE
        )

    except Exception:

        memory = pd.DataFrame(
            columns=MEMORY_COLUMNS
        )

    if memory.empty:

        return pd.DataFrame(
            columns=MEMORY_COLUMNS
        )

    for column in MEMORY_COLUMNS:

        if column not in memory.columns:

            memory[column] = None

    return memory[
        MEMORY_COLUMNS
    ]


# ============================================================
# SIMPLE QUERY DETECTION
# ============================================================

def is_simple_query(
    query
):

    if not isinstance(
        query,
        str
    ):

        return False

    q = re.sub(
        r"\s+",
        " ",
        query.strip().lower()
    )

    if not q:

        return False


    # --------------------------------------------------------
    # COMPLEX QUERY INDICATORS
    # --------------------------------------------------------

    complex_indicators = (

        "write a python",

        "write code",

        "write a program",

        "implement",

        "function",

        "loop",

        "debug",

        "explain",

        "difference between",

        "compare",

        "design",

        "analyze",

        "analyse",

        "prove",

        "derive",

        "use example number",

        "race condition",

        "deadlock",

        "tradeoff",

        "trade-off",

    )


    if any(
        term in q
        for term in complex_indicators
    ):

        return False


    # --------------------------------------------------------
    # BASIC ARITHMETIC
    # --------------------------------------------------------

    arithmetic_expression = (

        r"[+-]?\d+(?:\.\d+)?"

        r"(?:\s*[\+\-*/%]\s*"

        r"[+-]?\d+(?:\.\d+)?)+"

    )


    if re.fullmatch(
        rf"\(?\s*{arithmetic_expression}\s*\)?[?.!]?",
        q
    ):

        return True


    # --------------------------------------------------------
    # NATURAL LANGUAGE ARITHMETIC
    # --------------------------------------------------------

    arithmetic_patterns = (

        r"calculate\s+[+-]?\d+(?:\.\d+)?\s*[\+\-*/%]\s*[+-]?\d+(?:\.\d+)?[?.!]",

        r"what is\s+[+-]?\d+(?:\.\d+)?\s*(?:plus|minus|times|multiplied by|divided by)\s*[+-]?\d+(?:\.\d+)?[?.!]?",

        r"what is\s+[+-]?\d+(?:\.\d+)?\s*[\+\-*/%]\s*[+-]?\d+(?:\.\d+)?[?.!]?",

        r"what is the sum of\s+\d+(?:\.\d+)?\s+and\s+\d+(?:\.\d+)?[?.!]?",

    )


    if any(
        re.fullmatch(
            pattern,
            q
        )
        for pattern in arithmetic_patterns
    ):

        return True


    # --------------------------------------------------------
    # UNIT CONVERSIONS
    # --------------------------------------------------------

    conversion_patterns = (

        r"convert\s+\d+(?:\.\d+)?\s+kilometers?\s+(?:into|to)\s+meters?[?.!]?",

        r"convert\s+\d+(?:\.\d+)?\s+meters?\s+(?:into|to)\s+kilometers?[?.!]?",

        r"convert\s+\d+(?:\.\d+)?\s+grams?\s+(?:into|to)\s+kilograms?[?.!]?",

        r"convert\s+\d+(?:\.\d+)?\s+kilograms?\s+(?:into|to)\s+grams?[?.!]?",

        r"convert\s+\d+(?:\.\d+)?\s+centimeters?\s+(?:into|to)\s+meters?[?.!]?",

        r"convert\s+\d+(?:\.\d+)?\s+meters?\s+(?:into|to)\s+centimeters?[?.!]?",

    )


    if any(
        re.fullmatch(
            pattern,
            q
        )
        for pattern in conversion_patterns
    ):

        return True


    # --------------------------------------------------------
    # SHORT FACTUAL QUESTIONS
    # --------------------------------------------------------

    short_factual_patterns = (

        r"what is [a-z0-9][a-z0-9 _-]*\??",

        r"define [a-z0-9][a-z0-9 _-]*\??",

    )


    if (
        len(q.split()) <= 4
        and
        any(
            re.fullmatch(
                pattern,
                q
            )
            for pattern in short_factual_patterns
        )
    ):

        return True


    return False


# ============================================================
# FIND SIMILAR HISTORICAL QUERIES
#
# IMPORTANT:
# Searches ONLY evaluated_routing_data.csv
# ============================================================

def find_similar_queries(
    new_query,
    top_k=3
):

    if not queries:

        return []


    new_embedding = embedding_model.encode(
        new_query,
        convert_to_tensor=True
    )


    similarities = util.cos_sim(
        new_embedding,
        query_embeddings
    )[0]


    k = min(
        top_k,
        len(queries)
    )


    top_results = similarities.topk(
        k=k
    )


    similar_indices = (
        top_results.indices
        .cpu()
        .tolist()
    )


    similarity_scores = (
        top_results.values
        .cpu()
        .tolist()
    )


    results = []


    for index, score in zip(
        similar_indices,
        similarity_scores
    ):

        results.append(

            {
                "query":
                    comparison.iloc[index]["query"],

                "similarity":
                    round(
                        float(score),
                        3
                    ),

                "small_sufficient":
                    int(
                        comparison.iloc[index][
                            "small_sufficient"
                        ]
                    )
            }

        )


    return results


# ============================================================
# CALCULATE LOCAL RELIABILITY
# ============================================================

def calculate_local_reliability(
    new_query,
    top_k=3
):

    similar_queries = find_similar_queries(
        new_query,
        top_k=top_k
    )


    if not similar_queries:

        return (
            0.5,
            []
        )


    weighted_success = 0.0

    total_weight = 0.0


    for item in similar_queries:

        similarity = max(
            float(
                item["similarity"]
            ),
            0.0
        )


        success = int(
            item["small_sufficient"]
        )


        weighted_success += (
            similarity * success
        )


        total_weight += similarity


    if total_weight <= 0:

        reliability = 0.5

    else:

        reliability = (
            weighted_success /
            total_weight
        )


    return (
        reliability,
        similar_queries
    )


# ============================================================
# CALCULATE EVIDENCE STRENGTH
# ============================================================

def calculate_evidence_strength(
    evidence
):

    if not evidence:

        return 0.0


    similarities = [

        float(
            item["similarity"]
        )

        for item in evidence

    ]


    if not similarities:

        return 0.0


    return (
        sum(similarities)
        /
        len(similarities)
    )


# ============================================================
# CALCULATE QUERY FAMILIARITY
# ============================================================

def calculate_familiarity(
    evidence
):

    if not evidence:

        return 0.0


    similarities = [

        float(
            item["similarity"]
        )

        for item in evidence

    ]


    if not similarities:

        return 0.0


    max_similarity = max(
        similarities
    )


    average_similarity = (
        sum(similarities)
        /
        len(similarities)
    )


    familiarity = (

        0.60 *
        max_similarity

        +

        0.40 *
        average_similarity

    )


    return max(
        0.0,
        min(
            1.0,
            familiarity
        )
    )


# ============================================================
# DISTRIBUTION SHIFT PENALTY
# ============================================================

def calculate_shift_penalty(
    familiarity,
    shift_threshold=0.40
):

    if familiarity >= shift_threshold:

        penalty = 0.0

    else:

        penalty = (

            shift_threshold
            -
            familiarity

        ) / shift_threshold


    return max(
        0.0,
        min(
            1.0,
            penalty
        )
    )


# ============================================================
# CARA ROUTING
# ============================================================

def cara_route(
    query,
    threshold=0.70,
    top_k=3,
    min_evidence=0.40,
    shift_threshold=0.40
):

    # --------------------------------------------------------
    # STEP 1 — SIMPLE QUERY
    # --------------------------------------------------------

    simple_query = is_simple_query(
        query
    )


    # --------------------------------------------------------
    # STEP 2 — HISTORICAL EVIDENCE
    # --------------------------------------------------------

    local_reliability, evidence = (
        calculate_local_reliability(
            query,
            top_k=top_k
        )
    )


    # --------------------------------------------------------
    # STEP 3 — EVIDENCE STRENGTH
    # --------------------------------------------------------

    evidence_strength = (
        calculate_evidence_strength(
            evidence
        )
    )


    # --------------------------------------------------------
    # STEP 4 — FAMILIARITY
    # --------------------------------------------------------

    familiarity = (
        calculate_familiarity(
            evidence
        )
    )


    # --------------------------------------------------------
    # STEP 5 — DISTRIBUTION SHIFT
    # --------------------------------------------------------

    shift_penalty = (
        calculate_shift_penalty(
            familiarity,
            shift_threshold
        )
    )


    # --------------------------------------------------------
    # STEP 6 — BASE CONFIDENCE
    # --------------------------------------------------------

    base_confidence = (

        0.60 *
        local_reliability

        +

        0.40 *
        evidence_strength

    )


    # --------------------------------------------------------
    # STEP 7 — SHIFT-AWARE CONFIDENCE
    # --------------------------------------------------------

    cara_confidence = (

        base_confidence
        *
        (1.0 - shift_penalty)

    )


    # --------------------------------------------------------
    # STEP 8 — BOUND CONFIDENCE
    # --------------------------------------------------------

    cara_confidence = max(
        0.0,
        min(
            1.0,
            cara_confidence
        )
    )


    # --------------------------------------------------------
    # STEP 9 — ROUTING DECISION
    # --------------------------------------------------------

    if simple_query:
        fired_rule = "simple_query"

        route = "SMALL"

        confidence_status = (
            "SIMPLE QUERY"
        )

        decision_reason = (

            "CARA identified a basic arithmetic, "
            "supported unit-conversion, or short "
            "factual query and selected the Small model."

        )


    elif evidence_strength < min_evidence:
        fired_rule = "min_evidence"

        route = "MEDIUM"

        confidence_status = (
            "LOW EVIDENCE"
        )

        decision_reason = (

            "CARA found insufficiently similar "
            "historical routing evidence and "
            "conservatively selected the Medium model."

        )


    elif shift_penalty > 0.0:
        fired_rule = "distribution_shift"

        route = "MEDIUM"

        confidence_status = (
            "DISTRIBUTION SHIFT"
        )

        decision_reason = (

            "The query has limited familiarity with "
            "historical routing examples. CARA reduced "
            "confidence and selected the Medium model."

        )


    elif cara_confidence >= threshold:
        fired_rule = "threshold_pass"

        route = "SMALL"

        confidence_status = (
            "HIGH CONFIDENCE"
        )

        decision_reason = (

            "Historical evidence and shift-aware "
            "confidence reached the configured "
            "threshold. CARA selected the Small model."

        )


    else:
        fired_rule = "threshold_fail"

        route = "MEDIUM"

        confidence_status = (
            "ESCALATED"
        )

        decision_reason = (

            "Shift-aware confidence did not reach "
            "the configured routing threshold. "
            "CARA escalated the query to the Medium model."

        )


    # --------------------------------------------------------
    # STEP 10 — COMPLETE DECISION
    # --------------------------------------------------------

    return {

        "query":
            query,

        "route":
            route,

        "local_reliability":
            round(
                float(
                    local_reliability
                ),
                3
            ),

        "evidence_strength":
            round(
                float(
                    evidence_strength
                ),
                3
            ),

        "familiarity":
            round(
                float(
                    familiarity
                ),
                3
            ),

        "shift_penalty":
            round(
                float(
                    shift_penalty
                ),
                3
            ),

        "cara_confidence":
            round(
                float(
                    cara_confidence
                ),
                3
            ),

        "fired_rule": fired_rule,

        "confidence_status":
            confidence_status,

        "decision_reason":
            decision_reason,

        "evidence":
            evidence
    }


# ============================================================
# SAVE QUERY TO MEMORY
#
# This does NOT affect historical evidence.
# ============================================================

def save_query_to_memory(
    decision,
    small_sufficient=None
):

    try:

        memory = load_memory()


        new_record = {
            "fired_rule": decision.get("fired_rule", ""),

            "query":
                decision.get(
                    "query",
                    ""
                ),

            "route":
                decision.get(
                    "route",
                    ""
                ),

            "local_reliability":
                decision.get(
                    "local_reliability",
                    0.0
                ),

            "evidence_strength":
                decision.get(
                    "evidence_strength",
                    0.0
                ),

            "familiarity":
                decision.get(
                    "familiarity",
                    0.0
                ),

            "shift_penalty":
                decision.get(
                    "shift_penalty",
                    0.0
                ),

            "cara_confidence":
                decision.get(
                    "cara_confidence",
                    0.0
                ),

            "small_sufficient":
                small_sufficient,

            "timestamp":
                datetime.now().isoformat()

        }


        memory = pd.concat(

            [

                memory,

                pd.DataFrame(
                    [new_record]
                )

            ],

            ignore_index=True

        )


        memory.to_csv(
            MEMORY_FILE,
            index=False
        )


    except Exception as error:

        print(
            f"CARA memory save warning: {error}"
        )


# ============================================================
# UPDATE QUERY OUTCOME
#
# Called by the feedback buttons in app.py.
# ============================================================

def update_query_outcome(
    query,
    small_sufficient
):

    try:

        memory = load_memory()


        if memory.empty:

            return


        matching = (

            memory["query"]
            .astype(str)
            ==
            str(query)

        )


        if not matching.any():

            return


        matching_indices = (
            memory.index[
                matching
            ]
        )


        latest_index = (
            matching_indices[-1]
        )


        memory.at[
            latest_index,
            "small_sufficient"
        ] = int(
            small_sufficient
        )


        memory.to_csv(
            MEMORY_FILE,
            index=False
        )


    except Exception as error:

        print(
            f"CARA feedback warning: {error}"
        )