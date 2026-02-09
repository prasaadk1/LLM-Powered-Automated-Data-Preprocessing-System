
# MASTER AGENT

import pandas as pd
from typing import TypedDict, Dict, Any, List

from langgraph.graph import StateGraph, END
from langchain_community.chat_models import ChatOllama

from Agents.EDA_agent import run_eda
from Agents.Data_Clean_agent import preprocess_data
from Agents.Visualization_agent import run_visualization

import os


llm = ChatOllama(
    model="mistral:7b-instruct-q4_K_M",
    temperature=0.2,
    num_ctx=1024,   # safer
    num_thread=6    # CPU optimized
)


# -------------------------
# STATE
# -------------------------

class AgentState(TypedDict):
    file_path: str
    raw_df: pd.DataFrame
    plot_paths: List[str]
    eda_output: Dict[str, Any]
    eda_summary_text: str
    clean_df: pd.DataFrame


# -------------------------
# HELPERS
# -------------------------

def format_eda_output(eda: Dict[str, Any]) -> str:
    blocks = []
    for k, v in eda.items():
        blocks.append(f"\n=== {k.upper()} ===")
        if hasattr(v, "to_string"):
            blocks.append(v.to_string())
        else:
            blocks.append(str(v))
    return "\n".join(blocks)


def compact_eda_for_llm(eda):

    parts = []

    parts.append(f"Shape: {eda['shape']}")
    parts.append(f"Duplicates: {eda['duplicates']}")

    dq = eda["data_quality"]
    parts.append(f"Constant columns: {dq['constant_columns']}")
    parts.append(f"High missing columns: {dq['high_missing_columns']}")

    parts.append(f"Highly correlated pairs: {eda['highly_correlated_pairs'][:5]}")

    parts.append("Outlier summary:")
    parts.append(eda["outlier_severity"].head().to_string())

    parts.append(f"Health alerts: {eda['health_report']}")

    return "\n".join(parts)


def load_data_node(state: AgentState) -> AgentState:

    path = state["file_path"]
    ext = path.split(".")[-1].lower()

    try:

        # ---------------- CSV ----------------
        if ext == "csv":
            df = pd.read_csv(path)


        # ---------------- EXCEL ----------------
        elif ext in ["xlsx", "xls"]:
            df = pd.read_excel(path)


        # ---------------- PARQUET ----------------
        elif ext == "parquet":
            df = pd.read_parquet(path)


        # ---------------- ORC ----------------
        elif ext == "orc":
            df = pd.read_orc(path)


        else:
            raise ValueError(
                "Unsupported file type. Please upload CSV, Excel, Parquet, or ORC file."
            )


        # ---------------- Column Standardization ----------------

        df.columns = (
            df.columns
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(" ", "_")
            .str.replace("-", "_")
        )

        return {
            **state,
            "raw_df": df
        }

    except Exception as e:
        raise RuntimeError(f"File loading failed: {str(e)}")



# 2️⃣ Visualization Agent Node
def visualization_node(state: AgentState) -> AgentState:

    plots = run_visualization(state["raw_df"])

    return {
        **state,
        "plot_paths": plots
    }


# 3️⃣ EDA Agent Node
def eda_node(state: AgentState) -> AgentState:

    eda = run_eda(state["raw_df"])

    return {
        **state,
        "eda_output": eda
    }


# 4️⃣ Preprocessing Agent Node
def preprocess_node(state: AgentState) -> AgentState:

    clean = preprocess_data(state["raw_df"])

    return {
        **state, 
        "clean_df": clean
    }


# 5️⃣ LLM Summary Agent Node
def summarize_node(state: AgentState) -> AgentState:

    compact_text = compact_eda_for_llm(state["eda_output"])

    prompt = f"""
You are a Senior Data Scientist preparing a professional Exploratory Data Analysis (EDA) report 
for business stakeholders and machine learning engineers.

Your task is to generate a highly detailed, structured, and actionable EDA report.

=====================
REPORT REQUIREMENTS
=====================

1. Minimum length: 300+ words
2. Use clear section headings
3. Use bullet points under each section
4. Write in professional business tone
5. Reference numerical trends wherever possible
6. Avoid generic statements
7. Provide actionable recommendations

=====================
REPORT STRUCTURE
=====================

Use the following format exactly:

1. Executive Summary
- High-level business insights
- Overall dataset health
- Major risks and opportunities

2. Dataset Overview
- Dataset shape interpretation
- Duplicate impact
- Feature distribution insights

3. Data Quality Assessment
- Missing values analysis
- Constant and low-variance columns
- Data leakage or reliability risks

4. Correlation & Multicollinearity Analysis
- Highly correlated features impact
- Feature redundancy risks
- Feature selection suggestions

5. Outlier & Anomaly Impact Analysis
- Outlier severity interpretation
- Business impact of extreme values
- Whether to cap, transform, or remove

6. Feature Engineering Recommendations
- Encoding strategies
- Scaling approaches
- New feature creation ideas

7. Modeling Readiness Assessment
- Suitability for ML training
- Train-test split strategy
- Cross-validation recommendations

8. Visualization Strategy
- Distribution plots
- Correlation heatmap
- Boxplots for outliers
- Missing value heatmap
- Target variable plots (if present)

9. Business Recommendations
- Operational improvements
- Risk mitigation actions
- Data collection improvements

=====================
EDA DATA
=====================

{compact_text}

=====================
OUTPUT INSTRUCTIONS
=====================
**DO NOT REPEAT ANY POINTS**
- Convert numbers into insights
- Use bullet points
- Maintain report formatting
- Produce minimum 500 words
"""

    summary = llm.invoke(prompt).content

    return {
        **state,
        "eda_summary_text": summary
    }


# -------------------------
# GRAPH PIPELINE
# -------------------------

graph = StateGraph(AgentState)

graph.add_node("load_data", load_data_node)
graph.add_node("visualize", visualization_node)
graph.add_node("eda", eda_node)
graph.add_node("preprocess", preprocess_node)
graph.add_node("summarize", summarize_node)

graph.set_entry_point("load_data")

# Pipeline Flow:
# Load → Visualize → EDA → Clean → Summary

graph.add_edge("load_data", "visualize")
graph.add_edge("visualize", "eda")
graph.add_edge("eda", "preprocess")
graph.add_edge("preprocess", "summarize")
graph.add_edge("summarize", END)

master_agent = graph.compile()


# -------------------------
# STREAMLIT PIPELINE HOOK
# -------------------------

def run_pipeline(file_path: str):

    result = master_agent.invoke({
        "file_path": file_path
    })

    return {
        "eda_summary": result["eda_summary_text"],
        "clean_df": result["clean_df"],
        "raw_df": result["raw_df"],
        "plot_paths": result["plot_paths"]
    }
