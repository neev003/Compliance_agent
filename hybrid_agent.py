import json
import requests
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_KEY = os.getenv("GROQ_API_KEY")

# -------------------------
# RULE ENGINE (always works)
# -------------------------

def rule_engine(area_ha, avg_drop):
    # ---- Severity ----
    if area_ha < 0.1:
        severity = "low"
    elif area_ha < 0.5:
        severity = "medium"
    else:
        severity = "high"

    # ---- Risk Categorization ----
    if avg_drop > 0.30:
        risk = "likely vegetation removal"
    elif avg_drop > 0.15:
        risk = "soil exposure / grading"
    else:
        risk = "minor disturbance"

    # ---- Recommended Actions ----
    if severity == "high":
        actions = [
            "Dispatch drone for detailed inspection",
            "Notify environmental supervisor",
            "Record non-compliance investigation"
        ]
    elif severity == "medium":
        actions = [
            "Perform field verification within 48 hours",
            "Update compliance log"
        ]
    else:
        actions = [
            "Monitor area for next update"
        ]

    return {
        "detected_area_ha": area_ha,
        "average_ndvi_drop": float(avg_drop),
        "severity": severity,
        "risk_interpretation": risk,
        "recommended_actions": actions
    }


# ------------------------------------------
# OPTIONAL LLM LAYER (Groq — llama3 preferred)
# ------------------------------------------

def llm_summary_groq(rule_output, groq_api_key=None, model="qwen/qwen3-32b"):
    if groq_api_key is None:
        return "Groq API key not provided — skipping AI summary."

    url = "https://api.groq.com/openai/v1/chat/completions"

    prompt = f"""
    You are an environmental compliance monitoring assistant for EPC oil & gas projects.

    Interpret the following environmental disturbance detection output:

    {json.dumps(rule_output, indent=2)}

    Provide:
    1. What likely happened in plain language.
    2. The compliance risk level explained.
    3. Recommended next steps for the project team.

    Write 5-7 sentences.
    """

    headers = {
        "Authorization": f"Bearer {groq_api_key}",
        "Content-Type": "application/json"
    }

    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 300
    }

    try:
        response = requests.post(url, headers=headers, json=body, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    except Exception as e:
        return f"(LLM unavailable — Groq error: {e})"

