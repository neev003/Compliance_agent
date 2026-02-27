import os
from hybrid_agent import rule_engine, llm_summary_groq

# Load Groq API key from environment variable
GROQ_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_KEY:
    raise ValueError("❌ GROQ_API_KEY is not set. Add it to your environment variables!")

# Example dummy inputs
area_ha = 0.34
avg_drop = 0.27

# Run rule engine (always works)
rule_result = rule_engine(area_ha, avg_drop)
print("RULE OUTPUT:\n", rule_result)

# Run Groq LLM summary (optional, but enabled if API key exists)
summary = llm_summary_groq(rule_result, groq_api_key=GROQ_KEY)
print("\nLLM SUMMARY:\n", summary)
