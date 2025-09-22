import re
from functools import lru_cache
import ollama
from database import execute_sql

def call_mistral(prompt: str) -> str:
    """Call LLM (Mistral) and return response content."""
    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system", "content": "You are an expert SQL developer and assistant. Respond appropriately based on context."},
            {"role": "user", "content": prompt}
        ]
    )
    return response["message"]["content"]

@lru_cache(maxsize=50)
def cached_execute_sql(sql: str):
    return execute_sql(sql)

def clean_sql(sql: str) -> str:
    sql = re.sub(r"`", "", sql)
    sql = re.sub(r"^.*?(SELECT|INSERT|UPDATE|DELETE|SHOW|DESCRIBE)", r"\1", sql, flags=re.IGNORECASE|re.DOTALL)
    sql = re.sub(r";.*$", ";", sql, flags=re.DOTALL)
    sql = " ".join(sql.split())
    return sql.strip()

def classify_query(query: str) -> str:
    query_lower = query.lower()
    # Prediction queries
    if any(word in query_lower for word in ["predict", "forecast", "trend", "next 3 years"]):
        return "prediction"
    # Ramp data queries
    ramp_keywords = ["service", "cost", "customer", "revenue", "workshop", "vehicle", "engine", "oil"]
    if any(word in query_lower for word in ramp_keywords):
        return "ramp_data"
    # Everything else → general knowledge
    return "general"

def generate_sql(query: str) -> str:
    """Generate SQL from natural language query using LLM."""
    database_schema = f"""
TABLES & COLUMNS:
1. customer_vehicle_info (customer_id, customer_name, customer_mobile, customer_vehicle_number, vehicle_type, manufactured_year, kilometer_driven, city, state)
2. vehicle_service_summary (vehicle_svc_summary_id, customer_id, vehicle_svc_id, service_date, total_amt, svc_done_dt, kilometer_driven, service_status, location_name)
3. vehicle_service_details (vehicle_svc_details_id, vehicle_svc_id, service_type_cd, service_desc, amount)
4. job_card_details (job_card_id, customer_id, vehicle_svc_id, created_on, problem_desc)
5. employee_info (employee_id, workshop_id, first_name, last_name, designation)
6. workshop_info (workshop_id, workshop_name, city, state)
BUSINESS RULES:
- "service cost" → vehicle_service_summary.total_amt
- "average cost" → AVG(vehicle_service_summary.total_amt)
- "general service" → vehicle_service_details.service_type_cd IN ('GENERAL','GENERAL CHECKUP')
- "unique visitors" → COUNT(DISTINCT customer_id)
- "last quarter" → filter by QUARTER() and YEAR()
- "service history" → rows from vehicle_service_summary joined with customer_vehicle_info
- "brand of engine oil" → vehicle_service_details.service_desc LIKE '%oil%'
- "kilometers run" → vehicle_service_summary.kilometer_driven
- "revenue trend" → SUM(vehicle_service_summary.total_amt) grouped by YEAR(svc_done_dt)
- "vehicle brand" (Audi, BMW, Toyota, etc.) → match using customer_vehicle_info.vehicle_type LIKE '%<brand>%'
- Always join tables using correct keys (vehicle_svc_id, customer_id)
- Only return valid MySQL SQL
- Return ONLY the SQL statement
User Query: '{query}'
"""
    response = call_mistral(database_schema)
    sql = clean_sql(response)
    return sql

def format_answer(query: str, result) -> str:
    """Convert raw SQL results into natural English using LLM."""
    import pandas as pd
    if not result:
        return "I could not find any data for that query."
    if isinstance(result, str):
        return result
    df = pd.DataFrame(result)
    result_preview = df.to_string(index=False)
    prompt = f"""
Convert the following SQL query result into a short, clear English answer. 
Keep it concise and user-friendly.
User Query: {query}
SQL Result:
{result_preview}
Answer:
"""
    response = call_mistral(prompt)
    return response.strip()
