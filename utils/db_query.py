# utils/db_query.py
import mysql.connector
import json
import sys
import os

# Add parent directory to path to import db_config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db_config import DB_HOST, DB_USER, DB_PASS, DB_NAME

def connect_db():
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASS,
        database=DB_NAME
    )

def generate_sql(llm, question):
    prompt = f"""
Convert the following question into a SAFE SQL query.
Return JSON strictly in this format:
{{ "sql": "SELECT ...;" }}

Question: {question}
"""
    try:
        sql_json = llm(prompt)
        # Try to extract JSON from the response if it's wrapped in text
        sql_json = sql_json.strip()
        # Remove markdown code blocks if present
        if sql_json.startswith("```"):
            lines = sql_json.split("\n")
            sql_json = "\n".join(lines[1:-1])
        elif sql_json.startswith("```json"):
            lines = sql_json.split("\n")
            sql_json = "\n".join(lines[1:-1])
        
        sql_dict = json.loads(sql_json)
        return sql_dict.get("sql", None)
    except json.JSONDecodeError as e:
        print(f"Error parsing SQL JSON: {e}")
        return None
    except Exception as e:
        print(f"Error generating SQL: {e}")
        return None

def run_sql(sql):
    try:
        db = connect_db()
        cursor = db.cursor(dictionary=True)
        cursor.execute(sql)
        results = cursor.fetchall()
        cursor.close()
        db.close()
        return results
    except mysql.connector.Error as e:
        return f"Database error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"
