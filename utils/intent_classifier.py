# utils/intent_classifier.py

def classify_intent(llm, query):
    prompt = f"""
Classify the user query into exactly ONE of the following categories:
1. document_question
2. database_question
3. general_question

Query: "{query}"

Return only the category name.
"""
    result = llm(prompt).strip().lower()

    if "document" in result:
        return "document_question"
    elif "database" in result or "sql" in result:
        return "database_question"
    else:
        return "general_question"
