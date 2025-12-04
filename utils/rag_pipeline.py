# utils/rag_pipeline.py
def rag_search(vectordb, query, threshold=0.65, k=3):
    results = vectordb.similarity_search_with_relevance_scores(query, k=k)

    if not results:
        return None, 0.0

    best_doc, best_score = results[0]

    if best_score < threshold:
        return None, best_score

    context = "\n\n".join([doc.page_content for (doc, sc) in results])
    return context, best_score
