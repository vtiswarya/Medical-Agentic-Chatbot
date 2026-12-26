from app.knowledge import search_kb

results = search_kb(
    "What are the common symptoms of diabetes?"
)

for i, result in enumerate(results, start=1):

    print(f"\nResult {i}")
    print("Page:", result["page"])
    print("Score:", result["score"])
    print("Source:", result["source"])
    print("Text:", result["text"][:300])