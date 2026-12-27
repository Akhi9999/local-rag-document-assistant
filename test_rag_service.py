from src.services.rag_service import retrieve_context

question = "How many holidays can employees take every year?"

results = retrieve_context(question=question, n_results=3)

print("Question:", question)

print("\nRetrieved results:")

for index, result in enumerate(results, start=1):
    print(f"\nResult {index}")
    print("Text:", result["text"])
    print("Metadata:", result["metadata"])
    print("Distance:", result["distance"])

from src.services.rag_service import build_prompt

prompt = build_prompt(question=question, context=results)

print("\nGenerated Prompt:")
print(prompt)

from src.services.rag_service import generate_answer

answer = generate_answer(prompt)

print("\nAI Generated Answer:")
print(answer)

from src.services.rag_service import ask_question

result = ask_question("How many holidays can employees take every year?")

print("\nFinal RAG Response:")
print(result)
