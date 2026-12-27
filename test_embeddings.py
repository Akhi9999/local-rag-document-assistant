import ollama
import numpy as np


sentences = [
    "Employees are entitled to 25 days of annual leave.",
    "Staff members receive 25 days of yearly holiday.",
    "The company provides annual salary reviews.",
]

response = ollama.embed(model="nomic-embed-text", input=sentences)

embeddings = response["embeddings"]


def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    similarity = dot_product / (magnitude_a * magnitude_b)

    return similarity


print("Sentence 1 vs Sentence 2:", cosine_similarity(embeddings[0], embeddings[1]))

print("Sentence 1 vs Sentence 3:", cosine_similarity(embeddings[0], embeddings[2]))
