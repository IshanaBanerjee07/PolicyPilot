import math

A = [1, 2, 3]
B = [1, 0, 0]

dot_product = sum(a * b for a, b in zip(A, B))

magnitude_a = math.sqrt(sum(a ** 2 for a in A))
magnitude_b = math.sqrt(sum(b ** 2 for b in B))

similarity = dot_product / (magnitude_a * magnitude_b)

print("Cosine Similarity:", similarity)