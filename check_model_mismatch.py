import numpy as np
from rag.embed import embed_query

small = embed_query("How is the new arena being paid for?", model = "text-embedding-3-small")
large = embed_query("How is the new arena being paid for?", model = "text-embedding-3-large")

print("3-small vector length:", len(small))
print("3-large vector length:", len(large))
print(np.dot(small, large))