import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def find_similar(query_emb, db_emb, top_k=5):
    sims = cosine_similarity(query_emb.reshape(1,-1), db_emb)[0]
    idx = sims.argsort()[-top_k:][::-1]
    return idx, sims[idx]