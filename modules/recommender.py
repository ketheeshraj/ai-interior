import numpy as np
from modules.feature_extractor import FeatureExtractor
from modules.similarity_engine import find_similar

class Recommender:
    def __init__(self):
        self.extractor = FeatureExtractor()
        self.embeddings = np.load("data/embeddings/embeddings.npy")
        self.paths = np.load("data/embeddings/paths.npy")

    def recommend(self, img_path):
        emb = self.extractor.extract(img_path)
        idx, scores = find_similar(emb, self.embeddings)

        results = []
        for i, s in zip(idx, scores):
            results.append((self.paths[i], float(s)))

        return results