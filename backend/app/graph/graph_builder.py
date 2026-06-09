import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def build_graph(embeddings: dict[int, np.ndarray], threshold: float = 0.8) -> nx.Graph:
    """Construct a similarity graph where nodes are document IDs and edges exist when cosine similarity exceeds threshold.
    """
    G = nx.Graph()
    # Add nodes
    for doc_id in embeddings:
        G.add_node(str(doc_id))
    # Compute similarity matrix
    ids = list(embeddings.keys())
    vecs = np.vstack([embeddings[i] for i in ids])
    sim_matrix = cosine_similarity(vecs)
    for i, id_i in enumerate(ids):
        for j, id_j in enumerate(ids):
            if i >= j:
                continue
            if sim_matrix[i, j] >= threshold:
                G.add_edge(str(id_i), str(id_j), weight=float(sim_matrix[i, j]))
    return G
