"""Cosine ranking and a small, inspectable HNSW graph implemented with NumPy."""
from dataclasses import dataclass
import heapq

import numpy as np


@dataclass(frozen=True)
class Hit:
    index: int
    score: float


def normalize(vectors):
    """Normalize a matrix of finite, nonzero row vectors to unit L2 length."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ValueError("Expected a nonempty matrix of vectors")
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(matrix).all() or not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("Vectors must be finite and nonzero")
    return matrix / lengths


def unit_query(query, dimensions):
    vector = np.asarray(query, dtype=np.float32)
    if vector.shape != (dimensions,):
        raise ValueError("Query dimension does not match the index")
    return normalize(vector[None, :])[0]


def cosine_similarity(left, right):
    """Cosine similarity of two nonzero vectors."""
    left = np.asarray(left, dtype=np.float32)
    if left.ndim != 1:
        raise ValueError("Expected a one-dimensional vector")
    return float(unit_query(left, left.size) @ unit_query(right, left.size))


class ExactIndex:
    def __init__(self, vectors):
        self.vectors = normalize(vectors)

    def search(self, query, k=5):
        """Score every stored vector; ties favor the smaller identifier."""
        if k < 1:
            raise ValueError("k must be positive")
        query = unit_query(query, self.vectors.shape[1])
        scores = self.vectors @ query
        indices = np.lexsort((np.arange(len(scores)), -scores))[:k]
        return [Hit(int(i), float(scores[i])) for i in indices]


class HNSWIndex:
    """Educational HNSW: exhaustive insertion, bidirectional unpruned links.

    M caps the new links chosen per insertion per layer, not the final degree.
    Each insertion connects to earlier nodes, keeping layer zero connected.
    """
    def __init__(self, vectors, M=8, seed=42):
        if M < 1:
            raise ValueError("M must be positive")
        self.vectors = normalize(vectors)
        self.M = M
        rng = np.random.default_rng(seed)
        # Geometric levels: all nodes occur at level 0, fewer at higher levels.
        self.levels = rng.geometric(0.75, size=len(self.vectors)) - 1
        self.layers = [{} for _ in range(int(self.levels.max()) + 1)]
        self.entry_point = 0
        for node, level in enumerate(self.levels):
            self._insert(node, int(level))
            if level > self.levels[self.entry_point]:
                self.entry_point = node

    def _insert(self, node, level):
        for layer in self.layers[:level + 1]:
            previous = np.array(list(layer), dtype=int)
            layer[node] = []
            if not len(previous):
                continue
            scores = self.vectors[previous] @ self.vectors[node]
            nearest = previous[np.lexsort((previous, -scores))[:self.M]]
            for neighbor in nearest.tolist():
                layer[node].append(neighbor)
                layer[neighbor].append(node)

    def search(self, query, k=5, ef=50, trace=None):
        """Greedy upper descent followed by bounded best-first layer-0 search.

        ef is the size of the retained candidate pool; it is at least k.
        The optional trace dictionary records actual traversal decisions.
        """
        if k < 1 or ef < 1:
            raise ValueError("k and ef must be positive")
        k = min(k, len(self.vectors))
        ef = min(max(ef, k), len(self.vectors))
        query = unit_query(query, self.vectors.shape[1])
        scores = {}

        def score(node):
            if node not in scores:
                scores[node] = float(self.vectors[node] @ query)
            return scores[node]

        current = self.entry_point
        transitions = []
        for level in range(len(self.layers) - 1, 0, -1):
            path = [current]
            while True:
                best = max([current, *self.layers[level][current]],
                           key=lambda n: (score(n), -n))
                if best == current:
                    break
                current = best
                path.append(current)
            transitions.append({"layer": level, "path": path, "descend_to": level - 1})

        # A min-heap of negative scores expands the most similar node first.
        # A second min-heap holds the ef best nodes, with the worst at its root.
        start = current
        frontier = [(-score(start), start)]
        retained = [(score(start), -start)]
        visited = {start}
        expanded = []
        while frontier:
            negative, node = heapq.heappop(frontier)
            if len(retained) == ef and (-negative, -node) < retained[0]:
                break
            expanded.append(node)
            for neighbor in self.layers[0][node]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                candidate = (score(neighbor), -neighbor)
                if len(retained) < ef or candidate > retained[0]:
                    heapq.heappush(frontier, (-candidate[0], neighbor))
                    heapq.heappush(retained, candidate)
                    if len(retained) > ef:
                        heapq.heappop(retained)
        ranked = sorted(retained, reverse=True)
        hits = [Hit(-node, value) for value, node in ranked[:k]]
        if trace is not None:
            trace.update(entry_point=self.entry_point, highest_layer=len(self.layers)-1,
                         upper_layers=transitions, layer_zero_start=start, ef=ef,
                         expanded=expanded, visited_count=len(visited),
                         scored_count=len(scores),
                         final_candidates=[-node for _, node in ranked],
                         result_ids=[hit.index for hit in hits])
        return hits
