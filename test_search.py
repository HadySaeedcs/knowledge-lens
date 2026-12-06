"""Run with python -m unittest -v test_search (no network or course files needed)."""
import unittest

import numpy as np

from documents import Chunk, chunk_markdown
from rag import ABSTAIN, KnowledgeLens, Retrieved, build_prompt, extract_answer
from search import ExactIndex, HNSWIndex, cosine_similarity


class ExactSearchTests(unittest.TestCase):
    def test_cosine_and_ranking(self):
        vectors = [[3, 0], [4, 4], [-2, 0], [0, 9]]
        results = ExactIndex(vectors).search([2, 0], k=4)
        self.assertEqual([h.index for h in results], [0, 1, 3, 2])
        np.testing.assert_allclose([h.score for h in results], [1, 2**-0.5, 0, -1], atol=1e-6)
        self.assertAlmostEqual(cosine_similarity([2, 0], [0, 8]), 0.0)

    def test_ties_and_k_larger_than_corpus(self):
        hits = ExactIndex([[1, 0], [3, 0], [0, 1]]).search([1, 0], k=9)
        self.assertEqual([h.index for h in hits], [0, 1, 2])

    def test_reject_zero_query_and_bad_k(self):
        index = ExactIndex([[1, 0]])
        for query, k in [([0, 0], 1), ([1, 0], 0), ([1, 0, 0], 1)]:
            with self.subTest(query=query, k=k), self.assertRaises(ValueError):
                index.search(query, k)


class HNSWTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.vectors = rng.normal(size=(100, 16))
        self.query = rng.normal(size=16)
        self.graph = HNSWIndex(self.vectors, M=4, seed=7)

    def test_graph_membership_and_symmetric_links(self):
        self.assertEqual(set(self.graph.layers[0]), set(range(100)))
        self.assertEqual(self.graph.levels[self.graph.entry_point], max(self.graph.levels))
        for level, layer in enumerate(self.graph.layers):
            self.assertEqual(set(layer), {i for i, height in enumerate(self.graph.levels) if height >= level})
            for node, neighbors in layer.items():
                self.assertEqual(len(neighbors), len(set(neighbors)))
                self.assertNotIn(node, neighbors)
                for neighbor in neighbors:
                    self.assertIn(node, layer[neighbor])

    def test_large_ef_matches_exact_and_trace(self):
        trace = {}
        actual = self.graph.search(self.query, k=10, ef=100, trace=trace)
        expected = ExactIndex(self.vectors).search(self.query, k=10)
        self.assertEqual([h.index for h in actual], [h.index for h in expected])
        self.assertEqual(trace['visited_count'], 100)
        self.assertEqual(trace['result_ids'], [h.index for h in actual])

    def test_small_ef_distinct_sorted_deterministic(self):
        hits = self.graph.search(self.query, k=10, ef=5)
        repeated = HNSWIndex(self.vectors, M=4, seed=7).search(self.query, k=10, ef=5)
        self.assertEqual(len({h.index for h in hits}), 10)
        self.assertEqual(hits, repeated)
        self.assertEqual([h.score for h in hits], sorted([h.score for h in hits], reverse=True))

    def test_one_vector(self):
        self.assertEqual(HNSWIndex([[1, 0]]).search([1, 0], k=10, ef=1)[0].index, 0)


class ChunkingTests(unittest.TestCase):
    def test_overlap_and_tail(self):
        chunks = chunk_markdown('# Heading\na b c d e f g h i', 'guide.md', size=4, overlap=1)
        self.assertEqual([c.text for c in chunks], ['a b c d', 'd e f g', 'g h i'])
        self.assertTrue(all(c.heading == 'Heading' for c in chunks))
        self.assertEqual(len({c.id for c in chunks}), 3)

    def test_heading_metadata_and_fenced_code(self):
        chunks = chunk_markdown('# Topic\n## Child\n```python\n# comment\n```\nText here.\n## Next\nSecond.',
                                'guide.md', 20, 5)
        self.assertEqual([c.heading for c in chunks], ['Topic > Child', 'Topic > Next'])
        self.assertIn('# comment', chunks[0].text)
        self.assertEqual(chunk_markdown('# Empty\n\n', 'x.md'), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_markdown('sample', 'x.md', 5, 5)


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [Chunk('a#001', 'a.md', 'Storage',
                             'A buffer pool is a collection of cached pages. It reduces disk reads.'),
                       Chunk('b#001', 'b.md', 'Recovery',
                             'A tombstone is a deletion marker that hides older versions.'),
                       Chunk('c#001', 'c.md', 'Index',
                             'Index search follows tree links to locate records.')]
        self.engine = KnowledgeLens(self.chunks)

    def test_citations_resolve_in_both_methods(self):
        for method in ['exact', 'hnsw']:
            with self.subTest(method=method):
                result = self.engine.ask('What is a buffer pool?', method=method, k=3)
                self.assertFalse(result['abstained'])
                for c in result['citations']:
                    hit = result['results'][c['number']-1]
                    self.assertEqual(c['chunk_id'], hit['id'])
                    self.assertIn(c['excerpt'], ' '.join(hit['text'].split()))
                    self.assertIn(f"[{c['number']}]", result['answer'])
                    self.assertIn(c['chunk_id'], result['prompt'])

    def test_abstain_on_zero_embedding(self):
        result = self.engine.ask('quasar xylophone')
        self.assertEqual(result['answer'], ABSTAIN)
        self.assertEqual(result['results'], [])
        self.assertEqual(result['citations'], [])

    def test_abstain_when_threshold_or_premise_fails(self):
        result = self.engine.ask('How does the buffer pool mine cryptocurrency?', k=3)
        self.assertGreater(result['results'][0]['score'], 0.05)
        self.assertTrue(result['abstained'])
        self.assertTrue(self.engine.ask('What is a buffer pool?', min_similarity=1)['abstained'])

    def test_definition_mention_is_not_enough(self):
        hit = Retrieved(Chunk('d#001', 'd.md', 'Outline', 'Learn about the buffer pool during class.'), 0.9)
        self.assertEqual(extract_answer('What is a buffer pool?', [hit])[0], ABSTAIN)

    def test_multi_part_retrieval_requires_both(self):
        question = 'What is a buffer pool and what is a tombstone?'
        self.assertTrue(self.engine.ask(question, k=1)['abstained'])
        result = self.engine.ask(question, k=3)
        self.assertEqual({c['source'] for c in result['citations']}, {'a.md', 'b.md'})
        self.assertFalse(result['abstained'])

    def test_prompt_contains_only_actual_retrieved_chunks(self):
        prompt = build_prompt('Explain cache.', [Retrieved(self.chunks[0], 0.8)])
        self.assertIn('Question: Explain cache.', prompt)
        self.assertIn('[1] a#001', prompt)
        self.assertNotIn('b#001', prompt)


if __name__ == '__main__':
    unittest.main(verbosity=2)
