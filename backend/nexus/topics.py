"""Classifies pages by subject without training data.

A subject is described in a few words, and a page gets the subject whose description is
closest to it in meaning. That makes `topic:sports` a filter, and tells apart the
senses of a word like "cricket".
"""

import numpy as np

from .embed import Embedder
from .semantic import VectorIndex

TOPICS = {
    "sports": "sports, athletes, matches, tournaments and games like football or cricket",
    "science": "physics, chemistry, astronomy and scientific discoveries",
    "nature": "animals, plants, insects, wildlife and ecosystems",
    "health": "medicine, diseases, symptoms, treatment and the human body",
    "technology": "computers, software, the internet, gadgets and engineering",
    "programming": "programming language documentation, functions, classes and code",
    "history": "historical events, wars, empires and ancient civilizations",
    "politics": "politicians, governments, elections and laws",
    "business": "companies, money, economics, investment and trade",
    "places": "cities, countries, geography, travel and tourism",
    "arts": "music, film, painting, literature and artists",
    "religion": "religion, gods, scriptures, philosophy and belief",
    "food": "food, cooking, dishes and ingredients",
    "mathematics": "mathematics, theorems, numbers, algebra and geometry",
}


def classify(vectors: VectorIndex, embedder: Embedder) -> dict[str, set[int]]:
    """Page ids per topic; every page gets exactly one."""
    topics = embedder.passages(list(TOPICS.values()))
    # What all topics have in common says nothing about which one fits best.
    topics = topics - topics.mean(axis=0)
    topics /= np.linalg.norm(topics, axis=1, keepdims=True).clip(1e-9)
    best = (vectors.centroids() @ topics.T).argmax(axis=1)
    names = list(TOPICS)
    found: dict[str, set[int]] = {name: set() for name in names}
    for doc_id, topic in zip(vectors.doc_ids, best, strict=True):
        found[names[topic]].add(doc_id)
    return found
