"""Knowledge graph (optional) — entities, relations, business concepts.

A minimal triple store with the interface a production graph backend
(Neo4j, Neptune, FalkorDB...) should implement. Disabled by default in
agent.yaml; enable when your domain benefits from explicit relations
(org charts, product hierarchies, regulatory mappings).
"""

from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel

from agentic.registry import Registry


class Triple(BaseModel):
    subject: str
    predicate: str
    object: str


class KnowledgeGraph:
    def add(self, triple: Triple) -> None:
        raise NotImplementedError

    def neighbors(self, entity: str, limit: int = 10) -> list[Triple]:
        raise NotImplementedError

    def as_context(self, entities: list[str], limit_per_entity: int = 5) -> str:
        lines: list[str] = []
        for entity in entities:
            for t in self.neighbors(entity, limit=limit_per_entity):
                lines.append(f"{t.subject} —[{t.predicate}]→ {t.object}")
        return "\n".join(dict.fromkeys(lines))  # dedupe, keep order


knowledge_graph_registry: Registry[KnowledgeGraph] = Registry("knowledge graph")


@knowledge_graph_registry.register("in_memory")
class InMemoryKnowledgeGraph(KnowledgeGraph):
    def __init__(self, **params) -> None:
        self._by_entity: dict[str, list[Triple]] = defaultdict(list)

    def add(self, triple: Triple) -> None:
        self._by_entity[triple.subject.lower()].append(triple)
        self._by_entity[triple.object.lower()].append(triple)

    def neighbors(self, entity: str, limit: int = 10) -> list[Triple]:
        return self._by_entity.get(entity.lower(), [])[:limit]
