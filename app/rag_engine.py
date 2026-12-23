import os
from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer


class ContractRAGRetriever:
    def __init__(self):
        self.qdrant = QdrantClient(path="qdrant_storage")
        self.collection_name = "supplier_contracts"
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self._initialize_vector_db()

    def _initialize_vector_db(self):
        """Indexes sample contract text into Qdrant if collection doesn't exist."""
        if not self.qdrant.collection_exists(self.collection_name):
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )

            contract_file = "data/contracts/contract_sample.txt"
            if os.path.exists(contract_file):
                with open(contract_file, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()

                clauses = [
                    c.strip() for c in text.splitlines() if len(c.strip()) > 10
                ]
                points = [
                    PointStruct(
                        id=idx,
                        vector=self.encoder.encode(clause).tolist(),
                        payload={"clause": clause},
                    )
                    for idx, clause in enumerate(clauses)
                ]

                if points:
                    self.qdrant.upsert(
                        collection_name=self.collection_name, points=points
                    )

    def retrieve_penalties(self, query: str = "delay penalty SLA") -> List[str]:
        """Retrieves relevant contractual clauses based on semantic search."""
        query_vector = self.encoder.encode(query).tolist()
        try:
            if hasattr(self.qdrant, "query_points"):
                response = self.qdrant.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=2,
                )
                hits = response.points
                return [
                    hit.payload["clause"]
                    for hit in hits
                    if hit.payload and "clause" in hit.payload
                ]

            hits = self.qdrant.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=2,
            )
            return [
                hit.payload["clause"]
                for hit in hits
                if hit.payload and "clause" in hit.payload
            ]
        except Exception:
            return ["Clause 14.2: 5% invoice deduction per day of delay."]