"""Repository lấy đủ bằng chứng từ Neo4j trong một transaction rollback."""

import pytest
from neo4j import Driver

from medgraph.graph.repository import Neo4jGraphRepository


@pytest.mark.integration
def test_ranking_evidence_includes_all_edges_before_scoring(driver: Driver) -> None:
    repository = Neo4jGraphRepository(driver)
    with driver.session() as session:
        transaction = session.begin_transaction()
        try:
            transaction.run("""
                CREATE (s:Symptom {id:'F024:s', idf:2.0, source_id:'SRC:HPO'})
                CREATE (r:RiskFactor {id:'F024:r', source_id:'SRC:HPO'})
                CREATE (d:Disease {id:'F024:d', name_vi:'Bệnh thử',
                        danger_level:3, cant_miss:true, review_status:'approved',
                        source_id:'SRC:HPO'})
                CREATE (s)-[:INDICATES {weight:0.8, confidence:0.9,
                    provenance:'curated', source_id:'SRC:HPO', is_cardinal:true}]->(d)
                CREATE (d)-[:HAS_RISK_FACTOR {weight:0.4, confidence:1.0,
                    provenance:'curated', source_id:'SRC:HPO'}]->(r)
            """).consume()
            transaction.run("""
                UNWIND range(1, 6) AS number
                CREATE (:Disease {id:'F024:extra:' + toString(number), name_vi:'Bệnh thử',
                    danger_level:1, cant_miss:false, review_status:'approved',
                    source_id:'SRC:HPO'})
            """).consume()
            rows = repository.ranking_evidence(tx=transaction)
            assert len([item for item in rows if item.disease_id.startswith("F024:")]) == 7
            disease = next(item for item in rows if item.disease_id == "F024:d")
            assert disease.danger_level == 3 and disease.cant_miss
            assert disease.symptoms[0].idf == 2.0
            assert disease.symptoms[0].source_id == "SRC:HPO"
            assert disease.symptoms[0].is_cardinal
            assert disease.risks[0].risk_id == "F024:r"
        finally:
            transaction.rollback()
