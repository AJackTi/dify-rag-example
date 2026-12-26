from pathlib import Path
import yaml


def test_dify_chatflow_dsl_yaml_is_valid_and_secret_free():
    dsl_path = Path("workflows/novapay-rag-chatflow.yml")
    assert dsl_path.is_file()
    raw = dsl_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    assert data["kind"] == "app"
    assert data["version"] == "0.7.0"
    assert data["app"]["mode"] == "advanced-chat"
    assert "conversation_variables" in data["workflow"]
    nodes = data["workflow"]["graph"]["nodes"]
    node_types = {n["data"]["type"] for n in nodes}
    assert {"start", "knowledge-retrieval", "llm", "answer"}.issubset(node_types)
    llm_node = next(n for n in nodes if n["data"]["type"] == "llm")
    assert llm_node["data"]["memory"]["window"]["enabled"] is True
    assert llm_node["data"]["model"]["provider"] == "langgenius/openai/openai"
    edges = data["workflow"]["graph"]["edges"]
    node_ids = {n["id"] for n in nodes}
    assert len(edges) >= 3
    for e in edges:
        assert e["source"] in node_ids and e["target"] in node_ids
    assert "sk-" not in raw
    assert "dataset-" not in raw


def test_novapay_knowledge_docs_exist():
    expected = {
        "chargeback_sop.md": "CBK-4855",
        "settlement_schedule.md": "SETTLE-T1",
        "webhook_security.md": "X-NovaPay-Signature",
        "pci_dss_controls.md": "PCI-4.0",
    }
    for name, marker in expected.items():
        path = Path("data/knowledge") / name
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        assert marker in text and len(text) > 220
