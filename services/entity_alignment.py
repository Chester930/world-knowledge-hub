"""
查詢詞同義詞展開（zh ↔ en AI/CS 術語對照）。
與 智慧知識庫/services/entity_alignment.py 保持同步。
"""
from __future__ import annotations

_SYNONYM_GROUPS: list[frozenset[str]] = [
    # AI / ML 核心
    frozenset({"強化學習", "reinforcement learning", "rl"}),
    frozenset({"機器學習", "machine learning", "ml"}),
    frozenset({"深度學習", "deep learning", "dl"}),
    frozenset({"人工智慧", "artificial intelligence", "ai"}),
    frozenset({"人工智能", "artificial intelligence", "ai"}),
    frozenset({"監督式學習", "supervised learning"}),
    frozenset({"非監督式學習", "unsupervised learning"}),
    frozenset({"遷移學習", "transfer learning"}),
    frozenset({"微調", "fine-tuning", "fine tuning", "finetuning"}),
    # 模型架構
    frozenset({"神經網路", "神經網絡", "neural network", "nn"}),
    frozenset({"卷積神經網路", "cnn", "convolutional neural network"}),
    frozenset({"遞迴神經網路", "rnn", "recurrent neural network"}),
    frozenset({"變換器", "transformer"}),
    frozenset({"注意力機制", "attention mechanism", "self-attention"}),
    frozenset({"生成對抗網路", "gan", "generative adversarial network"}),
    frozenset({"大型語言模型", "llm", "large language model"}),
    frozenset({"擴散模型", "diffusion model"}),
    # NLP / RAG
    frozenset({"自然語言處理", "nlp", "natural language processing"}),
    frozenset({"詞嵌入", "word embedding", "word2vec"}),
    frozenset({"檢索增強生成", "rag", "retrieval augmented generation",
               "retrieval-augmented generation"}),
    frozenset({"向量資料庫", "vector database", "vector db", "vector store"}),
    frozenset({"語意搜尋", "semantic search"}),
    # 知識圖譜
    frozenset({"知識圖譜", "knowledge graph", "kg"}),
    frozenset({"知識庫", "knowledge base", "kb"}),
    frozenset({"本體論", "ontology"}),
    frozenset({"實體", "entity"}),
    frozenset({"關係抽取", "relation extraction", "re"}),
    frozenset({"命名實體辨識", "ner", "named entity recognition"}),
    # 電腦視覺
    frozenset({"電腦視覺", "computer vision", "cv"}),
    frozenset({"目標偵測", "object detection"}),
    frozenset({"影像辨識", "image recognition", "image classification"}),
    # 自動化 / 機器人
    frozenset({"自動化", "automation"}),
    frozenset({"機器人", "robot", "robots", "robotics"}),
    frozenset({"代理人", "agent", "agents"}),
    # 軟體 / 系統
    frozenset({"應用程式介面", "api", "application programming interface"}),
    frozenset({"資料庫", "database", "db"}),
    frozenset({"容器化", "containerization", "docker"}),
    frozenset({"微服務", "microservice", "microservices"}),
    frozenset({"函式庫", "函數庫", "library", "lib"}),
    frozenset({"框架", "framework"}),
    # 程式語言（補充 SoftwareFramework KB）
    frozenset({"程式語言", "programming language"}),
    frozenset({"物件導向", "object-oriented", "oop"}),
]

_TERM_INDEX: dict[str, frozenset[str]] = {}
for _grp in _SYNONYM_GROUPS:
    for _t in _grp:
        _TERM_INDEX[_t.lower()] = _grp


def expand_terms(terms: list[str], max_expansion: int = 3) -> list[str]:
    """
    展開查詢詞的同義詞（zh ↔ en）。
    - 原詞保留最前，展開詞依字典序附後
    - 每個原詞最多補 max_expansion 個同義詞
    - 去重保序
    """
    seen: set[str] = set()
    result: list[str] = []

    for term in terms:
        if term not in seen:
            seen.add(term)
            result.append(term)
        grp = _TERM_INDEX.get(term.lower())
        if not grp:
            continue
        added = 0
        for syn in sorted(grp):
            if syn.lower() == term.lower() or syn in seen:
                continue
            seen.add(syn)
            result.append(syn)
            added += 1
            if added >= max_expansion:
                break

    return result


def get_synonym_group(term: str) -> list[str]:
    grp = _TERM_INDEX.get(term.lower())
    return sorted(grp) if grp else []
