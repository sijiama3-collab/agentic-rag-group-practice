from __future__ import annotations

import json
from pathlib import Path

from agentic_rag.config import ROOT, Settings
from agentic_rag.llm import OfflineRuleClient
from agentic_rag.retrieval import TfidfRetriever, load_markdown_chunks
from agentic_rag.workflow import AgenticRAG, BaselineRAG


def source_hit(state, expected_source: str | None) -> bool:
    if expected_source is None:
        return (not state.results or "没有足够资料" in state.answer or "资料不足" in state.answer or not state.need_retrieval)
    return any(item.document.source == expected_source for item in state.results)


def main() -> None:
    settings = Settings.from_env()
    retriever = TfidfRetriever(load_markdown_chunks(settings.data_dir))
    llm = OfflineRuleClient()
    systems = {
        "baseline": BaselineRAG(llm, retriever, top_k=1),
        "agentic": AgenticRAG(llm, retriever, top_k=1, max_rewrites=2),
    }
    questions = json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8-sig"))
    report: dict[str, object] = {"note": "离线规则模型的可复现实验结果", "systems": {}}

    for name, system in systems.items():
        rows = []
        hits = 0
        for item in questions:
            state = system.run(item["question"])
            source_ok = source_hit(state, item["expected_source"])
            answer_ok = all(token in state.answer for token in item["expected_answer_tokens"])
            rewrite_ok = (state.rewrite_count > 0) == item["expected_rewrite"]
            hit = source_ok and answer_ok and rewrite_ok
            hits += int(hit)
            rows.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "success": hit,
                    "source_or_safe_stop_ok": source_ok,
                    "answer_tokens_ok": answer_ok,
                    "rewrite_behavior_ok": rewrite_ok,
                    "rewrite_count": state.rewrite_count,
                    "retrieval_count": sum("[Retrieve]" in line for line in state.trace),
                    "final_query": state.current_query,
                    "trace": state.trace,
                    "answer": state.answer,
                }
            )
        report["systems"][name] = {
            "source_or_safe_stop_hits": hits,
            "total": len(questions),
            "rows": rows,
        }

    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "evaluation_results.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"评估完成：{output_path}")
    for name, result in report["systems"].items():
        print(f"{name}: {result['source_or_safe_stop_hits']}/{result['total']}")


if __name__ == "__main__":
    main()



