"""Task 11 - Models-from-Code serving wrapper for the TravelCo multi-agent assistant.

MLflow logs this file directly (`mlflow.pyfunc.log_model(python_model="agent/serving.py",
code_paths=["agent"])`), so the deployed model is stored as CODE that imports the
LangGraph agent from agent/agent.py at inference time - no pickle/cloudpickle risk.

Input  (any of): ChatCompletionRequest {"messages": [...]} (agent serving) |
                 {"query": "..."} | "question text" | dataframe `query` records
Output: ChatCompletionResponse envelope; choices[0].message.content carries the
        agent's 3-section answer (booking facts / policy / external research +
        uncertainty & disclosures) - PII-masked by the agent itself (G4).
"""
from __future__ import annotations

import time
from typing import Any, Dict

import mlflow


def _load_agent_module():
    """Import agent/agent.py (code_paths puts the agent package on sys.path)."""
    try:
        from agent import agent as _A
    except ImportError:  # direct module import fallback
        import agent as _A  # type: ignore[no-redef]
    return _A


def _query_text(model_input: Any) -> str:
    """Coerce any supported serving payload into a single user query string."""
    if isinstance(model_input, str):
        return model_input
    if isinstance(model_input, dict):
        if isinstance(model_input.get("query"), str):
            return model_input["query"]
        msgs = model_input.get("messages")
        if isinstance(msgs, list) and msgs:
            last = msgs[-1]
            if isinstance(last, dict) and isinstance(last.get("content"), str):
                return last["content"]
            return str(last)
        data = model_input.get("data")
        if isinstance(data, list) and data:
            return _query_text(data[0])
    try:  # pandas DataFrame (dataframe_split / dataframe_records requests)
        import pandas as pd

        if isinstance(model_input, pd.DataFrame) and len(model_input):
            row = model_input.iloc[0].to_dict()
            for key in ("query", "request"):
                if isinstance(row.get(key), str):
                    return row[key]
            if row.get("messages") is not None:
                return _query_text(row["messages"])
    except Exception:
        pass
    return str(model_input)


class TravelAssistantModel(mlflow.pyfunc.PythonModel):
    """Pyfunc wrapper around agent.agent.compiled_graph (LangGraph StateGraph)."""

    def predict(self, context, model_input: Any, params: Any = None) -> Dict[str, Any]:
        A = _load_agent_module()
        text = _query_text(model_input)
        state: Dict[str, Any] = {
            "messages": [{"role": "user", "content": text}],
            "request": A.mask_pii(text),  # PII-masked copy (G4)
            "detected_intents": [],
            "plan": [],
            "tool_calls": [],
            "evidence": [],
            "errors": [],
            "confirmation_required": False,
            "final_answer": "",
        }
        t0 = time.perf_counter()
        out = A.compiled_graph.invoke(state)
        latency_s = time.perf_counter() - t0
        # Agent-framework ChatCompletionResponse envelope (serving traces carry
        # the full structured run: intents, tool calls, evidence, latency).
        return {
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": out.get("final_answer", ""),
                },
                "finish_reason": "stop",
            }],
            "object": "chat.completion",
        }


# Models from Code: MLflow stores this file and instantiates this model from it.
mlflow.models.set_model(TravelAssistantModel())
