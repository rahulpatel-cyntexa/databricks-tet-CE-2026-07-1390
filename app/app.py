"""Task 12 — TravelCo Assistant: chat UI over the deployed agent endpoint.

Contract honoured by this file (Task 12, requirements 1-3):

1. App configuration — the Model Serving endpoint name arrives via the
   SERVING_ENDPOINT_NAME environment variable configured in app/app.yaml
   (`env`, or `valueFrom` for a secret reference). No endpoint name and no
   token is hardcoded anywhere in this code.
2. Authentication — the Databricks App's BUILT-IN SERVICE PRINCIPAL.
   Databricks Apps inject OAuth credentials for the app's dedicated
   service principal; WorkspaceClient() picks them up automatically.
   ZERO personal access tokens or secrets appear in this file.
3. Rich chat UI — every reply clearly displays
     * the main synthesized answer,
     * sources grouped by evidence type (Booking facts (TravelCo data),
       Policy (internal documents), External research),
     * the agents and tools invoked during execution,
     * status indicators (endpoint state, latency, retry attempts) and
       graceful errors — endpoint timeouts, HTTP 5xx / unavailable
       responses and tool failures are surfaced clearly and NEVER crash
       the UI.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

# ─────────────────────────────────────────────────────────────────────────────
# Configuration — everything environment-specific comes from app.yaml env vars
# ─────────────────────────────────────────────────────────────────────────────
ENDPOINT_NAME = os.environ.get("SERVING_ENDPOINT_NAME", "").strip()
MAX_ATTEMPTS = 3      # attempts per question (scale-to-zero cold start / 5xx)
RETRY_WAIT_S = 45    # wait between attempts while the endpoint wakes up

SECTION_HEADERS: Dict[str, str] = {   # agent answer section -> evidence key
    "Booking facts (TravelCo data)": "booking",
    "Policy (internal documents)": "policy",
    "External research": "external",
}
AGENT_FOR_SECTION = {
    "booking": "analytics_agent",
    "policy": "knowledge_agent",
    "external": "research_agent",
}
KNOWN_TOOLS = (                # tools/functions the deployed agent can invoke
    "get_booking_details", "get_payment_summary", "get_booking_summary",
    "gold_sql_tool", "retrieve_passages", "wikipedia_search", "web_search",
    "log_action_request",
)
TRANSIENT_MARKERS = (          # error text that means "retry, not fatal"
    "TEMPORARILY_UNAVAILABLE", "SERVICE_UNAVAILABLE", "UNAVAILABLE",
    "timed out", "timeout", "502", "503", "504",
)


# ─────────────────────────────────────────────────────────────────────────────
# Authentication — Databricks App built-in service principal (requirement 2)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def get_workspace_client() -> WorkspaceClient:
    """WorkspaceClient with the app's ambient OAuth credentials.

    Databricks Apps inject DATABRICKS_CLIENT_ID / DATABRICKS_CLIENT_SECRET for
    the app's dedicated service principal; the default credential chain picks
    them up — no tokens are ever passed or stored here.
    """
    return WorkspaceClient()


# ─────────────────────────────────────────────────────────────────────────────
# Response parsing helpers
# ─────────────────────────────────────────────────────────────────────────────
def extract_payload(resp: Any) -> Dict[str, Any]:
    """Normalize any serving response shape (str / SDK object / dict) to a dict."""
    if isinstance(resp, dict):
        return resp
    if isinstance(resp, str):
        try:
            return json.loads(resp)
        except json.JSONDecodeError:  # plain StringResponse
            return {"choices": [{"message": {"content": resp}}]}
    if hasattr(resp, "as_dict"):
        try:
            return resp.as_dict()
        except Exception:  # noqa: BLE001 - fall through to the generic path
            pass
    try:
        return json.loads(json.dumps(resp, default=str))
    except Exception:  # noqa: BLE001
        return {}


def extract_answer(payload: Dict[str, Any]) -> str:
    """The main synthesized answer (ChatCompletion envelope)."""
    try:
        return str(payload["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        pass
    preds = payload.get("predictions")  # dataframe-style payload fallback
    if isinstance(preds, list) and preds:
        first = preds[0]
        return first if isinstance(first, str) else json.dumps(first, default=str)
    return ""


def extract_run_meta(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Structured run metadata (agents/tools/evidence), if the endpoint sends it."""
    for key in ("travelco_run", "agents_run", "metadata", "databricks_output"):
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    return {}


def split_sections(answer: str) -> Dict[str, str]:
    """Split the agent's answer into its labelled sections.

    Returns {"main": <text before the first heading>, "<heading>": <section>}.
    """
    sections: Dict[str, str] = {}
    marks = list(re.finditer(r"(?m)^#{2,3}\s+(.+?)\s*$", answer))
    if not marks:
        return {"main": answer}
    sections["main"] = answer[: marks[0].start()].strip()
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(answer)
        sections[m.group(1).strip()] = answer[m.start():end].strip()
    return sections


def section_bullets(section_text: str) -> List[str]:
    """Bullet items of one section ('* (source) content' lines)."""
    return [
        ln[2:].strip()
        for ln in section_text.splitlines()
        if ln.strip().startswith(("* ", "- "))
    ]


def evidence_sources(bullets: List[str]) -> List[str]:
    """Source citation of each evidence bullet: '(source) content' -> source."""
    out: List[str] = []
    for b in bullets:
        m = re.match(r"^\((.+?)\)\s*", b)
        out.append(m.group(1) if m else b[:100])
    return out


def agents_and_tools(
    sections: Dict[str, str], run_meta: Dict[str, Any]
) -> Tuple[List[str], List[str], bool]:
    """(agents, tools, inferred?) for the run that produced this answer.

    Uses structured run metadata when the endpoint payload exposes it;
    otherwise derives both from which evidence sections were populated
    (each section is produced by exactly one specialist agent).
    """
    if run_meta.get("agents") or run_meta.get("tool_calls"):
        agents = [str(a) for a in (run_meta.get("agents") or [])]
        tools = [
            (t.get("tool") if isinstance(t, dict) else str(t))
            for t in (run_meta.get("tool_calls") or [])
        ]
        return agents, tools, False
    agents, tools = [], []
    for header, key in SECTION_HEADERS.items():
        bullets = section_bullets(sections.get(header, ""))
        populated = bool(bullets) and not bullets[0].lower().startswith("no ")
        if populated:
            agents.append(AGENT_FOR_SECTION[key])
            tools += [t for t in KNOWN_TOOLS if t in " ".join(bullets)]
    return agents, sorted(set(tools)), True


def disclosed_issues(sections: Dict[str, str]) -> List[str]:
    """Tool/retrieval failures the agent itself disclosed (handled gracefully)."""
    disc = sections.get("Uncertainty & disclosures", "")
    return [
        re.sub(r"^\*\s*", "", ln).strip()
        for ln in disc.splitlines()
        if "Issue:" in ln
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint query with graceful error handling (requirement 3)
# ─────────────────────────────────────────────────────────────────────────────
def _friendly_error(err: Exception) -> str:
    """Turn a raw SDK/HTTP error into a clear, actionable UI message."""
    text = str(err)
    low = text.lower()
    if any(m.lower() in low for m in TRANSIENT_MARKERS):
        return (
            "The assistant endpoint is not answering right now — it is likely "
            "waking up from scale-to-zero or temporarily overloaded "
            "(timeout / HTTP 5xx / temporarily unavailable). "
            f"I retried {MAX_ATTEMPTS} times. Please send your message again "
            "in a minute or two."
        )
    if "permission" in low or "403" in low:
        return (
            "The app's service principal is not allowed to query the serving "
            "endpoint. An admin must grant the app's service principal "
            "CAN_QUERY on the endpoint (see the Task 12 deployment commands). "
            f"Details: {text[:200]}"
        )
    return f"The assistant request failed: {text[:300]}"


def query_endpoint(
    w: WorkspaceClient, messages: List[ChatMessage]
) -> Tuple[Dict[str, Any], float, int]:
    """Send the conversation to the serving endpoint; retry transient failures.

    Returns (payload, latency_s, attempts). Raises RuntimeError with a
    friendly message when every attempt fails — the UI stays alive.
    """
    last_err: Optional[Exception] = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            t0 = time.perf_counter()
            resp = w.serving_endpoints.query(name=ENDPOINT_NAME, messages=messages)
            return extract_payload(resp), time.perf_counter() - t0, attempt
        except Exception as e:  # noqa: BLE001 - classify, retry only transient
            last_err = e
            transient = any(m.lower() in str(e).lower() for m in TRANSIENT_MARKERS)
            if attempt < MAX_ATTEMPTS and transient:
                st.write(
                    f"⚠️ Attempt {attempt} failed (endpoint starting up / "
                    f"transient error) — retrying in {RETRY_WAIT_S}s…"
                )
                time.sleep(RETRY_WAIT_S)
                continue
            break
    raise RuntimeError(_friendly_error(last_err or Exception("unknown error")))


# ─────────────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────────────
def render_answer(
    answer: str, run_meta: Dict[str, Any], latency: Optional[float] = None
) -> None:
    """Render one assistant reply: main answer, sources by evidence type,
    agents & tools invoked, status indicators, disclosed issues."""
    sections = split_sections(answer)

    # Main synthesized answer (intro text, if any, then the labelled sections
    # that make up the answer itself).
    main = sections.get("main", "")
    if main:
        st.markdown(main)
    for header in SECTION_HEADERS:
        body = sections.get(header)
        if body:
            st.markdown(body.replace("## ", "#### ", 1))

    # Sources grouped explicitly by evidence type.
    with st.expander("📚 Sources — grouped by evidence type"):
        for header in SECTION_HEADERS:
            srcs = evidence_sources(section_bullets(sections.get(header, "")))
            st.markdown(f"**{header}**")
            if srcs:
                for s in srcs:
                    st.markdown(f"- {s}")
            else:
                st.markdown("- (no sources of this type were needed for this reply)")

    # Agents and tools invoked during execution.
    agents, tools, inferred = agents_and_tools(sections, run_meta)
    with st.expander("🤖 Agents & tools invoked"):
        st.markdown(
            "**Agents:** "
            + (", ".join(f"`{a}`" for a in agents) or "—")
        )
        st.markdown(
            "**Tools:** " + (", ".join(f"`{t}`" for t in tools) or "—")
        )
        if inferred:
            st.caption(
                "Derived from the evidence sections of this reply (the endpoint "
                "payload does not expose the internal run trace)."
            )

    # Tool failures the agent disclosed — surfaced, never crashing the UI.
    issues = disclosed_issues(sections)
    if issues:
        with st.expander("⚠️ Issues encountered (handled gracefully)", expanded=True):
            for i in issues:
                st.warning(i)

    # Two-turn confirmation flow (guardrail G5 of the assistant).
    if "Confirmation required" in answer:
        st.warning(
            "This action needs your explicit confirmation — **nothing has been "
            "changed yet**. Reply **“Yes, I confirm …”** in the chat to record "
            "the request as SIMULATED; no real booking will be modified."
        )

    if latency is not None:
        st.caption(f"⏱ answered in {latency:.1f}s · endpoint `{ENDPOINT_NAME}`")


def render_history_message(msg: Dict[str, Any]) -> None:
    """Render one stored conversation message (survives Streamlit reruns)."""
    if msg["role"] == "user":
        st.markdown(msg["content"])
        return
    meta = msg.get("meta") or {}
    if meta.get("error"):
        st.error(msg["content"])
    else:
        render_answer(msg["content"], meta.get("run_meta") or {}, meta.get("latency"))


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="TravelCo Assistant", page_icon="✈️", layout="wide")
st.title("✈️ TravelCo Assistant")
st.caption(
    "Multi-agent travel customer service: booking & payment facts (TravelCo "
    "data), internal policy, and external research — kept visibly separate, "
    "with sources and the agents/tools that produced them."
)

if not ENDPOINT_NAME:
    st.error(
        "SERVING_ENDPOINT_NAME is not configured. Set it in app/app.yaml "
        "(env or valueFrom) and redeploy the app."
    )
    st.stop()

# Sidebar: status indicators (endpoint state via the app service principal).
with st.sidebar:
    st.header("Connection")
    st.markdown(f"**Serving endpoint:** `{ENDPOINT_NAME}` (from app config)")
    try:
        ep = get_workspace_client().serving_endpoints.get(name=ENDPOINT_NAME)
        ready = str(getattr(ep.state, "ready", "")).split(".")[-1]
        if ready == "READY":
            st.success(f"Endpoint state: {ready}")
        else:
            st.warning(f"Endpoint state: {ready or 'UNKNOWN'} — first message may be slow.")
    except Exception as e:  # noqa: BLE001 - status must not crash the UI
        st.warning(f"Endpoint status unavailable: {str(e)[:150]}")
    st.divider()
    st.markdown(
        "**How to use** — include your customer ID and booking ID, e.g.\n\n"
        "*“I am customer 12. Explain the cancellation policy for booking 401.”*\n\n"
        "Destructive actions (cancel/refund/change) always ask for explicit "
        "confirmation and are only ever recorded as SIMULATED."
    )
    st.caption(
        "Answers are PII-masked by the assistant. This app authenticates as the "
        "app's dedicated service principal — no personal tokens are used."
    )
    if st.button("🧹 Clear conversation"):
        st.session_state.pop("messages", None)
        st.rerun()

# Conversation state.
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I am the TravelCo assistant. Ask me about your bookings "
                "and payments, our travel policies, or current external travel "
                "information — for example: *“I am customer 12. Explain the "
                "cancellation policy for booking 401.”*"
            ),
            "meta": {},
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        render_history_message(msg)

prompt = st.chat_input("Ask about a booking, policy, or destination…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.status(
            "🛫 Routing your request through the multi-agent assistant…",
            expanded=True,
        ) as status_box:
            try:
                client = get_workspace_client()
                history = [
                    ChatMessage(
                        role=(
                            ChatMessageRole.USER
                            if m["role"] == "user"
                            else ChatMessageRole.ASSISTANT
                        ),
                        content=m["content"],
                    )
                    for m in st.session_state.messages
                    if not (m.get("meta") or {}).get("error")
                ]
                payload, latency, attempts = query_endpoint(client, history)
                answer = extract_answer(payload)
                if not answer.strip():
                    raise RuntimeError(
                        "The endpoint answered with an empty response — the "
                        "assistant may still be starting up. Please try again."
                    )
                run_meta = extract_run_meta(payload)
                status_box.update(
                    label=(
                        f"✅ Answered in {latency:.1f}s"
                        + (f" (after {attempts} attempts)" if attempts > 1 else "")
                    ),
                    state="complete",
                    expanded=False,
                )
            except Exception as e:  # noqa: BLE001 - graceful error, never a crash
                status_box.update(label="❌ Request failed", state="error", expanded=True)
                st.error(str(e))
                st.session_state.messages.append(
                    {"role": "assistant", "content": str(e), "meta": {"error": True}}
                )
                st.stop()

        render_answer(answer, run_meta, latency)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "meta": {"run_meta": run_meta, "latency": latency},
            }
        )
