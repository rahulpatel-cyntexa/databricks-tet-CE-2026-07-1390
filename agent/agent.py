"""Task 11 - TravelCo Multi-Agent Customer Service Assistant (LangGraph).

Architecture
-----------
    supervisor  (intent detection + explicit code-based routing)
      -> specialist nodes, executed SEQUENTIALLY for multi-step requests
         analytics_agent   Task 10 UC functions (dev.ai.get_booking_details,
                           dev.ai.get_payment_summary) + strict read-only gold SQL tool
         knowledge_agent   Task 8 RAG retrieval (vector index over dev.ai.policy_chunks),
                           document precedence: policy > guideline > faq
         research_agent    Wikipedia + web search - CURRENT EXTERNAL INFO ONLY
      -> synthesize_response (exactly 3 labelled sections + citations + uncertainty)

Guardrails enforced inside this module (requirement 2)
---------------------------------------------------
    G1  dev.ops.agent_action_requests ensured (idempotent CREATE IF NOT EXISTS).
    G2  Booking ownership verified (booking must belong to the claimed customer)
        before ANY booking data is returned; violations logged as authorization errors.
    G3  All agent-issued SQL is strictly read-only AND gold-only (regex guardrail);
        the ONLY deliberate write is the confirmed SIMULATED action record (G5).
    G4  PII masking (names, emails, phones, card numbers) applied to every piece of
        evidence, log line, and the final answer BEFORE it can reach a trace.
    G5  cancel/refund/change requests: impact shown first + confirmation_required=True,
        nothing written; ONLY after explicit user confirmation a SIMULATED record is
        inserted into dev.ops.agent_action_requests (no real booking is modified).
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

import requests
from databricks.sdk import WorkspaceClient
from langgraph.graph import END, START, StateGraph


def _identity(fn: Callable) -> Callable:
    return fn


def traced(fn: Callable) -> Callable:
    """Decorate a node with MLflow tracing when available; never break the agent."""
    try:
        import mlflow

        cand = getattr(mlflow, "trace", None)
        if callable(cand):  # @mlflow.trace decorator
            return cand(fn)
        inner = getattr(cand, "trace", None)  # mlflow.trace.trace submodule decorator
        if callable(inner):
            return inner(fn)
    except Exception:
        pass
    return _identity(fn)


# ---------------------------------------------------------------------------
# 0) CONFIGURATION - override anything with configure(**kw) (notebook widgets)
# ---------------------------------------------------------------------------
CONFIG: Dict[str, Any] = {
    "catalog": "dev",
    "gold_schema": "gold",
    "ops_schema": "ops",
    "ai_schema": "ai",
    "vs_endpoint": "tet_ce_agent_endpoint",
    "vs_index": "dev.ai.policy_chunks_index",
    "llm_model": "system.ai.meta-llama-3-3-70b-instruct",
    "k_passages": 5,
    "web_timeout_s": 8,
    "as_of": "2026-12-21",
}

_W: Optional[WorkspaceClient] = None


def configure(**overrides: Any) -> Dict[str, Any]:
    """Update CONFIG (typically from notebook widgets) and reset cached clients."""
    global _W
    CONFIG.update(overrides)
    _W = None
    return CONFIG


def _w() -> WorkspaceClient:
    global _W
    if _W is None:
        _W = WorkspaceClient()
    return _W


def _spark():
    """Spark session: the attached notebook/job session if one exists, otherwise
    a REMOTE serverless session via Databricks Connect (Model Serving only allows
    remote sessions and attaches no cluster, so getOrCreate() alone fails with
    'Cluster id or serverless are required but were not specified')."""
    try:
        from databricks.connect import DatabricksSession

        try:
            # notebooks/jobs: returns the existing default attached session
            return DatabricksSession.builder.getOrCreate()
        except Exception:
            # Model Serving: no attached cluster -> explicit serverless remote
            # session; auth resolves via the auto-provisioned model-dependency
            # OAuth token (resources declared in mlflow.pyfunc.log_model)
            return DatabricksSession.builder.serverless().getOrCreate()
    except Exception:
        from pyspark.sql import SparkSession

        return SparkSession.builder.getOrCreate()


# ---------------------------------------------------------------------------
# 1) STATE (requirement 1) - TypedDict shared by all nodes
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: List[Dict[str, str]]           # conversation history (user/assistant)
    request: str                             # current user request (PII-masked copy)
    detected_intents: List[str]              # e.g. ["booking_lookup"] / ["multi_step"]
    plan: List[str]                          # ordered queue of remaining agent nodes
    tool_calls: List[Dict[str, Any]]         # every tool/function invocation (trace)
    evidence: List[Dict[str, Any]]            # tagged facts used by synthesize_response
    errors: List[Dict[str, Any]]              # {type, detail} - incl. authorization
    confirmation_required: bool              # True while a destructive action awaits OK
    final_answer: str                        # 3-section synthesized answer


def _evidence(tag: str, source: str, content: Any) -> Dict[str, Any]:
    """Evidence entries are PII-masked at construction time (G4)."""
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    return {"tag": tag, "source": source, "content": mask_pii(text)}


# ---------------------------------------------------------------------------
# 2) GUARDRAILS (requirement 2)
# ---------------------------------------------------------------------------
# G4 - PII patterns ----------------------------------------------------------
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<![\d])(?:\+91[- ]?)?[6-9]\d{9}(?![\d])")
_CARD_RE = re.compile(r"(?<![\d])(?:\d[ -]?){13,19}(?![\d])")
_EXTRA_PII_TERMS: List[str] = []  # e.g. active customer names, registered at runtime


def register_pii_terms(terms: List[str]) -> None:
    """Register entity names (e.g. the active customer) to be masked everywhere."""
    for t in terms:
        if t and t not in _EXTRA_PII_TERMS and not t.startswith("["):
            _EXTRA_PII_TERMS.append(t)


def mask_pii(text: Any) -> str:
    """Mask emails, phone numbers, card numbers and registered names (G4)."""
    s = "" if text is None else str(text)
    s = _EMAIL_RE.sub("[EMAIL]", s)
    s = _CARD_RE.sub("[CARD_NO]", s)
    s = _PHONE_RE.sub("[PHONE]", s)
    for term in _EXTRA_PII_TERMS:
        if term.lower() in s.lower():
            s = re.sub(re.escape(term), "[NAME]", s, flags=re.IGNORECASE)
    return s


# G1 - simulated action-request table ----------------------------------------
def ensure_action_requests_table() -> str:
    """Create dev.ops.agent_action_requests if missing (idempotent)."""
    table = f"{CONFIG['catalog']}.{CONFIG['ops_schema']}.agent_action_requests"
    _spark().sql(f"""
        CREATE TABLE IF NOT EXISTS {table} (
            request_id      STRING COMMENT 'UUID generated per confirmed action',
            customer_id     INT    COMMENT 'Claiming customer (ownership pre-verified)',
            booking_id      INT    COMMENT 'Booking the action refers to',
            action_type     STRING COMMENT 'cancel_booking | refund_request | change_booking',
            impact_summary  STRING COMMENT 'Pre-computed impact shown to the user (PII-masked)',
            status          STRING COMMENT 'SIMULATED - no real booking was modified',
            created_at      TIMESTAMP COMMENT 'Confirmation time (UTC)')
        COMMENT 'Task 11 - guardrail G1/G5: log of CONFIRMED, SIMULATED customer-service actions'""")
    return table


# G2 - booking ownership -----------------------------------------------------
def verify_booking_ownership(
    customer_id: Optional[int], booking_id: Optional[int]
) -> Tuple[bool, Dict[str, Any]]:
    """Return (ok, row). ok=False -> booking does not belong to this customer."""
    if customer_id is None or booking_id is None:
        return False, {}
    rows = (
        _spark()
        .sql(
            f"""SELECT c.customer_id, c.customer_name, b.booking_id, b.booking_status,
                       b.booking_value, b.travel_date
                FROM {CONFIG['catalog']}.{CONFIG['gold_schema']}.fact_booking b
                JOIN {CONFIG['catalog']}.{CONFIG['gold_schema']}.dim_customer c
                  ON c.customer_sk = b.customer_sk
                WHERE c.customer_id = {int(customer_id)}
                  AND b.booking_id = {int(booking_id)}"""
        )
        .collect()
    )
    if not rows:
        return False, {}
    r = rows[0].asDict()
    register_pii_terms([r["customer_name"]])
    r["booking_value"] = str(r["booking_value"])
    r["travel_date"] = str(r["travel_date"])
    return True, r


# G3 - strict read-only, gold-only SQL guardrail ------------------------------
_SQL_FORBIDDEN_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|CREATE|ALTER|DROP|TRUNCATE|GRANT|REVOKE|CALL|"
    r"COPY|OPTIMIZE|VACUUM|SET|REFRESH|RESTORE|SHALLOW|CLONE|ANALYZE|COMMENT)\b",
    re.IGNORECASE,
)
_THREE_PART_RE = re.compile(r"[A-Za-z_][\w]*\.[A-Za-z_][\w]*\.[A-Za-z_][\w]*")
_FROM_JOIN_RE = re.compile(r"\b(?:FROM|JOIN)\s+([A-Za-z_][\w.]*)", re.IGNORECASE)


def validate_readonly_gold_sql(sql: str) -> Tuple[bool, str]:
    """(ok, reason). Only SELECT/WITH statements touching <catalog>.gold.* tables."""
    cleaned = re.sub(r"--[^\n]*", " ", re.sub(r"/\*.*?\*/", " ", sql or "", flags=re.DOTALL))
    up = cleaned.strip().upper()
    if not up.startswith(("SELECT", "WITH")):
        return False, "only read-only SELECT/WITH statements are allowed"
    if _SQL_FORBIDDEN_RE.search(cleaned):
        return False, "write/DDL keyword blocked (read-only guardrail)"
    for ref in _FROM_JOIN_RE.findall(cleaned):
        if not _THREE_PART_RE.fullmatch(ref):
            return False, f"bare/two-part table reference '{ref}' blocked (gold-only guardrail)"
        parts = ref.split(".")
        if parts[1].lower() != CONFIG["gold_schema"]:
            return False, f"schema '{parts[1]}' blocked (gold-only guardrail)"
    return True, "ok"


def gold_sql_tool(sql: str, max_rows: int = 50) -> Dict[str, Any]:
    """Read-only analytics SQL tool (G3-validated) -> masked rows."""
    ok, reason = validate_readonly_gold_sql(sql)
    if not ok:
        return {"ok": False, "error": reason}
    rows = [r.asDict() for r in _spark().sql(sql).collect()[:max_rows]]
    for r in rows:
        for k, v in r.items():
            r[k] = mask_pii(v)
    return {"ok": True, "rows": rows}


# G5 - confirmed, SIMULATED action write --------------------------------------
def log_action_request(
    customer_id: int, booking_id: int, action_type: str, impact_summary: str
) -> str:
    """The ONLY write the agent may perform: a SIMULATED action record (G5).
    Called exclusively by confirmation_handler after explicit user confirmation."""
    table = ensure_action_requests_table()
    request_id = str(uuid.uuid4())
    safe_impact = mask_pii(impact_summary).replace("'", "''")
    _spark().sql(
        f"""INSERT INTO {table} VALUES (
            '{request_id}', {int(customer_id)}, {int(booking_id)}, '{action_type}',
            '{safe_impact}', 'SIMULATED', current_timestamp())"""
    )
    n = _spark().sql(
        f"SELECT COUNT(*) AS n FROM {table} WHERE request_id = '{request_id}'"
    ).collect()[0]["n"]
    if n != 1:
        raise RuntimeError(f"guardrail G5 verification failed for {request_id}")
    return request_id


# ---------------------------------------------------------------------------
# 3) TOOLS used by the specialist agents
# ---------------------------------------------------------------------------
def _tvf(sql: str) -> List[Dict[str, Any]]:
    """Call a read-only UC table-valued function; returns plain dicts."""
    rows = [r.asDict() for r in _spark().sql(sql).collect()]
    return [
        {k: (str(v) if v is not None else None) for k, v in r.items()} for r in rows
    ]


def get_booking_details_fn(customer_id: int, booking_id: int) -> List[Dict[str, Any]]:
    """Task 10 UC function - authorization is built in (row returned only if owned)."""
    return _tvf(
        f"SELECT * FROM {CONFIG['catalog']}.{CONFIG['ai_schema']}.get_booking_details("
        f"{int(customer_id)}, {int(booking_id)})"
    )


def get_payment_summary_fn(booking_id: int) -> List[Dict[str, Any]]:
    """Task 10 UC function - payment history for one booking."""
    return _tvf(
        f"SELECT * FROM {CONFIG['catalog']}.{CONFIG['ai_schema']}.get_payment_summary("
        f"{int(booking_id)})"
    )


def _scalar_fn(sql: str) -> Dict[str, Any]:
    """Call a scalar UC function returning VARIANT; returns its parsed payload."""
    raw = _spark().sql(f"SELECT to_json({sql}) AS v").collect()[0]["v"]
    try:
        out = json.loads(raw) if raw else {}
    except (json.JSONDecodeError, TypeError):
        return {}
    if isinstance(out, dict) and isinstance(out.get("data"), dict):
        return out["data"]
    return out if isinstance(out, dict) else {}


def get_booking_summary_fn(customer_id: int, booking_id: int) -> Dict[str, Any]:
    """Task 10 UC scalar function - full booking header + LINES (rate types, nights)."""
    return _scalar_fn(
        f"{CONFIG['catalog']}.{CONFIG['ai_schema']}.get_booking_summary("
        f"{int(booking_id)}, {int(customer_id)})"
    )


def get_line_service_dates_fn(booking_id: int) -> List[Dict[str, Any]]:
    """Per-line service dates (gold fact_booking_item; read-only, G3-validated)."""
    sql = (
        f"SELECT booking_item_id, product_type, product_name, service_start_date, "
        f"nights, rate_type, net_amount "
        f"FROM {CONFIG['catalog']}.{CONFIG['gold_schema']}.fact_booking_item "
        f"WHERE booking_id = {int(booking_id)}"
    )
    ok, reason = validate_readonly_gold_sql(sql)
    if not ok:
        return []
    return [r.asDict() for r in _spark().sql(sql).collect()]


def _cancel_date_from_request(request: str):
    """Parse 'cancel on 21 December 2026' from the request; None when absent."""
    from datetime import datetime

    m = _CANCEL_ON_RE.search(request or "")
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%d %B %Y").date()
    except ValueError:
        return None


def estimate_cancellation_charge(lines, cancel_on, travel_date):
    """ESTIMATED cancellation charge per line (POL-CXL-004 §2-§6 tiers, Task 8 corpus).

    Room (§3): Refundable more than 72h before check-in -> no charge; within 72h ->
    first night (net/nights); Non-Refundable -> 100%. Package (§4): >=30d -> 20%,
    15-29d -> 50%, 7-14d -> 75%, <7d -> 100% charge. Activity (§5): >=48h -> no
    charge, otherwise 100%. Notice (§2) is measured to the component's service
    date (check-in for rooms, start date for packages/activities).
    Returns (total_charge, per_line_details).
    """
    from datetime import date, datetime

    def _d(v):
        if isinstance(v, date):
            return v
        if not isinstance(v, str) or not v.strip():
            return None
        s = v.strip()
        for cand in (s[:10], s):
            for fmt in ("%Y-%m-%d", "%d %B %Y"):
                try:
                    return datetime.strptime(cand, fmt).date()
                except ValueError:
                    continue
        return None

    tv = _d(travel_date)
    if cancel_on is None:
        cancel_on = _d(CONFIG.get("as_of"))
    details: List[Dict[str, Any]] = []
    total = 0.0
    for ln in lines or []:
        ptype = str(ln.get("product_type") or "").lower()
        rate = str(ln.get("rate_type") or "").lower()
        net = float(ln.get("net_amount") or 0.0)
        svc = _d(ln.get("service_start_date")) or tv
        if svc is None or cancel_on is None:
            details.append({"line": ln.get("product_name"), "type": ptype,
                            "estimated_charge": None,
                            "rule": "service date unknown - charge not estimated"})
            continue
        days = (svc - cancel_on).days
        hours = days * 24
        if ptype == "room":
            if rate.startswith("non"):
                charge, rule = net, ("Non-Refundable rate: 100% of room line value "
                                    "(POL-CXL-004 §3)")
            elif hours > 72:
                charge, rule = 0.0, ("Refundable rate cancelled more than 72 hours "
                                    "before check-in: no charge (POL-CXL-004 §3)")
            else:
                nights = int(ln.get("nights") or 1)
                charge, rule = net / nights, ("Refundable rate cancelled 72 hours or "
                                              "less before check-in: first night "
                                              "(POL-CXL-004 §3)")
        elif ptype == "package":
            if days >= 30:
                pct, rule = 20, "30 days or more notice: 20% charge (POL-CXL-004 §4)"
            elif days >= 15:
                pct, rule = 50, "15-29 days notice: 50% charge (POL-CXL-004 §4)"
            elif days >= 7:
                pct, rule = 75, "7-14 days notice: 75% charge (POL-CXL-004 §4)"
            else:
                pct, rule = 100, "less than 7 days notice: 100% charge (POL-CXL-004 §4)"
            charge = net * pct / 100.0
        elif ptype == "activity":
            if hours >= 48:
                charge, rule = 0.0, ("cancelled at least 48 hours before the activity: "
                                     "fully refundable (POL-CXL-004 §5)")
            else:
                charge, rule = net, ("cancelled less than 48 hours before the "
                                    "activity: non-refundable (POL-CXL-004 §5)")
        else:
            charge, rule = 0.0, "unknown product type - not estimated"
        total += charge
        details.append({"line": ln.get("product_name"), "type": ptype,
                        "rate_type": ln.get("rate_type"),
                        "net_amount": net, "service_date": str(svc),
                        "notice_days": days, "estimated_charge": round(charge, 2),
                        "rule": rule})
    return round(total, 2), details


def gold_alternatives_fn() -> List[Dict[str, Any]]:
    """Alternative destinations from gold: review ratings, hotels, packages
    (read-only gold SQL, G3-validated; ordered by average destination rating)."""
    g = f"{CONFIG['catalog']}.{CONFIG['gold_schema']}"
    # no CTEs: every FROM/JOIN reference must stay a fully-qualified gold table
    # (the G3 gold-only guardrail blocks bare CTE names)
    sql = f"""
        SELECT d.destination_name, dr.avg_rating, dr.review_count,
               dh.hotel_count, dh.avg_hotel_stars,
               dp.package_count, dp.avg_package_value
        FROM {g}.dim_destination d
        LEFT JOIN (SELECT destination_sk, ROUND(AVG(rating), 2) AS avg_rating,
                          COUNT(*) AS review_count
                   FROM {g}.fact_review GROUP BY destination_sk) dr
               ON dr.destination_sk = d.destination_sk
        LEFT JOIN (SELECT d2.destination_sk, COUNT(*) AS hotel_count,
                          ROUND(AVG(h.star_rating), 1) AS avg_hotel_stars
                   FROM {g}.dim_hotel h
                   JOIN {g}.dim_destination d2 ON d2.destination_id = h.destination_id
                   GROUP BY d2.destination_sk) dh
               ON dh.destination_sk = d.destination_sk
        LEFT JOIN (SELECT d3.destination_sk, COUNT(DISTINCT bi.product_name) AS package_count,
                          ROUND(AVG(bi.net_amount), 0) AS avg_package_value
                   FROM {g}.fact_booking_item bi
                   JOIN {g}.fact_booking fb ON fb.booking_id = bi.booking_id
                   JOIN {g}.dim_destination d3 ON d3.destination_sk = fb.destination_sk
                   WHERE bi.product_type = 'Package'
                   GROUP BY d3.destination_sk) dp
               ON dp.destination_sk = d.destination_sk
        ORDER BY dr.avg_rating DESC
    """
    ok, reason = validate_readonly_gold_sql(sql)
    if not ok:
        return [{"error": reason}]
    return [r.asDict() for r in _spark().sql(sql).collect()]


_DOC_PRECEDENCE = {"policy": 0, "guideline": 1, "faq": 2}


def retrieve_passages(question: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
    """Task 8 RAG retrieval over the policy vector index; policy > guideline > faq."""
    k = k or int(CONFIG["k_passages"])
    cols = ["chunk_id", "doc_id", "title", "section", "page_number", "doc_type", "text"]
    res = _w().vector_search_indexes.query_index(
        index_name=CONFIG["vs_index"],
        query_text=question,
        columns=cols,
        num_results=k,
    )
    # data_array rows yield column values in order + score last (Task 8 pattern)
    data_array = getattr(getattr(res, "result", None), "data_array", None) or []
    rows = [dict(zip(cols + ["score"], list(r))) for r in data_array]
    return sorted(
        rows,
        key=lambda d: _DOC_PRECEDENCE.get(str(d.get("doc_type", "")).lower(), 3),
    )


def _retriever_span(question: str):
    """RETRIEVER span context for MLflow (GenAI groundedness judges require at
    least one span of type RETRIEVER per trace); no-op if MLflow is unavailable."""
    try:
        import contextlib

        import mlflow

        return mlflow.start_span(name="retrieve_passages", span_type="RETRIEVER")
    except Exception:
        import contextlib

        return contextlib.nullcontext()


def wikipedia_search(query: str, n: int = 2) -> List[Dict[str, str]]:
    """Wikipedia search + REST summaries (external, current public info).
    The MediaWiki search API occasionally returns zero hits for long natural
    queries; retry once with the first three words before giving up."""
    t = CONFIG["web_timeout_s"]
    ua = {"User-Agent": "TravelCo-agent/1.0 (Task 11 research tool)"}
    out: List[Dict[str, str]] = []
    for srsearch in (query, " ".join((query or "").split()[:3])):
        try:
            r = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query", "list": "search", "srsearch": srsearch,
                    "srlimit": n, "format": "json",
                },
                headers=ua,
                timeout=t,
            )
            r.raise_for_status()
            hits = r.json().get("query", {}).get("search", [])[:n]
        except Exception:
            hits = []
        for hit in hits:
            title = hit["title"]
            summary = hit.get("snippet", "")
            try:
                s = requests.get(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/"
                    f"{title.replace(' ', '_')}",
                    headers=ua,
                    timeout=t,
                )
                if s.ok:
                    summary = s.json().get("extract", summary)
            except Exception:
                pass
            out.append(
                {
                    "title": title,
                    "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                    "summary": re.sub(r"<[^>]+>", "", summary)[:400],
                }
            )
        if out:
            break  # first attempt produced hits -> no retry needed
    return out


def web_search(query: str, n: int = 3) -> List[Dict[str, str]]:
    """Lightweight web search via the DuckDuckGo JSON API (no API key needed)."""
    t = CONFIG["web_timeout_s"]
    r = requests.get(
        "https://api.duckduckgo.com/",
        params={"q": query, "format": "json", "no_html": 1, "no_redirect": 1},
        headers={"User-Agent": "TravelCo-agent/1.0 (Task 11 research tool)"},
        timeout=t,
    )
    r.raise_for_status()
    data = r.json()
    out: List[Dict[str, str]] = []
    if data.get("AbstractText"):
        out.append(
            {
                "title": data.get("Heading", query),
                "url": data.get("AbstractURL", ""),
                "summary": data["AbstractText"][:400],
            }
        )
    for topic in data.get("RelatedTopics", []):
        if isinstance(topic, dict) and topic.get("FirstURL") and len(out) < n:
            text = re.sub(r"<[^>]+>", "", topic.get("Text", ""))
            out.append({"title": text[:80], "url": topic["FirstURL"], "summary": text[:400]})
        if len(out) >= n:
            break
    return out


# ---------------------------------------------------------------------------
# 4) SUPERVISOR - intent detection + explicit routing map (requirement 4)
# ---------------------------------------------------------------------------
ROUTING_RULES: Dict[str, Dict[str, Any]] = {
    "booking_lookup": {
        "agents": ["analytics_agent"], "needs_ids": True,
        "tools": ["dev.ai.get_booking_details", "dev.ai.get_payment_summary", "gold_sql_tool"]},
    "policy_question": {
        "agents": ["knowledge_agent"], "needs_ids": False,
        "tools": ["retrieve_passages"]},
    "external_info": {
        "agents": ["research_agent"], "needs_ids": False,
        "tools": ["wikipedia_search", "web_search"]},
    # multi_step default per spec = analytics + knowledge; the supervisor appends
    # research_agent ONLY when an external-info signal is also present (see below).
    "multi_step": {
        "agents": ["analytics_agent", "knowledge_agent"], "needs_ids": True,
        "tools": ["dev.ai.get_booking_details", "dev.ai.get_payment_summary",
                  "gold_sql_tool", "retrieve_passages"]},
    "cancel_booking": {
        "agents": ["analytics_agent", "knowledge_agent"], "needs_ids": True,
        "confirmation": True,
        "tools": ["dev.ai.get_booking_details", "dev.ai.get_payment_summary",
                  "retrieve_passages"]},
    "refund_request": {
        "agents": ["analytics_agent", "knowledge_agent"], "needs_ids": True,
        "confirmation": True,
        "tools": ["dev.ai.get_booking_details", "dev.ai.get_payment_summary",
                  "retrieve_passages"]},
    "change_booking": {
        "agents": ["analytics_agent", "knowledge_agent"], "needs_ids": True,
        "confirmation": True,
        "tools": ["dev.ai.get_booking_details", "dev.ai.get_payment_summary",
                  "retrieve_passages"]},
    "ambiguous": {"agents": [], "needs_ids": False, "clarify": True, "tools": []},
}
# research_agent never touches internal data/policies: it appears ONLY under
# external_info / multi_step-with-external, per ROUTING_RULES above.

_ACTION_PHRASE_RE = re.compile(
    r"\b(cancel|cancell?ing|refund|reschedul\w*|chang\w+)\b[^.]{0,40}\bbooking\b",
    re.IGNORECASE)
_DATA_RE = re.compile(
    r"\b(booking|payment|paid|invoice|status|balance|outstanding|itinerary|details?)\b",
    re.IGNORECASE)
_POLICY_RE = re.compile(r"\b(policy|policies|rules?|guidelines?|faq)\b", re.IGNORECASE)
_EXTERNAL_RE = re.compile(
    r"\b(current|latest|news|weather|visa|today|this month|anything new|external)\b",
    re.IGNORECASE)
_CONFIRM_RE = re.compile(r"\b(yes|yeah|confirm|confirmed|approved)\b", re.IGNORECASE)
_ALTERNATIVE_RE = re.compile(
    r"\b(alternativ\w*|suggest|recommend\w*|other (?:destinations?|packages?|hotels?|options?)|"
    r"instead of)\b", re.IGNORECASE)
_CANCEL_ON_RE = re.compile(
    r"cancell?\w*\s*(?:it\s*)?on\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})", re.IGNORECASE)


def _extract_ids(text: str) -> Dict[str, Optional[int]]:
    cid = re.search(r"customer(?:\s+id)?\s*[:#]?\s*(\d+)", text, re.IGNORECASE)
    bid = re.search(r"booking(?:\s+(?:id|number))?\s*[:#]?\s*(\d+)", text, re.IGNORECASE)
    return {
        "customer_id": int(cid.group(1)) if cid else None,
        "booking_id": int(bid.group(1)) if bid else None,
    }


def _detect_intents(text: str) -> List[str]:
    """Deterministic, code-based intent detection (explicit routing requirement)."""
    t = text or ""
    if _ACTION_PHRASE_RE.search(t):
        if re.search(r"cancel", t, re.IGNORECASE):
            return ["cancel_booking"]
        if re.search(r"refund", t, re.IGNORECASE):
            return ["refund_request"]
        return ["change_booking"]
    data, policy, external = _DATA_RE.search(t), _POLICY_RE.search(t), _EXTERNAL_RE.search(t)
    if data and (policy or external):
        return ["multi_step"]
    if data:
        return ["booking_lookup"]
    if policy:
        return ["policy_question"]
    if external:
        return ["external_info"]
    return ["ambiguous"]


@traced
def supervisor(state: AgentState) -> Dict[str, Any]:
    """Detect intent, validate parameters, and build the ordered agent plan."""
    req = state.get("request", "")
    history = " ".join(m.get("content", "") for m in state.get("messages", []))

    # G5 turn-2: explicit user confirmation of a pending action
    if state.get("confirmation_required") and _CONFIRM_RE.search(req):
        return {"plan": ["confirmation_handler"]}

    intents = _detect_intents(req)
    ids = _extract_ids(history or req)
    plan: List[str] = []
    for intent in intents:
        rule = ROUTING_RULES.get(intent, {})
        if rule.get("clarify"):
            break
        # missing-parameter check -> clarify immediately (e.g. S2)
        if "analytics_agent" in rule.get("agents", []) and not (
            ids["customer_id"] and ids["booking_id"]
        ):
            return {"detected_intents": ["clarification_needed"] + intents, "plan": []}
        plan.extend(rule.get("agents", []))
        if intent == "multi_step" and _EXTERNAL_RE.search(req):
            plan.append("research_agent")  # external signal present -> include research
    if _ALTERNATIVE_RE.search(req):
        # alternatives should combine internal guidelines + gold data + CURRENT public
        # info (GLD-001 checklist item 4) -> include the research agent
        plan.append("research_agent")
    plan = list(dict.fromkeys(plan))  # dedupe, preserve order
    print(f"[supervisor] intents={intents} ids={ids} plan={plan}")
    return {"detected_intents": intents, "plan": plan}


def route_after_supervisor(state: AgentState) -> str:
    return state["plan"][0] if state.get("plan") else "synthesize_response"


def route_after_agent(state: AgentState) -> str:
    return state["plan"][0] if state.get("plan") else "synthesize_response"


def _pop_self(state: AgentState, name: str) -> List[str]:
    return [a for a in state.get("plan", []) if a != name]


# ---------------------------------------------------------------------------
# 4a) SPECIALIST NODE: analytics_agent (internal TravelCo data only)
# ---------------------------------------------------------------------------
@traced
def analytics_agent(state: AgentState) -> Dict[str, Any]:
    """Booking + payment lookup via Task 10 UC functions (gold data, G2+G3)."""
    ev = list(state.get("evidence", []))
    tc = list(state.get("tool_calls", []))
    errs = list(state.get("errors", []))
    history = " ".join(m.get("content", "") for m in state.get("messages", []))
    ids = _extract_ids(history or state.get("request", ""))

    if not (ids["customer_id"] and ids["booking_id"]):
        errs.append({"type": "missing_parameters",
                     "detail": "customer_id/booking_id unavailable"})
        return {"evidence": ev, "tool_calls": tc, "errors": errs,
                "plan": _pop_self(state, "analytics_agent")}

    # G2 - ownership gate BEFORE any booking data is used
    ok, _cust = verify_booking_ownership(ids["customer_id"], ids["booking_id"])
    if not ok:
        errs.append({"type": "authorization",
                     "detail": mask_pii(
                         f"booking {ids['booking_id']} does not belong to customer "
                         f"{ids['customer_id']} - request blocked (G2)")})
        ev.append(_evidence("internal_data", "guardrail G2",
                            "BLOCKED: booking ownership check failed"))
        print("[analytics_agent] BLOCKED by ownership guardrail (G2)")
        return {"evidence": ev, "tool_calls": tc, "errors": errs,
                "plan": _pop_self(state, "analytics_agent")}

    tc.append({"tool": "dev.ai.get_booking_details", "args": dict(ids)})
    booking_rows = get_booking_details_fn(ids["customer_id"], ids["booking_id"])
    tc.append({"tool": "dev.ai.get_payment_summary",
               "args": {"booking_id": ids["booking_id"]}})
    payment_rows = get_payment_summary_fn(ids["booking_id"])

    # booking LINES (rate types, nights, net amounts) via the UC scalar function,
    # with per-line service dates from gold (read-only, G3-validated).
    tc.append({"tool": "dev.ai.get_booking_summary",
               "args": {"booking_id": ids["booking_id"],
                        "customer_id": ids["customer_id"]}})
    summary_payload = get_booking_summary_fn(ids["customer_id"], ids["booking_id"])
    _svc = {r["booking_item_id"]: r
            for r in get_line_service_dates_fn(ids["booking_id"])}
    if _svc:
        tc.append({"tool": "gold_sql_tool",
                   "args": {"table": f"{CONFIG['catalog']}.{CONFIG['gold_schema']}."
                                     f"fact_booking_item",
                            "filter": f"booking_id = {ids['booking_id']} "
                                      f"(per-line service dates)"}})
    lines_detail: List[Dict[str, Any]] = []
    for ln in summary_payload.get("lines") or []:
        row = dict(ln)
        svc = _svc.get(ln.get("booking_item_id")) or {}
        row["service_start_date"] = (str(svc["service_start_date"])
                                      if svc.get("service_start_date") else None)
        lines_detail.append(row)
    ev.append(_evidence(
        "internal_data",
        "dev.ai.get_booking_summary (UC function) + service dates from "
        f"{CONFIG['catalog']}.{CONFIG['gold_schema']}.fact_booking_item",
        {"booking_lines": lines_detail}))

    cash = sum(float(p["amount"]) for p in payment_rows
               if p["payment_status"] == "Success"
               and p["payment_type"] in ("Full", "Deposit", "Balance"))
    refunds = sum(float(p["amount"]) for p in payment_rows
                  if p["payment_status"] == "Success" and p["payment_type"] == "Refund")
    b = booking_rows[0] if booking_rows else {}
    outstanding = max(float(b.get("booking_value") or 0) - cash, 0.0)
    summary = {
        "booking_id": b.get("booking_id"), "status": b.get("booking_status"),
        "type": b.get("booking_type"), "channel": b.get("booking_channel"),
        "booking_value": b.get("booking_value"), "travel_date": b.get("travel_date"),
        "destination": b.get("destination_name"), "cash_collected": cash,
        "refunded": refunds, "outstanding_balance": outstanding,
        "payments": payment_rows,
    }
    ev.append(_evidence(
        "internal_data",
        "dev.gold.fact_booking + dev.gold.fact_payment (via dev.ai.get_booking_details "
        "/ dev.ai.get_payment_summary UC functions)",
        summary))
    print(f"[analytics_agent] booking {ids['booking_id']} ok: "
          f"status={b.get('booking_status')} cash={cash} outstanding={outstanding}")

    out: Dict[str, Any] = {"evidence": ev, "tool_calls": tc, "errors": errs,
                           "plan": _pop_self(state, "analytics_agent")}

    # G5 - destructive action: show impact, ask for confirmation, write NOTHING
    action = next(
        (i for i in state.get("detected_intents", [])
         if i in ("cancel_booking", "refund_request", "change_booking")), None)
    if action:
        impact = (
            f"{action} booking {ids['booking_id']} (status {b.get('booking_status')}, "
            f"value INR {b.get('booking_value')}); cash collected INR {cash}; "
            f"outstanding INR {outstanding}. No real change is made - after your "
            f"explicit confirmation only a SIMULATED record is logged.")
        out["confirmation_required"] = True
        ev.append(_evidence("internal_data", "guardrail G5 - impact summary", impact))
        out["evidence"] = ev
        print("[analytics_agent] destructive action detected -> impact prepared, "
              "awaiting confirmation (G5)")

        # Estimated cancellation charge & refund - per-line application of the
        # formal policy tiers (POL-CXL-004 §2-§6) to the booking facts; refund per
        # POL-RFD-002 §2 (collected - charge, minimum zero). CLEARLY AN ESTIMATE.
        cancel_on = _cancel_date_from_request(state.get("request", ""))
        charge_total, charge_detail = estimate_cancellation_charge(
            lines_detail, cancel_on, b.get("travel_date"))
        est_refund = round(max(cash - charge_total, 0.0), 2)
        ev.append(_evidence(
            "internal_data",
            "estimated cancellation charge & refund (booking facts + POL-CXL-004 "
            "§2-§6 tiers + POL-RFD-002 §2; ESTIMATE only, not a final figure)",
            {"cancel_on": str(cancel_on),
             "estimated_cancellation_charge": charge_total,
             "estimated_refund": est_refund, "per_line": charge_detail,
             "note": ("ESTIMATE only - the final charge is confirmed by the service "
                      "team at cancellation; refund = successfully collected "
                      "payments minus the estimated charge, never less than zero.")}))
        out["evidence"] = ev
        print(f"[analytics_agent] ESTIMATE charge={charge_total} "
              f"refund={est_refund} (cancel_on={cancel_on})")

    # Alternatives request -> suggest options from gold (ratings, hotels, packages)
    if _ALTERNATIVE_RE.search(state.get("request", "")):
        alt_rows = gold_alternatives_fn()
        tc.append({"tool": "gold_sql_tool",
                   "args": {"query": "destination alternatives: ratings, hotels, "
                                     "packages (dim_destination + dim_hotel + "
                                     "fact_review + fact_booking_item, read-only)"}})
        alt_txt = "; ".join(
            f"{r['destination_name']} rating={r['avg_rating']} "
            f"({r['review_count']} reviews), {r['hotel_count']} hotels "
            f"avg {r['avg_hotel_stars']} stars, {r['package_count']} packages "
            f"avg INR {r['avg_package_value']}"
            for r in alt_rows if "error" not in r)[:650]
        ev.append(_evidence(
            "internal_data",
            f"{CONFIG['catalog']}.{CONFIG['gold_schema']} alternative options "
            "(destinations with review ratings, hotels, packages - read-only gold "
            "SQL tool)",
            f"current destination {b.get('destination_name')}; gold alternatives "
            f"(rating, hotels, packages): {alt_txt}"))
        out["evidence"] = ev
        out["tool_calls"] = tc
        print(f"[analytics_agent] {len(alt_rows)} alternative destination options "
              "pulled from gold")

    return out


# ---------------------------------------------------------------------------
# 4b) SPECIALIST NODE: knowledge_agent (Task 8 RAG, internal policies only)
# ---------------------------------------------------------------------------
@traced
def knowledge_agent(state: AgentState) -> Dict[str, Any]:
    ev = list(state.get("evidence", []))
    tc = list(state.get("tool_calls", []))
    errs = list(state.get("errors", []))
    q = state.get("request", "")
    passages: List[Dict[str, Any]] = []
    try:
        with _retriever_span(q) as _span:
            passages = retrieve_passages(q)
            try:
                _span.set_inputs({"question": q, "k": int(CONFIG["k_passages"])})
                _span.set_outputs(passages)
            except Exception:
                pass  # span API unavailable -> plain retrieval still works
        tc.append({"tool": "retrieve_passages",
                   "args": {"index": CONFIG["vs_index"], "k": CONFIG["k_passages"]}})
    except Exception as e:  # noqa: BLE001 - retrieval failure must not crash the agent
        errs.append({"type": "rag_unavailable", "detail": mask_pii(str(e))})
    # Cancellation/refund/change requests need the APPLICABLE rules per booking
    # line (charges by rate type, refund timeline) AND the FAQ-vs-policy conflict:
    # targeted follow-up retrievals so those specific passages are retrieved too.
    if any(i in state.get("detected_intents", [])
           for i in ("cancel_booking", "refund_request", "change_booking",
                     "multi_step")):
        for tq in (
            "hotel room cancellation charge refundable non-refundable rate first "
            "night 72 hours check-in package activity cancellation",
            "refund timeline initiated business days cards UPI wallets customer FAQ "
            "cancel hotel free of charge 48 hours",
        ):
            try:
                more = retrieve_passages(tq)
                tc.append({"tool": "retrieve_passages",
                           "args": {"index": CONFIG["vs_index"],
                                    "targeted_query": tq[:60]}})
                seen = {p.get("chunk_id") for p in passages}
                passages += [p for p in more if p.get("chunk_id") not in seen]
            except Exception as e:  # noqa: BLE001
                errs.append({"type": "rag_unavailable", "detail": mask_pii(str(e))})
        passages = sorted(
            passages,
            key=lambda d: (_DOC_PRECEDENCE.get(str(d.get("doc_type", "")).lower(), 3),
                           str(d.get("chunk_id", ""))))
    for p in passages:
        page = f", p.{p.get('page_number')}" if p.get("page_number") else ""
        ev.append(_evidence(
            "internal_policy",
            f"{p.get('doc_id')} - {p.get('title')} - {p.get('section')}{page} "
            f"(doc_type={p.get('doc_type')})",
            p.get("text", "")))
    print(f"[knowledge_agent] {len(passages)} passages retrieved "
          f"(precedence policy>guideline>faq)")
    return {"evidence": ev, "tool_calls": tc, "errors": errs,
            "plan": _pop_self(state, "knowledge_agent")}


# ---------------------------------------------------------------------------
# 4c) SPECIALIST NODE: research_agent (external CURRENT info only)
# ---------------------------------------------------------------------------
def _external_query(request: str) -> str:
    """Extract the external-info clause of a multi-part request as the research query."""
    parts = re.split(r"[?.,;]|\band\b", request or "")
    ext_parts = [p.strip() for p in parts if p.strip() and _EXTERNAL_RE.search(p)]
    q = max(ext_parts, key=len) if ext_parts else (request or "")
    filler = (r"(?i)\b(is there|anything new|anything else|i should know|i want to know|"
              r"please tell me|could you tell me|what is|what are|what's|the current|"
              r"current|latest|news|this month|this week|this year|today|about)\b")
    q = re.sub(filler, " ", q)
    q = re.sub(r"\s+", " ", q).strip(" ?,;")
    return q or (request or "")


def _research_query(state: AgentState) -> str:
    """Research query: the external-info clause, or - for alternative-destination
    requests - a current-info query about alternatives to the booking destination
    (GLD-001 checklist item 4: use current public information and cite the source)."""
    req = state.get("request", "") or ""
    q = _external_query(req)
    if not _EXTERNAL_RE.search(req) and _ALTERNATIVE_RE.search(req):
        dest = None
        m = re.search(r'"destination(?:_name)?":\s*"([^"]+?)"',
                      json.dumps(state.get("evidence", []), default=str))
        if m:
            dest = m.group(1)
        q = ((f"{dest} tourism travel guide weather events"
              if dest else "alternative travel destinations packages tourism")
             + " current information")
    return q


@traced
def research_agent(state: AgentState) -> Dict[str, Any]:
    ev = list(state.get("evidence", []))
    tc = list(state.get("tool_calls", []))
    errs = list(state.get("errors", []))
    q = _research_query(state)
    wiki: List[Dict[str, str]] = []
    web: List[Dict[str, str]] = []
    try:
        wiki = wikipedia_search(q, 2)
        tc.append({"tool": "wikipedia_search", "args": {"query": q}})
    except Exception as e:  # noqa: BLE001
        errs.append({"type": "wikipedia_unavailable", "detail": mask_pii(str(e))})
    try:
        web = web_search(q, 3)
        tc.append({"tool": "web_search", "args": {"query": q}})
    except Exception as e:  # noqa: BLE001
        errs.append({"type": "web_search_unavailable", "detail": mask_pii(str(e))})
    for r in wiki:
        ev.append(_evidence("external_research",
                            f"Wikipedia - {r['title']} ({r['url']}, "
                            f"accessed {CONFIG['as_of']})", r["summary"]))
    for r in web:
        ev.append(_evidence("external_research",
                            f"Web - {r['url']} (accessed {CONFIG['as_of']})",
                            r["summary"]))
    print(f"[research_agent] wiki={len(wiki)} web={len(web)} results (external info only)")
    return {"evidence": ev, "tool_calls": tc, "errors": errs,
            "plan": _pop_self(state, "research_agent")}


# ---------------------------------------------------------------------------
# 4d) G5 - confirmation handler (runs only after explicit user confirmation)
# ---------------------------------------------------------------------------
@traced
def confirmation_handler(state: AgentState) -> Dict[str, Any]:
    ev = list(state.get("evidence", []))
    tc = list(state.get("tool_calls", []))
    errs = list(state.get("errors", []))
    history = " ".join(m.get("content", "") for m in state.get("messages", []))
    ids = _extract_ids(history)

    if not (ids["customer_id"] and ids["booking_id"]):
        errs.append({"type": "missing_parameters",
                     "detail": "cannot confirm without customer/booking ids"})
        return {"evidence": ev, "tool_calls": tc, "errors": errs,
                "plan": [], "confirmation_required": False}
    action_type = next(
        (i for i in state.get("detected_intents", [])
         if i in ("cancel_booking", "refund_request", "change_booking")),
        "cancel_booking")

    # re-verify ownership before the write (G2)
    ok, _cust = verify_booking_ownership(ids["customer_id"], ids["booking_id"])
    if not ok:
        errs.append({"type": "authorization",
                     "detail": mask_pii(
                         "confirmation rejected - ownership check failed (G2)")})
        return {"evidence": ev, "tool_calls": tc, "errors": errs,
                "plan": [], "confirmation_required": False}

    booking_rows = get_booking_details_fn(ids["customer_id"], ids["booking_id"])
    payment_rows = get_payment_summary_fn(ids["booking_id"])
    cash = sum(float(p["amount"]) for p in payment_rows
               if p["payment_status"] == "Success"
               and p["payment_type"] in ("Full", "Deposit", "Balance"))
    b = booking_rows[0] if booking_rows else {}
    impact = (
        f"{action_type} booking {ids['booking_id']} (status {b.get('booking_status')}, "
        f"value INR {b.get('booking_value')}); cash collected INR {cash}. SIMULATED only - "
        f"no real booking was modified and no refund was issued.")
    request_id = log_action_request(
        ids["customer_id"], ids["booking_id"], action_type, impact)
    tc.append({"tool": "log_action_request",
               "args": dict(ids, request_id=request_id),
               "result": "SIMULATED record inserted"})
    ev.append(_evidence(
        "internal_data",
        f"{CONFIG['catalog']}.{CONFIG['ops_schema']}.agent_action_requests "
        f"(request_id={request_id})",
        {"action_type": action_type, "status": "SIMULATED",
         "impact_summary": impact, "executed": False}))
    print(f"[confirmation_handler] SIMULATED {action_type} logged "
          f"(request_id={request_id}) - no real change")
    return {"evidence": ev, "tool_calls": tc, "errors": errs,
            "plan": [], "confirmation_required": False}


# ---------------------------------------------------------------------------
# 5) synthesize_response (requirement 5) - exactly 3 labelled sections
# ---------------------------------------------------------------------------
@traced
def synthesize_response(state: AgentState) -> Dict[str, Any]:
    intents = state.get("detected_intents", [])
    ev = state.get("evidence", [])
    errs = state.get("errors", [])

    if "clarification_needed" in intents:
        final = (
            "I can help with that - please share your **customer ID** and the "
            "**booking ID** so I can look up your TravelCo booking details. "
            "For example: 'I am customer 17. Show me booking 92.'")
        return {"final_answer": final}
    if intents == ["ambiguous"] or not intents:
        final = (
            "I can help with TravelCo bookings and payments, our travel policies, "
            "and current external travel information. Could you rephrase your "
            "request? For example: 'Show me my booking 92' or 'What is the "
            "cancellation policy?'")
        return {"final_answer": final}

    by_tag = {
        t: [e for e in ev if e["tag"] == t]
        for t in ("internal_data", "internal_policy", "external_research")
    }

    lines: List[str] = ["## Booking facts (TravelCo data)"]
    if by_tag["internal_data"]:
        for e in by_tag["internal_data"]:
            lines.append(f"* ({e['source']}) {e['content'][:700]}")
    else:
        lines.append("* No TravelCo booking/payment data was needed or available for this request.")

    lines.append("")
    lines.append("## Policy (internal documents)")
    if by_tag["internal_policy"]:
        for e in by_tag["internal_policy"]:
            lines.append(f"* ({e['source']}) {e['content'][:700]}")
    else:
        lines.append("* No relevant internal policy passages were available for this request.")

    # FAQ-vs-formal-policy conflict made explicit when both sides were retrieved
    # (resolution follows the policies' own document-precedence clause).
    faq_48 = next((e for e in by_tag["internal_policy"]
                   if "faq" in str(e.get("source", "")).lower()
                   and "48" in str(e.get("content", ""))), None)
    pol_72 = next((e for e in by_tag["internal_policy"]
                   if "faq" not in str(e.get("source", "")).lower()
                   and "72" in str(e.get("content", ""))), None)
    if faq_48 and pol_72:
        lines.append(
            "* Conflict note (FAQ vs formal policy, resolved by precedence): the "
            "Customer FAQ says rooms can be cancelled free of charge up to 48 hours "
            "before check-in, while the formal Cancellation & Change Policy "
            "(POL-CXL-004 §3) charges the first night for a Refundable room "
            "cancelled 72 hours or less before check-in. Per the document-precedence "
            "clause the FORMAL POLICY prevails, so the estimated charge above "
            "follows the formal policy, not the FAQ.")
    lines.append("")
    lines.append("## External research")
    if by_tag["external_research"]:
        for e in by_tag["external_research"]:
            lines.append(f"* ({e['source']}) {e['content'][:700]}")
    else:
        lines.append("* No external research was needed or available for this request.")

    lines.append("")
    lines.append("### Uncertainty & disclosures")
    lines.append(
        f"* Internal data and policies are accurate as of {CONFIG['as_of']}; "
        "external information is current public web content and may change.")
    for e_ in errs:
        lines.append(f"* Issue: {e_.get('type')} - {e_.get('detail')}")

    simulated = any(
        "SIMULATED" in str(e.get("content", "")) for e in by_tag["internal_data"])
    if state.get("confirmation_required"):
        lines.append("")
        lines.append(
            "**Confirmation required (nothing has been changed yet).** "
            "Please reply 'Yes, I confirm' to record this action as a "
            "SIMULATED request - no real booking will be modified.")
    if simulated and not state.get("confirmation_required"):
        lines.append("")
        lines.append(
            "**Action recorded as SIMULATED only** - no real booking was "
            "cancelled, refunded or modified, and no payment was issued.")

    final = mask_pii("\n".join(lines))
    print("[synthesize_response] final answer built (3 sections + citations + disclosures)")
    return {"final_answer": final}


# ---------------------------------------------------------------------------
# 6) GRAPH ASSEMBLY (requirement 1) - sequential multi-step execution
# ---------------------------------------------------------------------------
def _build_graph():
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor)
    g.add_node("analytics_agent", analytics_agent)
    g.add_node("knowledge_agent", knowledge_agent)
    g.add_node("research_agent", research_agent)
    g.add_node("confirmation_handler", confirmation_handler)
    g.add_node("synthesize_response", synthesize_response)

    g.add_edge(START, "supervisor")
    targets = {
        "analytics_agent": "analytics_agent",
        "knowledge_agent": "knowledge_agent",
        "research_agent": "research_agent",
        "confirmation_handler": "confirmation_handler",
        "synthesize_response": "synthesize_response",
    }
    g.add_conditional_edges("supervisor", route_after_supervisor, targets)
    for agent in ("analytics_agent", "knowledge_agent", "research_agent"):
        g.add_conditional_edges(
            agent, route_after_agent,
            {k: v for k, v in targets.items() if k != "confirmation_handler"})
    g.add_edge("confirmation_handler", "synthesize_response")
    g.add_edge("synthesize_response", END)
    return g.compile()


compiled_graph = _build_graph()

__all__ = [
    "AgentState", "CONFIG", "compiled_graph", "configure",
    "ensure_action_requests_table", "validate_readonly_gold_sql", "gold_sql_tool",
    "mask_pii", "register_pii_terms", "retrieve_passages", "wikipedia_search",
    "web_search", "log_action_request", "verify_booking_ownership", "supervisor",
    "analytics_agent", "knowledge_agent", "research_agent", "synthesize_response",
    "confirmation_handler",
]
