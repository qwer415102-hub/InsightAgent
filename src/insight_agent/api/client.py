import httpx

from insight_agent.agent.state import AgentResult

API_URL = "http://127.0.0.1:8010/agent/query"
_ERROR_CODES = {
    "invalid_request", "local_only", "agent_busy", "llm_unconfigured",
    "llm_endpoint_denied", "llm_unavailable", "analysis_failed",
}


class APIError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def submit_query(dataset_id: str, mode: str, question: str) -> AgentResult:
    try:
        with httpx.Client(timeout=httpx.Timeout(75, connect=2), trust_env=False) as client:
            response = client.post(API_URL, json={
                "dataset_id": dataset_id, "mode": mode, "question": question,
            })
    except httpx.TimeoutException:
        raise APIError("api_timeout") from None
    except httpx.HTTPError:
        raise APIError("api_unavailable") from None
    try:
        if not response.is_success:
            code = response.json()["detail"]["code"]
            raise APIError(code if isinstance(code, str) and code in _ERROR_CODES else "analysis_failed")
        return AgentResult.model_validate_json(response.content)
    except (ValueError, KeyError, TypeError):
        raise APIError("analysis_failed") from None
