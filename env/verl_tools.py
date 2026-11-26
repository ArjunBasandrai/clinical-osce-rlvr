import asyncio
from typing import Any
from uuid import uuid4

from env.clinical_tools import ClinicalEnvSession, load_alias_map

try:
    from verl.tools.base_tool import BaseTool
    from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
except ImportError:
    class BaseTool:
        def __init__(self, config: dict, tool_schema: Any):
            self.config = config
            self.tool_schema = tool_schema

    class ToolResponse:
        def __init__(self, text: str = ""):
            self.text = text

    OpenAIFunctionToolSchema = Any

_ALIAS_MAP = load_alias_map()
_SESSIONS: dict[str, ClinicalEnvSession] = {}


class _ClinicalBaseTool(BaseTool):
    tool_name: str = ""

    async def create(
        self,
        instance_id: str | None = None,
        osce_json: str | dict[str, Any] | None = None,
        **kwargs,
    ) -> tuple[str, ToolResponse]:
        # 1. Reuse or initialize shared session for this rollout
        iid = instance_id or str(uuid4())
        if iid not in _SESSIONS:
            create_kwargs = kwargs.get("create_kwargs") or {}
            raw_osce = (
                osce_json
                or create_kwargs.get("osce_json")
                or kwargs.get("extra_info", {}).get("osce_json")
            )
            if raw_osce is None:
                raise ValueError(f"Missing osce_json for instance_id={iid}")
            _SESSIONS[iid] = ClinicalEnvSession(raw_osce, alias_map=_ALIAS_MAP)
        return iid, ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs,
    ) -> tuple[ToolResponse, float, dict[str, Any]]:
        # 2. Run blocking HTTP/lookup off the event loop
        session = _SESSIONS[instance_id]
        obs, done = await asyncio.to_thread(session.execute, self.tool_name, parameters)
        metrics = dict(session.stats)
        metrics["done"] = done
        return ToolResponse(text=obs), 0.0, metrics

    async def release(self, instance_id: str, **kwargs) -> None:
        # 3. Clean up session state
        _SESSIONS.pop(instance_id, None)


class AskPatientTool(_ClinicalBaseTool):
    tool_name = "ask_patient"


class OrderTestTool(_ClinicalBaseTool):
    tool_name = "order_test"


class SubmitDiagnosisTool(_ClinicalBaseTool):
    tool_name = "submit_diagnosis"