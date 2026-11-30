"""Track calls made through an OpenAI-compatible gateway or proxy.

    pip install agentcost openai
    export GATEWAY_BASE_URL=...  GATEWAY_API_KEY=...  AGENTCOST_API_KEY=...  AGENTCOST_PROJECT_ID=...
    python examples/gateway_quickstart.py

Prints the trace id and the recorded usage; never the prompt or reply.
"""
import os

from openai import OpenAI

from agentcost import track_costs

track_costs.init(
    api_key=os.environ["AGENTCOST_API_KEY"],
    project_id=os.environ["AGENTCOST_PROJECT_ID"],
)

client = OpenAI(base_url=os.environ["GATEWAY_BASE_URL"], api_key=os.environ["GATEWAY_API_KEY"])

with track_costs.agent("example-agent"):
    with track_costs.workflow("example-job") as trace_id:
        with track_costs.step("answer"):
            response = client.chat.completions.create(
                model=os.environ.get("MODEL", "gpt-4o"),
                messages=[{"role": "user", "content": "Say hello."}],
                max_tokens=16,
            )
        # Streamed calls are tracked too; usage arrives at the end of the stream.
        with track_costs.step("answer-streamed"):
            for _ in client.chat.completions.create(
                model=os.environ.get("MODEL", "gpt-4o"),
                messages=[{"role": "user", "content": "Say hello."}],
                max_tokens=16,
                stream=True,
            ):
                pass
        track_costs.outcome(True, label="done")

usage = response.usage
print(f"trace {trace_id}: {usage.prompt_tokens} input / {usage.completion_tokens} output tokens")
track_costs.shutdown()  # flush before exit
