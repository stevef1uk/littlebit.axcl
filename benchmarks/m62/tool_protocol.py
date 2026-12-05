"""OpenAI-style function/tool calling adapter for the M62 14B 4K server."""

import json
import re
import uuid


def _strip_code_fence(text: str) -> str:
    """Strip a single surrounding markdown code fence if present."""
    s = text.strip()
    if s.startswith("```"):
        m = re.match(r"^```(?:json|JSON)?\s*\n([\s\S]*?)\n```\s*$", s)
        if m:
            return m.group(1).strip()
    return s


def prepare(r):
    """Validate tools/tool_choice and flatten tool history into Qwen ChatML messages."""
    tools = r.get("tools") or []
    choice = r.get("tool_choice", "auto" if tools else "none")
    if r.get("functions") or r.get("function_call"):
        raise ValueError("Use tools, not legacy functions")

    names = {}
    for t in tools:
        f = t["function"]
        name = f["name"]
        if t.get("type") != "function" or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or name in names:
            raise ValueError("Invalid tool definition")
        names[name] = f

    if isinstance(choice, dict):
        if choice.get("type") != "function" or choice["function"]["name"] not in names:
            raise ValueError("Unknown tool choice")
        fn = choice["function"]["name"]
        allowed = {fn: names[fn]}
        required = True
    elif choice in ("auto", "none", "required"):
        allowed = names if choice != "none" else {}
        required = choice == "required"
    else:
        raise ValueError("Invalid tool_choice")

    if required and not allowed:
        raise ValueError("No tools available")

    messages = []
    pending = {}
    for m in r["messages"]:
        role = m["role"]
        content = m.get("content")
        if role == "tool":
            cid = m["tool_call_id"]
            if cid not in pending or not isinstance(content, str):
                raise ValueError("Invalid tool result")
            messages.append(
                {
                    "role": "user",
                    "content": "Tool result for "
                    + pending.pop(cid)
                    + ": "
                    + json.dumps(content)
                    + "\nUse this result to answer the original question.",
                }
            )
        elif role == "assistant" and m.get("tool_calls"):
            if pending:
                raise ValueError("Missing tool results")
            calls = m["tool_calls"]
            records = []
            for c in calls:
                f = c["function"]
                cid = c["id"]
                args = json.loads(f["arguments"])
                if c.get("type") != "function" or cid in pending or not isinstance(args, dict):
                    raise ValueError("Invalid tool history")
                pending[cid] = f["name"]
                records.append({"name": f["name"], "arguments": args})
            messages.append({"role": "assistant", "content": json.dumps(records[0] if len(records) == 1 else records)})
        elif role in ("system", "user", "assistant") and isinstance(content, str) and not pending:
            messages.append({"role": role, "content": content})
        else:
            raise ValueError("Invalid message")

    if pending:
        raise ValueError("Missing tool results")

    if allowed:
        instruction = (
            "Available tools: "
            + json.dumps(list(allowed.values()), ensure_ascii=False)
            + '\nTo call a tool return ONLY JSON {"name":"tool_name","arguments":{...}}. '
            "Never invent tool results. Call at most one tool per response. "
        )
        instruction += (
            "You must call a tool."
            if required
            else "If no tool is needed, answer normally. Use supplied tool results when sufficient."
        )
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] += "\n" + instruction
        else:
            messages.insert(0, {"role": "system", "content": instruction})

    return messages, allowed, required


def parse(text, allowed, required, finish):
    """Parse JSON tool call output against allowed schemas and finish reason."""
    if not allowed:
        return None
    try:
        obj = json.loads(_strip_code_fence(text))
    except ValueError:
        obj = None

    if isinstance(obj, dict) and set(obj) == {"name", "arguments"}:
        name = obj["name"]
        args = obj["arguments"]
        if not isinstance(name, str) or name not in allowed or not isinstance(args, dict) or finish != "stop":
            raise ValueError("Invalid or incomplete generated tool call")
        schema = allowed[name].get("parameters", {})
        if any(k not in args for k in schema.get("required", [])):
            raise ValueError("Missing required tool argument")
        if schema.get("additionalProperties") is False and set(args) - set(schema.get("properties", {})):
            raise ValueError("Unexpected tool argument")
        return {
            "id": "call_" + uuid.uuid4().hex,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }

    if required:
        raise ValueError("Model did not produce required tool call")
    return None
