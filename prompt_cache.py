"""Explicit provider cache breakpoint payloads; no automatic network clients."""


def cache_payload(model, instructions, question, max_tokens=128):
    for name, value in (("model", model), ("instructions", instructions), ("question", question)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be nonempty text")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    return {"model": model, "max_tokens": max_tokens,
            "system": [{"type": "text", "text": instructions,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": question}]}


def usage_counters(response):
    """Preserve missing counters as None; do not infer that a hit occurred."""
    usage = response.get("usage", {}) if isinstance(response, dict) else response.usage
    result = {}
    for field in ("cache_creation_input_tokens", "cache_read_input_tokens", "input_tokens", "output_tokens"):
        value = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{field} must be a nonnegative integer or missing")
        result[field] = value
    return result


def ask(client, model, instructions, question, max_tokens=128):
    """Explicitly invoke an injected SDK client and report returned usage.

    Passing a real client performs a billable provider request. The shipped
    smoke command never calls this function with a real network client.
    """
    response = client.messages.create(**cache_payload(model, instructions, question, max_tokens))
    return response, usage_counters(response)
