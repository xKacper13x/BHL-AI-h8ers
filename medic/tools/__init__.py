PUBLIC_REASON_ARG = "reason"

TOOLS = [{
    "type": "function",
    "name": "ping",
    "description": "Testowe narzędzie. Zwraca 'pong' i podany tekst.",
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "Krótko: dlaczego używasz tego narzędzia."},
            "text": {"type": "string", "description": "Dowolny tekst do odesłania."},
        },
        "required": ["reason", "text"],
    },
}]

def get_tool_definitions():
    return TOOLS

def dispatch_tool(name, args):
    if name == "ping":
        return {"ok": True, "result": f"pong: {args.get('text', '')}"}
    return {"ok": False, "error": f"Nieznane narzędzie: {name}. Dostępne: ping"}