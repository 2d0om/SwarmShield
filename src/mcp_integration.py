from typing import Dict

class MCPIntegration:
    def __init__(self):
        self.logger = None  # Assume logger is set elsewhere if needed

    def validate_action(self, action: str, threat_type: str) -> Dict[str, str]:
        """Mock MCP validation for demo purposes."""
        valid_actions = {"quarantine", "monitor", "block", "alert"}
        if action.lower() in valid_actions:
            return {"approved": True, "reason": f"Mock approval for {action} on {threat_type}"}
        return {"approved": False, "reason": f"Invalid action {action} for {threat_type}"}

# Test the mock (optional)
if __name__ == "__main__":
    mcp = MCPIntegration()
    print(mcp.validate_action("quarantine", "ransomware"))
    print(mcp.validate_action("invalid", "ransomware"))