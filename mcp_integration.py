from typing import Dict

class MCPIntegration:
    def validate_action(self, action: str, threat_type: str) -> Dict[str, str]:
        valid_actions = {'quarantine', 'monitor', 'block', 'alert'}
        return {'approved': action.lower() in valid_actions, 'reason': 'Mock validation'}
