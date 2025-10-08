import asyncio
import json
from agents.detector import DetectorAgent, ConfigManager
from agents.simulator import SimulatorAgent
from dotenv import load_dotenv

load_dotenv()
config = ConfigManager()
detector = DetectorAgent(config)
simulator = SimulatorAgent(config)

# Train
detector.train_model([])
simulator.train_model([])

# Test chain
sample_log = {
    "timestamp": "2025-10-03T15:04:45.486572",
    "event_type": "S3:PutObject",
    "user_id": "user-12345",
    "ip_address": "192.168.1.100",
    "action": "encrypt_file",
    "file_size": 1048576,
    "access_count": 5,
    "error_code": 0,
    "is_encrypted": True
}
detector_result = asyncio.run(detector.detect(json.dumps(sample_log)))
simulator_input = json.dumps(detector_result)
simulator_result = asyncio.run(simulator.simulate(simulator_input))
print("Simulator Result:", simulator_result)