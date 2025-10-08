import logging
import json
import asyncio
import os
from src.agents.detector import DetectorAgent, ConfigManager
from src.agents.simulator import SimulatorAgent
from src.agents.responder import ResponderAgent

# Configuration
ALERTS_PATH = "output/alerts.json"
LOG_FILE = "detector_agent.log"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def run_pipeline():
    """
    Orchestrates the threat detection and response pipeline.
    """
    logger.info("Starting security pipeline...")

    # 1. Detector Agent: Process data and detect anomalies
    logger.info("--- Running Detector Agent ---")
    config = ConfigManager()
    detector = DetectorAgent(config) # Initialize
    detector.train_model() # This processes data and trains the ML model
    anomalies = detector.detect_anomalies()

    if not anomalies:
        logger.info("No anomalies detected. Pipeline finished.")
        return

    # 2. Simulator Agent: Simulate attack paths for detected anomalies
    logger.info("--- Running Simulator Agent ---")
    simulator = SimulatorAgent() # Initialize
    simulator.train_rl(episodes=50) # Train the RL model
    
    # Simulate threats for each anomaly and collect alerts
    alerts = [simulator.simulate(anomaly) for anomaly in anomalies]
    
    # Ensure output directory exists
    output_dir = os.path.dirname(ALERTS_PATH)
    os.makedirs(output_dir, exist_ok=True)

    with open(ALERTS_PATH, 'w') as f:
        json.dump(alerts, f, indent=4)
    logger.info(f"Generated {len(alerts)} threat alerts.")

    # 3. Responder Agent: Prioritize threats and suggest actions
    logger.info("--- Running Responder Agent ---")
    responder = ResponderAgent() # Initialize
    # The responder's respond method is async, so we run it for each alert
    final_alerts = [asyncio.run(responder.respond(alert)) for alert in alerts]
    logger.info("Final responses generated and saved.")

if __name__ == "__main__":
    run_pipeline()