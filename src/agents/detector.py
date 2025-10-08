"""
# pip install --upgrade langchain-google-genai
detector.py - Ransomware SwarmShield AI: Detector Agent

This module implements a production-grade Detector Agent for ransomware detection
in cloud environments using LangChain, MCP, and ML-based anomaly detection.

Author: Adapted by Grok (xAI) from Claude Opus Guidance
Project: GITEX Global 2025 AI Startup Challenge - Track 2
Compliance: UAE Cybersecurity Standards, Secure AI Design
"""

import os
import json
import logging
import asyncio
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
import torch
import hashlib

# Core dependencies
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

# LangChain components
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.callbacks.manager import get_openai_callback

# Environment and configuration
from dotenv import load_dotenv
try:
    from google.cloud import logging_v2
    from google.oauth2 import service_account
except Exception:
    logging_v2 = None
    service_account = None
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('detector_agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class DetectionResult:
    """Data class for detection results."""
    timestamp: str
    is_anomaly: bool
    anomaly_score: float
    event_type: str
    risk_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    details: Dict[str, Any]
    recommended_actions: List[str]

class ConfigManager:
    """Manages configuration and environment variables securely."""
    
    def __init__(self, env_path: str = ".env"):
        """
        Initialize configuration manager.
        
        Args:
            env_path: Path to .env file
        """
        load_dotenv(env_path)
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "[YOUR_GEMINI_API_KEY]")
        self.log_source = os.getenv("LOG_SOURCE", "data/processed_all.csv")
        self.anomaly_threshold = float(os.getenv("ANOMALY_THRESHOLD", "-0.5"))
        self.model_temperature = float(os.getenv("MODEL_TEMPERATURE", "0.1"))
        
        if self.gemini_api_key == "[YOUR_GEMINI_API_KEY]":
            logger.warning("Gemini API key not configured. Please set GEMINI_API_KEY in .env")
    
    def validate(self) -> bool:
        """Validate required configuration."""
        return self.gemini_api_key != "[YOUR_GEMINI_API_KEY]" and bool(self.gemini_api_key.strip())

class AnomalyDetectionEngine:
    """ML-based anomaly detection engine using IsolationForest."""
    
    def __init__(self, contamination: float = 0.1):
        """
        Initialize anomaly detection engine.
        
        Args:
            contamination: Expected proportion of anomalies in dataset
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
            max_samples='auto',
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        self.is_trained = False
        logger.info("Anomaly detection engine initialized")
    
    def extract_features(self, log_entry: Dict[str, Any]) -> np.ndarray:
        """
        Extract numerical features from log entry.
        
        Args:
            log_entry: Dictionary containing log data
            
        Returns:
            Feature vector as numpy array
        """
        features = []
        
        # Numerical features
        features.append(log_entry.get('file_size', 0))
        features.append(log_entry.get('access_count', 0))
        features.append(log_entry.get('error_code', 0))
        features.append(1 if log_entry.get('is_encrypted', False) else 0)
        features.append(len(log_entry.get('user_id', '')))
        features.append(len(log_entry.get('ip_address', '')))
        
        # Time-based features
        timestamp = log_entry.get('timestamp', datetime.now().isoformat())
        try:
            dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            features.append(dt.hour)
            features.append(dt.weekday())
        except:
            features.extend([0, 0])
        
        # Action risk score (heuristic)
        high_risk_actions = ['DeleteObject', 'PutBucketPolicy', 'ModifyInstanceAttribute', 'encrypt']
        action = log_entry.get('action', '').lower()
        risk_score = sum(1 for risky in high_risk_actions if risky.lower() in action)
        features.append(risk_score)
        
        return np.array(features).reshape(1, -1)
    
    def train(self, log_entries: List[Dict[str, Any]]) -> None:
        """
        Train the anomaly detection model.
        
        Args:
            log_entries: List of log entries for training
        """
        if len(log_entries) < 10:
            logger.warning(f"Insufficient training data: {len(log_entries)} entries")
            return
        
        try:
            features = np.vstack([self.extract_features(entry) for entry in log_entries])
            features_scaled = self.scaler.fit_transform(features)
            self.model.fit(features_scaled)
            self.is_trained = True
            logger.info(f"Model trained on {len(log_entries)} log entries")
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise
    
    def predict(self, log_entry: Dict[str, Any]) -> Tuple[bool, float]:
        """
        Predict if log entry is anomalous.
        
        Args:
            log_entry: Single log entry to analyze
            
        Returns:
            Tuple of (is_anomaly, anomaly_score)
        """
        if not self.is_trained:
            logger.warning("Model not trained, using heuristics")
            return self._heuristic_detection(log_entry)
        
        try:
            features = self.extract_features(log_entry)
            features_scaled = self.scaler.transform(features)
            
            prediction = self.model.predict(features_scaled)[0]
            score = self.model.score_samples(features_scaled)[0]
            
            is_anomaly = prediction == -1
            return is_anomaly, float(score)
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            return self._heuristic_detection(log_entry)
    
    def _heuristic_detection(self, log_entry: Dict[str, Any]) -> Tuple[bool, float]:
        """Fallback heuristic-based detection."""
        risk_indicators = [
            'encrypt' in log_entry.get('action', '').lower(),
            log_entry.get('file_size', 0) > 1000000000,  # >1GB
            log_entry.get('access_count', 0) > 100,
            'delete' in log_entry.get('action', '').lower(),
            log_entry.get('error_code', 0) > 400
        ]
        risk_score = -sum(risk_indicators) / len(risk_indicators)
        return sum(risk_indicators) >= 2, risk_score

class DetectorAgent:
    """
    Main Detector Agent for ransomware detection using LangChain and ML.
    Implements MCP-compatible tool calls and optimized LLM usage.
    """
    
    def __init__(self, config: ConfigManager):
        """
        Initialize the Detector Agent.
        
        Args:
            config: Configuration manager instance
        """
        self.config = config
        self.anomaly_engine = AnomalyDetectionEngine()
        self.llm = None
        self.agent_executor = None
        self.detection_cache = {}
        
        # Initialize LLM with quota optimization
        if config.validate():
            self._initialize_llm()
            self._initialize_agent()
        else:
            logger.error("Configuration invalid. Agent running in degraded mode.")
    
    def _initialize_llm(self) -> None:
        """Initialize Google Gemini LLM with optimization settings."""
        try:
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-1.0-pro",
                google_api_key=self.config.gemini_api_key,
                temperature=self.config.model_temperature,
                max_output_tokens=512,  # Limit output for quota optimization
                convert_system_message_to_human=True
            )
            logger.info("LLM initialized successfully")
        except Exception as e:
            logger.error(f"LLM initialization failed: {str(e)}")
            raise
    
    def _create_tools(self) -> List[Tool]:
        """
        Create MCP-compatible tools for the agent.
        
        Returns:
            List of Tool objects
        """
        tools = [
            Tool(
                name="fetch_cloud_logs",
                func=self._fetch_cloud_logs,
                description="Fetches cloud logs from configured source (AWS CloudTrail, Azure, etc.). Input: time_range in format 'last_1h', 'last_24h', etc."
            ),
            Tool(
                name="analyze_log_entry",
                func=self._analyze_log_entry,
                description="Analyzes a single log entry for ransomware indicators. Input: JSON string of log entry."
            ),
            Tool(
                name="check_threat_intel",
                func=self._check_threat_intel,
                description="Checks IP/domain against threat intelligence. Input: IP address or domain name."
            ),
            Tool(
                name="calculate_risk_score",
                func=self._calculate_risk_score,
                description="Calculates comprehensive risk score for an event. Input: JSON string with event details."
            )
        ]
        return tools
    
    def _initialize_agent(self) -> None:
        """Initialize LangChain ReAct agent with tools."""
        tools = self._create_tools()

        # Optimized prompt template for quota efficiency
        template = """You are a ransomware detection specialist. Analyze security events efficiently.

Tools available:
{tools}

Tool Names: {tool_names}

Question: {input}

Reasoning:
{agent_scratchpad}

Be concise. Use tools only when necessary."""

        prompt = PromptTemplate(
            template=template,
            input_variables=["input", "tools", "tool_names", "agent_scratchpad"]
        )

        try:
            agent = create_react_agent(
                llm=self.llm,
                tools=tools,
                prompt=prompt
            )

            self.agent_executor = AgentExecutor(
                agent=agent,
                tools=tools,
                verbose=True,
                max_iterations=3,
                handle_parsing_errors=True,
                return_intermediate_steps=False
            )
            logger.info("Agent executor initialized successfully")
        except Exception as e:
            logger.error(f"Agent initialization failed: {str(e)}")
            raise
    
    @lru_cache(maxsize=128)
    def _get_cached_detection(self, log_hash: str) -> Optional[Dict]:
        """Cache detection results to minimize redundant LLM calls."""
        return self.detection_cache.get(log_hash)
    
    def _hash_log_entry(self, log_entry: Dict[str, Any]) -> str:
        """Create hash of log entry for caching."""
        log_str = json.dumps(log_entry, sort_keys=True)
        return hashlib.md5(log_str.encode()).hexdigest()
    
    # MCP-Compatible Tool Functions
    
    def _fetch_cloud_logs(self, time_range: str) -> str:
        """
        Fetch cloud logs (simulated for demonstration).
        In production, integrate with AWS CloudTrail SDK, Azure Monitor, etc.
        
        Args:
            time_range: Time range for log retrieval
            
        Returns:
            JSON string of log entries
        """
        try:
            logger.info(f"Fetching logs for time range: {time_range}")
            
            # Simulated log data
            sample_logs = [
                {
                    "timestamp": datetime.now().isoformat(),
                    "event_type": "S3:PutObject",
                    "user_id": "user-12345",
                    "ip_address": "192.168.1.100",
                    "action": "encrypt_file",
                    "file_size": 1048576,
                    "access_count": 5,
                    "error_code": 0,
                    "is_encrypted": True
                },
                {
                    "timestamp": datetime.now().isoformat(),
                    "event_type": "EC2:ModifyInstanceAttribute",
                    "user_id": "admin-001",
                    "ip_address": "10.0.0.50",
                    "action": "modify_security_group",
                    "file_size": 0,
                    "access_count": 1,
                    "error_code": 0,
                    "is_encrypted": False
                }
            ]
            
            return json.dumps(sample_logs)
        except Exception as e:
            logger.error(f"Log fetch failed: {str(e)}")
            return json.dumps({"error": str(e)})
    
    def _analyze_log_entry(self, log_entry_json: str) -> str:
        """
        Analyze single log entry using ML model.
        
        Args:
            log_entry_json: JSON string of log entry
            
        Returns:
            Analysis result as string
        """
        try:
            log_entry = json.loads(log_entry_json)
            log_hash = self._hash_log_entry(log_entry)
            
            # Check cache first
            cached = self._get_cached_detection(log_hash)
            if cached:
                logger.info("Using cached detection result")
                return json.dumps(cached)
            
            # ML-based detection
            is_anomaly, score = self.anomaly_engine.predict(log_entry)
            
            result = {
                "is_anomaly": is_anomaly,
                "anomaly_score": score,
                "risk_level": self._determine_risk_level(score),
                "indicators": self._extract_indicators(log_entry)
            }
            
            # Cache result
            self.detection_cache[log_hash] = result
            
            return json.dumps(result)
        except Exception as e:
            logger.error(f"Log analysis failed: {str(e)}")
            return json.dumps({"error": str(e)})
    
    def _check_threat_intel(self, indicator: str) -> str:
        """
        Check indicator against threat intelligence.
        In production, integrate with threat intel APIs (VirusTotal, AlienVault, etc.).
        
        Args:
            indicator: IP address or domain
            
        Returns:
            Threat intelligence result as string
        """
        try:
            logger.info(f"Checking threat intel for: {indicator}")
            
            # Simulated response (mock for zero-cost)
            threat_data = {
                "indicator": indicator,
                "is_malicious": True if "192.168" in indicator else False,
                "confidence": 0.85 if "192.168" in indicator else 0.1,
                "source": "mock_threat_intel"
            }
            return json.dumps(threat_data)
        except Exception as e:
            logger.error(f"Threat intel check failed: {str(e)}")
            return json.dumps({"error": str(e)})
    
    def _calculate_risk_score(self, event_details_json: str) -> str:
        """
        Calculate comprehensive risk score for an event.
        
        Args:
            event_details_json: JSON string with event details
            
        Returns:
            Risk assessment as string
        """
        try:
            event_details = json.loads(event_details_json)
            score = event_details.get("anomaly_score", 0)
            threat_data = json.loads(self._check_threat_intel(event_details.get("ip_address", "")))
            
            combined_score = (score * 0.6) + (threat_data.get("confidence", 0) * 0.4)
            risk_level = self._determine_risk_level(combined_score)
            
            result = {
                "risk_score": combined_score,
                "risk_level": risk_level,
                "assessment_time": datetime.now().isoformat()
            }
            return json.dumps(result)
        except Exception as e:
            logger.error(f"Risk calculation failed: {str(e)}")
            return json.dumps({"error": str(e)})
    
    def _determine_risk_level(self, score: float) -> str:
        """Determine risk level based on anomaly score."""
        if score < -1.0:
            return "CRITICAL"
        elif score < -0.5:
            return "HIGH"
        elif score < 0.0:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _extract_indicators(self, log_entry: Dict[str, Any]) -> Dict[str, Any]:
        """Extract key indicators from log entry."""
        return {
            "ip_address": log_entry.get("ip_address", ""),
            "action": log_entry.get("action", ""),
            "file_size": log_entry.get("file_size", 0),
            "is_encrypted": log_entry.get("is_encrypted", False)
        }
    
    async def detect(self, input_data: str) -> Dict[str, Any]:
        """
        Execute detection workflow asynchronously.
        
        Args:
            input_data: Input query or log data
            
        Returns:
            Detection result dictionary
        """
        with get_openai_callback() as cb:
            try:
                result = await asyncio.to_thread(
                    lambda: self.agent_executor.invoke({"input": input_data})
                )
                logger.info(f"Token usage: {cb.total_tokens} tokens")
                return {"result": result["output"], "tokens_used": cb.total_tokens}
            except Exception as e:
                logger.error(f"Detection failed: {str(e)}")
                return {"error": str(e), "tokens_used": cb.total_tokens}

    def train_model(self, log_entries: List[Dict[str, Any]] = None) -> None:
        """Train the anomaly detection model with all CSV files from data/raw/."""

        import glob
        import re
        raw_dir = "data/raw/"
        expected_columns = [
            "timestamp", "ip_address", "action", "file_size", "access_count", "error_code", "is_encrypted"
        ]
        log_entries = log_entries if log_entries is not None else []

        # Fetch live logs from Google Cloud Logging and merge
        try:
            if not (logging_v2 and service_account):
                raise ImportError("google-cloud-logging not available")
            credentials = service_account.Credentials.from_service_account_file(
                'sternluck-9103acfd3de2.json'
            )
            client = logging_v2.LoggingServiceV2Client(credentials=credentials)

            project_id = os.getenv("GOOGLE_PROJECT_ID", "sternluck-9103acfd3de2")
            request = logging_v2.ListLogEntriesRequest(
                resource_names=[f"projects/{project_id}"],
                filter="timestamp >= '2025-10-07T00:00:00Z'",
                order_by="timestamp desc",
                page_size=100
            )
            entries = client.list_log_entries(request=request)
            live_logs: List[Dict[str, Any]] = []
            for entry in entries:
                live_logs.append({
                    "timestamp": entry.timestamp.isoformat() if getattr(entry, "timestamp", None) else "N/A",
                    "ip_address": getattr(entry, "resource", None).labels.get("instance_id", "N/A") if getattr(entry, "resource", None) and getattr(entry.resource, "labels", None) else "N/A",
                    "action": entry.json_payload.get("methodName", "N/A") if getattr(entry, "json_payload", None) else "N/A",
                    "file_size": 0,
                    "access_count": 1,
                    "error_code": 1 if getattr(entry, "severity", None) and getattr(entry.severity, "name", "").upper() == "ERROR" else 0,
                    "is_encrypted": False
                })
            if live_logs:
                log_entries.extend(live_logs)
                logger.info(f"Fetched and merged {len(live_logs)} live logs from Google Cloud Logging")
        except Exception as e:
            logger.warning(f"Skipping live log fetch due to error: {e}")

        if not os.path.isdir(raw_dir):
            logger.warning(f"Raw data directory not found: {raw_dir}")
        csv_files = glob.glob(os.path.join(raw_dir, "*.csv"))
        all_dfs = []
        if not csv_files:
            logger.warning(f"No CSV files found in {raw_dir}. Using fallback synthetic dataset.")
            # Fallback: create 20 synthetic entries with realistic values
            for i in range(20):
                entry = {
                    "timestamp": (datetime.now()).isoformat(),
                    "ip_address": f"192.168.1.{100+i}",
                    "action": "encrypt_file" if i % 3 == 0 else ("attack_instance" if i % 5 == 0 else "access_log"),
                    "file_size": 1048576 if i % 3 == 0 else (2048 if i % 5 == 0 else 1024),
                    "access_count": 5 + i,
                    "error_code": 0 if i % 3 == 0 else (403 if i % 5 == 0 else 0),
                    "is_encrypted": i % 3 == 0,
                    "stage": 1 if re.search(r"encrypt|attack", "encrypt_file" if i % 3 == 0 else ("attack_instance" if i % 5 == 0 else "access_log"), re.IGNORECASE) else 0
                }
                log_entries.append(entry)
        else:
            for file in csv_files:
                try:
                    df = pd.read_csv(file)
                    # Standardize column names
                    rename_map = {
                        'Timestamp': 'timestamp',
                        'timestamp': 'timestamp',
                        'Source IP': 'ip_address',
                        'src_ip': 'ip_address',
                        'IP Address': 'ip_address',
                        'Label': 'action',
                        'Action': 'action',
                        'FileSize': 'file_size',
                        'file_size': 'file_size',
                        'AccessCount': 'access_count',
                        'access_count': 'access_count',
                        'ErrorCode': 'error_code',
                        'error_code': 'error_code',
                        'IsEncrypted': 'is_encrypted',
                        'is_encrypted': 'is_encrypted'
                    }
                    df = df.rename(columns=rename_map)
                    # Add missing columns with intelligent defaults
                    for col in expected_columns:
                        if col not in df.columns:
                            if col == "timestamp":
                                df[col] = datetime.now().isoformat()
                                logger.warning(f"Missing column '{col}' in {file}, defaulting to current time.")
                            elif col == "ip_address":
                                df[col] = "0.0.0.0"
                                logger.warning(f"Missing column '{col}' in {file}, defaulting to '0.0.0.0'.")
                            elif col == "action":
                                df[col] = "unknown"
                                logger.warning(f"Missing column '{col}' in {file}, defaulting to 'unknown'.")
                            elif col == "is_encrypted":
                                df[col] = False
                                logger.warning(f"Missing column '{col}' in {file}, defaulting to False.")
                            else:
                                df[col] = 0
                                logger.warning(f"Missing column '{col}' in {file}, defaulting to 0.")
                    # Standardize types
                    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce").dt.strftime('%Y-%m-%dT%H:%M:%S')
                    df["ip_address"] = df["ip_address"].astype(str)
                    df["action"] = df["action"].astype(str)
                    df["file_size"] = pd.to_numeric(df["file_size"], errors="coerce").fillna(0).astype(int)
                    df["access_count"] = pd.to_numeric(df["access_count"], errors="coerce").fillna(0).astype(int)
                    df["error_code"] = pd.to_numeric(df["error_code"], errors="coerce").fillna(0).astype(int)
                    df["is_encrypted"] = df["action"].str.contains(r"encrypt", case=False, na=False)
                    # Add 'stage' column: 1 for attack behavior, 0 otherwise (regex)
                    df["stage"] = df["action"].str.contains(r"encrypt|attack", case=False, na=False).astype(int)
                    # Only keep expected columns + stage
                    df = df[expected_columns + ["stage"]]
                    all_dfs.append(df)
                    logger.info(f"Processed {file} with {len(df)} entries.")
                except Exception as e:
                    logger.warning(f"Failed to process {file}: {e}")
            if all_dfs:
                processed_df = pd.concat(all_dfs, ignore_index=True)
                log_entries = processed_df.to_dict(orient="records")

        if not log_entries:
            logger.error("No data processed. Training aborted.")
            return

        # Save consolidated data
        processed_df = pd.DataFrame(log_entries)
        processed_df.to_csv("data/processed_all.csv", index=False)
        logger.info(f"Saved processed data to data/processed_all.csv with {len(log_entries)} entries")

        # Train the model
        self.anomaly_engine.train(log_entries)

        
    def train_model(self, log_entries: List[Dict[str, Any]] = None) -> None:
        """Train the anomaly detection model with all CSV files from data/raw/."""
        import glob
        import re
        raw_dir = "data/raw/"
        expected_columns = [
            "timestamp", "ip_address", "action", "file_size", "access_count", "error_code", "is_encrypted"
        ]
        log_entries = log_entries if log_entries is not None else []


    def train_model(self, log_entries: List[Dict[str, Any]] = None) -> None:
        """Train the anomaly detection model with all CSV files from data/raw/."""
        import glob
        import re
        raw_dir = "data/raw/"
        expected_columns = [
            "timestamp", "ip_address", "action", "file_size", "access_count", "error_code", "is_encrypted"
        ]
        log_entries = log_entries if log_entries is not None else []

    def train_model(self, log_entries: List[Dict[str, Any]] = None) -> None:
        """Train the anomaly detection model with all CSV files from data/raw/."""




    def detect_anomalies(self) -> List[Dict[str, Any]]:
        """
        Loads processed data and runs anomaly detection on each entry.
        
        Returns:
            A list of dictionaries, where each dictionary is an anomaly.
        """
        anomalies = []
        log_source = self.config.log_source
        try:
            df = pd.read_csv(log_source)
            log_entries = df.to_dict(orient='records')
            logger.info(f"Detecting anomalies in {len(log_entries)} log entries...")
            for entry in log_entries:
                is_anomaly, score = self.anomaly_engine.predict(entry)
                if is_anomaly and score < self.config.anomaly_threshold:
                    entry['is_anomaly'] = True
                    entry['anomaly_score'] = score
                    anomalies.append(entry)
            logger.info(f"Found {len(anomalies)} anomalies.")
        except Exception as e:
            logger.error(f"An error occurred during anomaly detection: {e}")
        return anomalies
# Example usage and test function
if __name__ == "__main__":
    config = ConfigManager()
    detector = DetectorAgent(config)
    detector.train_model()
    # Temporary Gemini API workaround: skip detection step
    logger.info("Training complete. Skipping detection due to API issue.")