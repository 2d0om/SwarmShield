"""
Responder Agent for Proactive Ransomware and Multi-Vector Threat Mitigation
GITEX Global 2025 AI Startup Challenge - Track 2: AI Powered SIEM Analyst

This module implements an automated response agent that prioritizes threats
and recommends actions using machine learning (Decision Tree) and LangChain
with Google Gemini for intelligent decision-making.

Author: UAE Student Team
Date: 2025
Dependencies: langchain, tensorflow==2.13.0, langchain_google_genai, 
              langchain_mcp_adapters, pandas, scikit-learn, python-dotenv
"""

import os
import json
import logging
import asyncio
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
from dotenv import load_dotenv

# LangChain imports
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# TODO: Integrate boto3 for AWS CloudTrail automated response
# import boto3
# ec2_client = boto3.client('ec2', region_name='us-east-1')
# iam_client = boto3.client('iam', region_name='us-east-1')
# def quarantine_instance(instance_id: str):
#     """Isolate EC2 instance by modifying security groups"""
#     response = ec2_client.modify_instance_attribute(
#         InstanceId=instance_id,
#         Groups=['sg-quarantine']
#     )
#     return response


class MCPActionValidatorClient:
    """
    Mock MCP (Model Context Protocol) client for action validation.
    TODO: Replace with actual src/mcp_integration.py implementation
    """
    
    async def validate_action(self, action: str, threat_type: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate proposed response action against threat intelligence.
        
        Args:
            action: Proposed action (quarantine, monitor, block, alert)
            threat_type: Type of threat (ransomware, apt, dos, insider)
            context: Additional context (IP, probability, stages)
            
        Returns:
            Validation result with recommendations
        """
        # Mock implementation - simulates MCP validation
        await asyncio.sleep(0.1)
        
        validation_rules = {
            "ransomware": {
                "quarantine": {"approved": True, "reason": "Immediate isolation required"},
                "monitor": {"approved": False, "reason": "Insufficient for active ransomware"}
            },
            "apt": {
                "quarantine": {"approved": True, "reason": "Prevent lateral movement"},
                "monitor": {"approved": True, "reason": "Long-term APT surveillance"}
            },
            "dos": {
                "block": {"approved": True, "reason": "Rate limiting required"},
                "monitor": {"approved": True, "reason": "Track traffic patterns"}
            },
            "insider": {
                "quarantine": {"approved": True, "reason": "Revoke access immediately"},
                "monitor": {"approved": True, "reason": "Gather evidence"}
            }
        }
        
        threat_rules = validation_rules.get(threat_type, {})
        action_validation = threat_rules.get(action, {"approved": True, "reason": "Default approved"})
        
        return {
            "action": action,
            "threat_type": threat_type,
            "approved": action_validation["approved"],
            "reason": action_validation["reason"],
            "confidence": context.get("probability", 0.5)
        }


class ResponderAgent:
    """
    Responder Agent for automated threat response and prioritization.
    Uses Decision Tree classification and LangChain for intelligent action selection.
    """
    
    # Action mapping
    ACTIONS = ["quarantine", "monitor", "block", "alert"]
    PRIORITIES = ["HIGH", "MEDIUM", "LOW"]
    
    # Risk thresholds
    HIGH_RISK_THRESHOLD = 0.7
    MEDIUM_RISK_THRESHOLD = 0.4
    
    def __init__(self):
        """Initialize the Responder Agent."""
        load_dotenv()
        self.data_path = Path("data/processed_all.csv")
        self.alerts_path = Path("output/alerts.json")
        self.model_path = Path("output/models/responder_model.pkl")

        self.mcp_client = MCPActionValidatorClient()
        
        # Load data
        self.data = self._load_data()
        
        # Initialize encoders
        self.threat_encoder = LabelEncoder()
        self.action_encoder = LabelEncoder()
        self.priority_encoder = LabelEncoder()
        
        # Fit encoders
        self.threat_encoder.fit(["ransomware", "apt", "dos", "insider"])
        self.action_encoder.fit(self.ACTIONS)
        self.priority_encoder.fit(self.PRIORITIES)
        
        # Initialize Decision Tree model
        self.model = DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            random_state=42
        )
        
        # Load or train model
        self._load_or_train_model()
        
        # Initialize LangChain with Gemini (quota-optimized)
        try:
            gemini_api_key = os.getenv("GEMINI_API_KEY", "")
            if gemini_api_key and gemini_api_key != "[YOUR_GEMINI_API_KEY]":
                self.llm = ChatGoogleGenerativeAI(
                    model="gemini-1.0-pro",
                    google_api_key=gemini_api_key,
                    temperature=0.1,
                    max_output_tokens=256,
                    max_retries=2
                )
            else:
                logger.warning("Gemini API key not configured, running in offline mode")
                self.llm = None
        except Exception as e:
            logger.error(f"Failed to initialize Gemini: {e}")
            self.llm = None
        
        # Create tools for the agent
        self.tools = self._create_tools()
        
        # Create ReAct agent
        self.agent_executor = self._create_agent()
        
        logger.info("ResponderAgent initialized successfully")
        
    def _load_data(self) -> pd.DataFrame:
        """Load processed dataset"""
        try:
            if self.data_path.exists():
                data = pd.read_csv(self.data_path)
                logger.info(f"Loaded {len(data)} records from {self.data_path}")
                return data
            else:
                logger.warning(f"Data file not found: {self.data_path}")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return pd.DataFrame()
    
    def _generate_training_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate synthetic training data for Decision Tree classifier.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Training dataframe
        """
        np.random.seed(42)
        
        threat_types = ["ransomware", "apt", "dos", "insider"]
        
        data = []
        for _ in range(n_samples):
            threat_type = np.random.choice(threat_types)
            probability = np.random.uniform(0.1, 1.0)
            stages_count = np.random.randint(1, 7)
            
            # Rule-based action assignment for training
            if threat_type == "ransomware" and probability > 0.6:
                action = "quarantine"
                priority = "HIGH"
            elif threat_type == "apt" and probability > 0.7:
                action = "quarantine"
                priority = "HIGH"
            elif threat_type == "dos" and probability > 0.5:
                action = "block"
                priority = "HIGH" if probability > 0.7 else "MEDIUM"
            elif threat_type == "insider" and probability > 0.6:
                action = "quarantine"
                priority = "HIGH"
            elif probability > 0.4:
                action = "monitor"
                priority = "MEDIUM"
            else:
                action = "alert"
                priority = "LOW"
            
            data.append({
                "threat_type": threat_type,
                "probability": probability,
                "stages_count": stages_count,
                "action": action,
                "priority": priority
            })
        
        df = pd.DataFrame(data)
        logger.info(f"Generated {len(df)} synthetic training samples")
        return df
    
    def train_model(self, save: bool = True) -> Dict[str, Any]:
        """
        Train Decision Tree classifier on synthetic data.
        
        Args:
            save: Whether to save the trained model
            
        Returns:
            Training metrics
        """
        logger.info("Training Decision Tree classifier...")
        
        # Generate training data
        train_data = self._generate_training_data(n_samples=1000)
        
        # Prepare features
        X = pd.DataFrame({
            "threat_type_encoded": self.threat_encoder.transform(train_data["threat_type"]),
            "probability": train_data["probability"],
            "stages_count": train_data["stages_count"]
        })
        
        y_action = self.action_encoder.transform(train_data["action"])
        y_priority = self.priority_encoder.transform(train_data["priority"])
        
        # Split data
        X_train, X_test, y_action_train, y_action_test, y_priority_train, y_priority_test = train_test_split(
            X, y_action, y_priority, test_size=0.2, random_state=42
        )
        
        # Train action classifier
        self.model.fit(X_train, y_action_train)
        
        # Evaluate
        y_action_pred = self.model.predict(X_test)
        action_accuracy = accuracy_score(y_action_test, y_action_pred)
        
        logger.info(f"Action classification accuracy: {action_accuracy:.4f}")
        logger.info("\nClassification Report:")
        logger.info(classification_report(
            y_action_test, 
            y_action_pred, 
            target_names=self.action_encoder.classes_
        ))
        
        # Save model
        if save:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({
                "model": self.model,
                "threat_encoder": self.threat_encoder,
                "action_encoder": self.action_encoder,
                "priority_encoder": self.priority_encoder
            }, self.model_path)
            logger.info(f"Model saved to {self.model_path}")
        
        return {
            "action_accuracy": action_accuracy,
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        }
    
    def _load_or_train_model(self):
        """Load existing model or train new one"""
        if self.model_path.exists():
            try:
                saved_data = joblib.load(self.model_path)
                self.model = saved_data["model"]
                self.threat_encoder = saved_data["threat_encoder"]
                self.action_encoder = saved_data["action_encoder"]
                self.priority_encoder = saved_data["priority_encoder"]
                logger.info(f"Model loaded from {self.model_path}")
            except Exception as e:
                logger.error(f"Error loading model: {e}")
                self.train_model(save=True)
        else:
            logger.info("No existing model found, training new model...")
            self.train_model(save=True)
    
    def _create_tools(self) -> List[Tool]:
        """Create tools for LangChain ReAct agent"""
        
        def get_action_recommendation(alert_json: str) -> str:
            """Get ML-based action recommendation for threat"""
            try:
                alert = json.loads(alert_json)
                threat_type = alert.get("threat_type", "ransomware")
                probability = float(alert.get("probability", 0.5))
                stages = alert.get("stages", [])
                stages_count = len(stages)
                
                # Prepare features
                X = pd.DataFrame({
                    "threat_type_encoded": [self.threat_encoder.transform([threat_type])[0]],
                    "probability": [probability],
                    "stages_count": [stages_count]
                })
                
                # Predict action
                action_encoded = self.model.predict(X)[0]
                action = self.action_encoder.inverse_transform([action_encoded])[0]
                
                return json.dumps({
                    "recommended_action": action,
                    "threat_type": threat_type,
                    "probability": probability
                })
            except Exception as e:
                logger.error(f"Error in action recommendation: {e}")
                return json.dumps({"recommended_action": "monitor", "error": str(e)})
        
        def calculate_priority(probability: str) -> str:
            """Calculate threat priority based on probability"""
            try:
                prob = float(probability)
                if prob >= self.HIGH_RISK_THRESHOLD:
                    priority = "HIGH"
                elif prob >= self.MEDIUM_RISK_THRESHOLD:
                    priority = "MEDIUM"
                else:
                    priority = "LOW"
                
                return json.dumps({"priority": priority, "probability": prob})
            except Exception as e:
                logger.error(f"Error calculating priority: {e}")
                return json.dumps({"priority": "MEDIUM", "error": str(e)})
        
        def get_ip_from_data(threat_type: str) -> str:
            """Retrieve IP address from dataset based on threat type"""
            try:
                if not self.data.empty and "ip_address" in self.data.columns:
                    sample = self.data.sample(n=1)
                    ip_address = sample["ip_address"].values[0] if "ip_address" in sample.columns else "192.168.1.100"
                else:
                    ip_address = "192.168.1.100"
                return json.dumps({"ip_address": str(ip_address), "threat_type": threat_type})
            except Exception as e:
                logger.error(f"Error retrieving IP: {e}")
                return json.dumps({"ip_address": "192.168.1.100", "error": str(e)})
        
        return [
            Tool(
                name="GetActionRecommendation",
                func=get_action_recommendation,
                description="Get ML-based action recommendation for a threat. Input: JSON string with threat_type, probability, stages."
            ),
            Tool(
                name="CalculatePriority",
                func=calculate_priority,
                description="Calculate threat priority based on probability. Input: probability string."
            ),
            Tool(
                name="GetIPAddress",
                func=get_ip_from_data,
                description="Retrieve IP address from dataset based on threat type. Input: threat_type string."
            )
        ]
    
    def _create_agent(self) -> AgentExecutor:
        """Create LangChain ReAct agent with Gemini for response decision-making"""
        template = """You are a cybersecurity response AI. Analyze the threat and recommend actions. Be concise.

Tools available:
{tools}

Tool Names: {tool_names}

Input: {input}

Thought: {agent_scratchpad}

Respond with: Thought/Action/Action Input or Final Answer. Max 2 iterations."""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["input", "agent_scratchpad", "tools", "tool_names"]
        )
        
        agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            max_iterations=2,
            handle_parsing_errors=True
        )
        
        return agent_executor
    
    async def respond(self, alert_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate and validate response based on alert data.
        
        Args:
            alert_data: Alert dictionary from simulator
            
        Returns:
            Response dictionary with action, priority, and IP address
        """
        try:
            # Load current alert
            with open(self.alerts_path, "r") as f:
                current_alert = json.load(f)
            
            # Prepare input for agent
            input_data = {**current_alert, **alert_data}
            agent_input = json.dumps(input_data)
            
            # Get recommendations
            response = self.agent_executor.invoke({"input": agent_input})
            action_response = json.loads(response["output"])
            priority_response = json.loads(self.agent_executor.invoke({"input": f"CalculatePriority {input_data['probability']}"})["output"])
            ip_response = json.loads(self.agent_executor.invoke({"input": f"GetIPAddress {input_data['threat_type']}"})["output"])
            
            # Validate action with MCP
            validation = await self.mcp_client.validate_action(
                action_response["recommended_action"],
                input_data["threat_type"],
                {"probability": input_data["probability"], "stages": input_data["stages"]}
            )
            
            # Finalize response
            final_action = action_response["recommended_action"] if validation["approved"] else "monitor"
            final_priority = priority_response["priority"]
            ip_address = ip_response["ip_address"]
            
            response_data = {
                **input_data,
                "action": final_action,
                "priority": final_priority,
                "ip_address": ip_address,
                "validation_reason": validation["reason"],
                "confidence": validation["confidence"]
            }
            
            # Save to alerts.json
            with open(self.alerts_path, "w") as f:
                json.dump(response_data, f)
            logger.info(f"Response saved to {self.alerts_path}: {json.dumps(response_data)}")
            
            return response_data
        
        except Exception as e:
            logger.error(f"Error in response generation: {e}")
            fallback_response = {
                **alert_data,
                "action": "monitor",
                "priority": "MEDIUM",
                "ip_address": "192.168.1.100",
                "validation_reason": "Fallback due to error",
                "confidence": 0.5
            }
            with open(self.alerts_path, "w") as f:
                json.dump(fallback_response, f)
            return fallback_response

if __name__ == "__main__":
    # Test the responder
    responder = ResponderAgent()
    test_alert = {"stages": ["encryption"], "probability": 0.8, "threat_type": "ransomware"}
    result = asyncio.run(responder.respond(test_alert))
    print(f"Response Result: {result}")

# Pytest stub
def test_responder():
    """Test basic functionality of ResponderAgent"""
    responder = ResponderAgent()
    alert = {"stages": ["encryption"], "probability": 0.8, "threat_type": "ransomware"}
    result = asyncio.run(responder.respond(alert))
    assert "action" in result and "priority" in result and "ip_address" in result
    assert result["action"] in ["quarantine", "monitor", "block", "alert"]
    assert result["priority"] in ["HIGH", "MEDIUM", "LOW"]