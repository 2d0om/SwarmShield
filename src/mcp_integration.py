"""
mcp_integration.py - MCP Client Integration for Ransomware SwarmShield AI

This module provides a production-grade MCP client for secure tool calls,
integrated with LangChain adapters.

Author: Adapted by Grok (xAI) from Claude Opus Guidance
Project: GITEX Global 2025 AI Startup Challenge - Track 2
Compliance: Secure Communication Standards
"""

import asyncio
from typing import List
import logging

# MCP components
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('mcp_client.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class MCPClient:
    """Manages MCP client session and tool integration."""
    
    def __init__(self):
        """Initialize MCP client."""
        self.tools: List = []
        self.session = None
        logger.info("MCP client initialized")
    
    async def connect(self) -> None:
        """Establish connection to MCP server."""
        try:
            server_params = StdioServerParameters(command="python", args=["src/mcp_server.py"])
            async with stdio_client(server_params) as (read, write):
                self.session = ClientSession(read, write)
                await self.session.initialize()
                self.tools = await load_mcp_tools(self.session)
                logger.info("MCP client connected and tools loaded")
        except Exception as e:
            logger.error(f"MCP connection failed: {str(e)}")
            raise
    
    async def disconnect(self) -> None:
        """Safely disconnect the session."""
        if self.session:
            await self.session.close()
            logger.info("MCP session closed")
    
    async def get_tools(self) -> List:
        """Retrieve available MCP tools."""
        if not self.tools:
            await self.connect()
        return self.tools

# Singleton instance for global access
mcp_client = MCPClient()

async def initialize_mcp_environment() -> None:
    """Initialize the MCP environment asynchronously."""
    global mcp_client
    await mcp_client.connect()
    logger.info("MCP environment initialized")

# Example usage
if __name__ == "__main__":
    asyncio.run(initialize_mcp_environment())
    tools = asyncio.run(mcp_client.get_tools())
    for tool in tools:
        print(f"Available tool: {tool.name}")
    asyncio.run(mcp_client.disconnect())