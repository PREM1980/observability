"""
Run with:   python main.py
Or `uvicorn main:app --port 8000` if you prefer the CLI.
"""

from agent_server import create_chat_app
from services.llm import BedrockAnthropicLLM
from observability_agent import MCPToolAgent
from urllib.parse import urljoin
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport, SSETransport
import dotenv
import uvicorn
import os
import yaml
import logging

# Set up logging
logging.basicConfig(level=os.getenv('LOG_LEVEL', 'INFO'))
logger = logging.getLogger(__name__)

# Load environment variables from .env file and override existing ones
dotenv.load_dotenv(override=True)

# Path to the YAML config file, defaults to /config.yaml
CONFIG_FILE_PATH = os.getenv("MCP_CONFIG_FILE", "/config/config")

# Load configuration from YAML file
def load_mcp_server_configs():
    try:
        with open(CONFIG_FILE_PATH, 'r') as file:
            config = yaml.safe_load(file)
            return config
    except FileNotFoundError:
        print(f"Warning: Config file {CONFIG_FILE_PATH} not found. Falling back to environment variables.")
        return None
    except yaml.YAMLError as e:
        print(f"Error parsing YAML configuration: {e}")
        return None

# Fallback to environment variables if config file is not available
AUTHORIZATION_TOKEN = os.getenv("AUTHORIZATION_TOKEN")


region_name = os.getenv("AWS_REGION", "us-east-1")
llm = BedrockAnthropicLLM(region_name=region_name)

# Load MCP server configurations from YAML or fallback to environment variables
mcp_servers = []
config = load_mcp_server_configs()

if config:
    # Process each server configuration from YAML
    for server_name, server_config in config.items():
        server = {
            "name": server_name,
            "url": server_config.get("url"),
            "path": server_config.get("path", "mcp"),
            "authorization": server_config.get("authorization"),
            "transport_type": server_config.get("transport_type", "mcp"),
            "tool_blacklist": server_config.get("tool_blacklist", []),
            "auto_approved_tools": server_config.get("auto_approved_tools", [])
        }
        mcp_servers.append(server)
else:
    # Fallback to environment variables for a single server
    MCP_SERVER_ENDPOINT = os.getenv("MCP_SERVER_ENDPOINT")
    if not MCP_SERVER_ENDPOINT:
        raise ValueError("No MCP servers configured. Either set MCP_SERVER_ENDPOINT environment variable or provide a valid config file.")
    
    mcp_endpoint = os.getenv("MCP_ENDPOINT", "mcp/")
    mcp_url = urljoin(MCP_SERVER_ENDPOINT, mcp_endpoint)
    
    # Get tool blacklist and auto-approved tools from environment variables
    tool_blacklist = os.getenv("MCP_TOOL_BLACKLIST", "")
    blacklisted_tools = [tool.strip() for tool in tool_blacklist.split(",")] if tool_blacklist else []
    
    auto_approved_tools = []
    auto_approved_env = os.getenv("MCP_AUTO_APPROVED_TOOLS", "")
    if auto_approved_env:
        auto_approved_tools = [tool.strip() for tool in auto_approved_env.split(",")]
    
    mcp_servers.append({
        "name": "default",
        "url": MCP_SERVER_ENDPOINT,
        "path": mcp_endpoint,
        "authorization": AUTHORIZATION_TOKEN,
        "transport_type": os.getenv("MCP_TRANSPORT", "mcp").lower(),
        "tool_blacklist": blacklisted_tools,
        "auto_approved_tools": auto_approved_tools
    })

# Log server configuration details
logger.info(f"Loaded {len(mcp_servers)} MCP server configurations")

for i, server in enumerate(mcp_servers, 1):
    logger.info(f"Server {i}: {server['name']}")
    logger.info(f"  URL: {server['url']}")
    logger.info(f"  Path: {server['path']}")
    logger.info(f"  Transport Type: {server['transport_type']}")
    logger.info(f"  Blacklisted Tools: {server['tool_blacklist']}")
    logger.info(f"  Auto-approved Tools: {server['auto_approved_tools']}")

# Create LLM instance
llm = BedrockAnthropicLLM(
    region_name=os.getenv("AWS_REGION", "us-east-1")
)

# Create agent instance
agent = MCPToolAgent(
    llm=llm,
    mcp_servers=mcp_servers
)

app = create_chat_app(agent)
port = os.getenv("PORT", 8000)
reload = os.getenv("RELOAD", False)
workers = int(os.getenv("WORKERS", 2))
log_level = os.getenv("LOG_LEVEL", "info").lower()

if __name__ == "__main__":
        
    # For reload to work, we need to use an import string instead of the app object
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(port),
        reload=reload,
        workers=workers,
        log_level=log_level
    )
