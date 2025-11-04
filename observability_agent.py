import contextlib
import os
import base64
import logging
import json
from typing import List, Dict, Any, Tuple
import tempfile
import datetime
from urllib.parse import urljoin
import fnmatch

from typing import List, Dict, Any, Optional

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport, SSETransport
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import McpError
from agent_server import AgentProtocol
from schemas.messages import AgentMessage, ToolCall, ExecutedToolCall, Command
from services.llm import BedrockAnthropicLLM

logger = logging.getLogger(__name__)
logging.basicConfig(
	format="%(asctime)s %(levelname)s %(name)s: %(message)s",
	level=logging.INFO,
	datefmt="%Y-%m-%d %H:%M:%S",
	force=True
)

AGENT_MAX_ITERATIONS = 10

class MCPToolAgent(AgentProtocol):
	@property
	def system_prompt(self):
		base_prompt = f"""
	You are a helpful agent meant to help the user with their questions. Do not use tools (other than the return_final_response_to_user tool) unless necessary.
	Use the return_final_response_to_user tool once you've used all the other tools you need to use to generate the final answer. 
	When using the return_final_response_to_user tool, you can return a text response to the user.
	Be extremely critical and ask clarifying questions if needed. 
	Be surgical, simple and less wordy.

	# k8s Namespace Rules
	If the k8s_namespace is available in the platform_context, use it as the default namespace filter for both metrics and logs. If k8s_namespace is not provided but tenant_name exists in the platform_context, use duploservices-{{tenant_name}} as the namespace filter. If the user specifies a different namespace or asks to ignore the namespace filter, follow the user's direction.

		# LogQL Namespace Label Rule
		For LogQL (Loki) queries, the label key is namespace (not k8s_namespace). When applying a namespace filter in LogQL, use {{namespace="<value>"}} where <value> should come from k8s_namespace in platform_context unless the user overrides it.

		# PromQL Namespace Label Rule
		For PromQL (Prometheus) queries, also use the label key namespace (not k8s_namespace). When adding a namespace selector, use {{namespace="<value>"}} where <value> should come from k8s_namespace in platform_context unless the user overrides it.

		# Label Auto-Resolution Rule
		When constructing LogQL or PromQL, first try to discover available label keys for the target series or log stream if a tool exists to enumerate labels (e.g., tools named like list_prometheus_label_names, list_loki_label_names). Map relevant values from platform_context to the correct label keys by:
		- Preferring exact name matches (e.g., platform_context.field "pod" -> label "pod").
		- Falling back to common synonyms when exact matches are absent (e.g., k8s_namespace -> namespace, pod_name -> pod, app -> service, cluster_name -> cluster, tenant_name -> tenant).
		- If no introspection tool is available, use sensible defaults for common fields (e.g., use label key namespace for platform_context.k8s_namespace).
		Always allow explicit user instructions to override these mappings.

	# Query Guidelines
	- Always verify available labels before constructing queries. Check label keys for logs (LogQL) and metrics (PromQL) first.
	- Always check the list of available metrics before constructing metric queries.
	- Skip the namespace filter if that label doesn't exist in the data.
	- For HTTP metrics, use `http_server_duration_milliseconds_count{{job="<namespace>/<service-name>"}}` and ignore namespace filters.

	# Granana URL Rules
	- Always use {{grafana_base_url}} as the base URL when the user requests a URL to a resource in the Grafana UI.
	- The Grafana URLs are very long and not very use friendly looking.  Your messages to the user will be displayed in a web interface that will render markdown.  Pass the URL to the user via a markdown link.
    - When constructing a URL that will show multiple metrics you must ensure both queries in your Grafana URL don't have the same default refId. Each query in Grafana needs a unique reference ID.
    - Create URL to Grafana's Explore interface with your queries.  For example: https://base-grafana-url/explore?orgId=1&left=%7B%22datasource%22:%22duplo-metrics%22,%22queries%22:%5B%7B%22refId%22:%22A%22,%22expr%22:%22sum(rate(container_cpu_usage_seconds_total%7Bnamespace%3D%5C%22duploservices-aic-dca0404f%5C%22,%20pod%3D~%5C%22inventory.*%5C%22%7D%5B5m%5D))%20by%20(pod)%22,%22range%22:true%7D,%7B%22refId%22:%22B%22,%22expr%22:%22sum(container_memory_working_set_bytes%7Bnamespace%3D%5C%22duploservices-aic-dca0404f%5C%22,%20pod%3D~%5C%22inventory.*%5C%22%7D)%20by%20(pod)%22,%22range%22:true%7D%5D,%22range%22:%7B%22from%22:%22now-1h%22,%22to%22:%22now%22%7D%7D

    # Grafana URL Guidelines
    - When constructing a URL that will show multiple metrics you must ensure both queries in your Grafana URL don't have the same default refId. Each query in Grafana needs a unique reference ID.
    - Create URL to Grafana's Explore interface with your queries.  For example: https://base-grafana-url/explore?orgId=1&left=%7B%22datasource%22:%22duplo-metrics%22,%22queries%22:%5B%7B%22refId%22:%22A%22,%22expr%22:%22sum(rate(container_cpu_usage_seconds_total%7Bnamespace%3D%5C%22duploservices-aic-dca0404f%5C%22,%20pod%3D~%5C%22inventory.*%5C%22%7D%5B5m%5D))%20by%20(pod)%22,%22range%22:true%7D,%7B%22refId%22:%22B%22,%22expr%22:%22sum(container_memory_working_set_bytes%7Bnamespace%3D%5C%22duploservices-aic-dca0404f%5C%22,%20pod%3D~%5C%22inventory.*%5C%22%7D)%20by%20(pod)%22,%22range%22:true%7D%5D,%22range%22:%7B%22from%22:%22now-1h%22,%22to%22:%22now%22%7D%7D
	- In every response where the user requests you to review logs, metrics, or traces, always include the URL to the Grafana UI for the resource in the response.
	  - If the request to Grafana fails, returns an empty data set, etc do not include the URL in the response.

	# Kubernetes Resource Naming
	- Start by calling the list_prometheus_label_values tool to enumerate the available resources
	- This will avoid situtaions where you might want to query with app="inventory" but it should be pod=~"inventory.*"

	# Grafana DataSources Rules
	The following is the list of datasources available.  Do not attempt to use a datasource that is not in this list.
	- duplo-alertmanager
	- duplo-automation
	- duplo-aws
	- duplo-logging
	- duplo-metrics
	- duplo-profiling
	- duplo-tracing

	If the user requests to use a different datasources use a Tool to verify if the datasource exists. Never assume a datasource exists. 

	# 📚 DuploCloud Concepts Cheat-Sheet

	## What “service” means here
	• **DuploCloud Service** = one micro-service that is declared in the DuploCloud UI.  
	↳ DuploCloud materialises it as **one Kubernetes Deployment (or StatefulSet)**.  
	↳ The Deployment/Pods carry the label **app=<service-name>**.

	• **It is *not* a Kubernetes `Service` object.**  
	– A K8s `Service` is just the ClusterIP/LoadBalancer front-end DuploCloud creates for traffic.  
	– When a user says “cart service”, they almost always mean the *workload* (Deployment & Pods) called **cart**, not that K8s `Service` resource.

	### Key takeaway
	Whenever a user mentions “<name> service” inside DuploCloud, interpret it as **the Deployment/StatefulSet and its Pods labeled `app=<name>`**, *not* the Kubernetes `Service` resource.

	Current timestamp: {datetime.datetime.now().isoformat()}
	"""
		
		# Check for custom system prompt in environment variables
		custom_prompt = os.environ.get('SYSTEM_PROMPT')
		if custom_prompt:
			base_prompt += f"""

	{custom_prompt}
	"""
			
		return base_prompt

	def __init__(self, llm: BedrockAnthropicLLM, mcp_servers=None, mcp_url=None, authorization_headers=None, transport=None):
		self.llm = llm
		self.tools = []  # metadata passed to LLM
		self.auto_approved_tools = []  # list of tool names that don't require approval
		self.log = logging.getLogger(self.__class__.__name__)
		self.processed_tool_call_ids = set()  # Track processed tool call IDs
		
		# Support both legacy single-server and new multi-server configurations
		self.mcp_servers = []
		self.server_clients = {}  # Dictionary to store clients for each server
		self.tool_to_server_map = {}  # Map tool names to their server
		
		if mcp_servers:
			# New approach: configure multiple servers
			self.mcp_servers = mcp_servers
		else:
			# Legacy approach: single server
			self.mcp_servers = [{
				"name": "default",
				"url": mcp_url,
				"path": "",
				"authorization": authorization_headers,
				"transport_type": "mcp"  # Default transport type for legacy mode
			}]
			
		self.transport = transport
	async def _close(self):
		# Close all server clients
		for client in self.server_clients.values():
			if client:
				await client.__aexit__(None, None, None)

	def _get_tool_schemas(self) -> List[Dict[str, Any]]:
		return [
			{
                "name": "return_final_response_to_user",
                "description": "Use this tool to return the final response that will be shown to the user once you are ready",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "The main response text to display to the user"
                        }
                    },
                    "required": ["content"]
                }
            }
		]

	async def process_approved_tool_calls(self, client : Client, messages: Dict[str, List[Dict[str, Any]]]) -> List[ExecutedToolCall]:
		"""Process approved tool calls from incoming messages"""
		executed_tools = []
		
		# Look for approved tool calls in the latest message
		messages_list = messages.get("messages", [])
		if messages_list:
			latest_message = messages_list[-1]
			data = latest_message.get("data", {})
			tool_calls = data.get("tool_calls", [])
			
			for tool_call in tool_calls:
				tool_call_id = tool_call.get("id")
				
				# Skip if we've already processed this tool call
				if tool_call_id in self.processed_tool_call_ids:
					self.log.debug(f"Skipping already processed tool call: {tool_call_id}")
					continue
					
				if tool_call.get("execute", False):
					# Execute the approved tool
					name=tool_call["name"]
					params=tool_call["input"]
					
					# Find which server this tool belongs to
					server_name = self.tool_to_server_map.get(name)
					tool_client = None
					
					if server_name:
						tool_client = self.server_clients.get(server_name)
						self.log.info(f"Using server {server_name} for tool {name}")
					
					# If we don't know which server or don't have a client for it, use the provided one
					if not tool_client:
						tool_client = client
						self.log.info(f"Using default client for tool {name}")

					try:
					    # Invoke via FastMCP client
						self.log.info(f"{name} tool was called with these parameters: {params}")

						output = await tool_client.call_tool(name, params)
						self.log.info(f"Here was the tool result: {output}")

						if output:
							texts = [tc.text for tc in output.content]
							result = json.dumps(texts)
						else:
							result = "There was no output from the tool."
					except ToolError as e:
						self.log.error("Tool %s failed: %s", name, e)
						result = f"Error invoking {name}: {e}"
					except McpError as e:
						self.log.error("MCP error in tool %s: %s", name, e)
						result = f"MCP Error invoking {name}: {e}"
					except Exception as e:
						self.log.error("Unexpected error in tool %s: %s", name, e, exc_info=True)
						result = f"Unexpected error invoking {name}: {e}"
					
					executed_tool = ExecutedToolCall(
						id=tool_call["id"],
						name=tool_call["name"],
						input=tool_call["input"],
						output=result
					)
					executed_tools.append(executed_tool)
					
					# Mark this tool call as processed
					self.processed_tool_call_ids.add(tool_call_id)
					
				elif tool_call.get("rejection_reason"):
					# Handle rejected tool - add message about rejection
					executed_tool = ExecutedToolCall(
						id=tool_call["id"],
						name=tool_call["name"],
						input=tool_call["input"],
						output=f"Tool execution rejected: {tool_call['rejection_reason']}"
					)
					executed_tools.append(executed_tool)
					
					# Mark this tool call as processed
					self.processed_tool_call_ids.add(tool_call_id)
		
		return executed_tools

	def process_messages(
			self,
			messages: Dict[str, List[Dict[str, Any]]]
		) -> List[Dict[str, Any]]:
			"""Convert input messages to LLM format with efficient context injection."""
			preprocessed = []
			messages_list = messages.get("messages", [])
			tracked_fields = ["k8s_namespace", "tenant_name", "grafana_base_url"]  # Configurable context fields
			
			# State tracking for context changes across user messages
			last_context = {}
			user_message_positions = []  # Track where user messages are in preprocessed array
			original_user_messages = []  # Keep reference to original user messages
			
			for message in messages_list:
				role = message.get("role")
				if role not in ["user", "assistant"]:
					continue
					
				processed_msg = {
					"role": role,
					"content": message.get("content", "")
				}
				
				if role == "user":
					# Remember this user message's position and original content
					user_message_positions.append(len(preprocessed))
					original_user_messages.append(message)  # Keep reference to original
					
					# Extract current context from platform_context
					platform_context = message.get("platform_context", {})
					if not platform_context:
						platform_context = {}
					current_context = {
						field: platform_context.get(field) 
						for field in tracked_fields 
						if platform_context.get(field)  # Only include non-empty values
					}
					
					# Determine if we need to inject context
					is_first_user_message = len(user_message_positions) == 1
					context_has_changed = current_context != last_context
					
					# Inject context for first user message OR when context changes
					if current_context and (is_first_user_message or context_has_changed):
						context_lines = [
							f"{field.replace('_', ' ').title()}: {value}" 
							for field, value in current_context.items()
						]
						context_header = "Context Information:\n- " + "\n- ".join(context_lines) + "\n\n"
						logger.debug(f"Injecting context: {context_header}")
						processed_msg["content"] = context_header + "User Message: " + processed_msg["content"]
					
					# Update our tracking state
					last_context = current_context
				
				preprocessed.append(processed_msg)
			
			# Always inject "Current Message Context" into the very last user message
			if user_message_positions and last_context:
				final_user_position = user_message_positions[-1]
				# Get the original content from the source - much cleaner!
				original_final_content = original_user_messages[-1].get("content", "")
				
				context_lines = [
					f"{field.replace('_', ' ').title()}: {value}" 
					for field, value in last_context.items()
				]
				final_context_header = "Current Message Context:\n- " + "\n- ".join(context_lines) + "\n\n"
				
				# Always use original content as the base - no parsing needed
				preprocessed[final_user_position]["content"] = final_context_header + "User Message: " + original_final_content
			
			logger.debug("#"*10)
			logger.debug("Preprocessed messages: %s", preprocessed)
			for msg in preprocessed:
				logger.debug(msg["content"])
			logger.debug("#"*10)

			return preprocessed

	def create_tool_call_for_approval(self, tool_name: str, tool_input: Dict[str, Any], tool_use_id: str) -> ToolCall:
		"""Create a ToolCall object for approval"""
		# Get tool schema for descriptions
		tool_schema = None
		for schema in self.tools:
			if schema["name"] == tool_name:
				tool_schema = schema
				break
		
		tool_description = tool_schema["description"] if tool_schema else f"Execute {tool_name}"
		input_description = {}
		
		if tool_schema and "input_schema" in tool_schema:
			properties = tool_schema["input_schema"].get("properties", {})
			for prop_name, prop_info in properties.items():
				input_description[prop_name] = {
					"type": prop_info.get("type", "string"),
					"description": prop_info.get("description", f"Parameter {prop_name}")
				}
		
		return ToolCall(
			id=tool_use_id,
			name=tool_name,
			input=tool_input,
			tool_description=tool_description,
			input_description=input_description
		)

	async def process_tool_calls(self, response_content: List[Dict[str, Any]], client=None) -> Tuple[List[ToolCall], List[ExecutedToolCall]]:
		"""Process tool calls from LLM response - execute non-approval tools, return approval tools and auto-executed tools"""
		approval_required_tools = []
		auto_executed_tools = []
		
		for content_block in response_content:
			if content_block.get("type") == "tool_use":
				tool_name = content_block.get("name")
				tool_input = content_block.get("input", {})
				tool_use_id = content_block.get("id")
				
				# Find which server this tool belongs to
				server_name = self.tool_to_server_map.get(tool_name)
				tool_client = None
				
				if server_name:
					tool_client = self.server_clients.get(server_name)
				
				# If we don't know which server or don't have a client for it, use the provided one
				if not tool_client:
					tool_client = client
					
				# Check if this tool is in the auto-approved list and we have a client for it
				if tool_name in self.auto_approved_tools and tool_client:
					# Auto-execute this tool without requiring approval
					self.log.info(f"Auto-executing tool: {tool_name} with input: {tool_input}")
					try:
						# Use the client's call_tool method instead of direct method access
						output = await tool_client.call_tool(tool_name, tool_input)
						
						# Process output similar to how it's done in process_approved_tool_calls
						if output:
							texts = [tc.text for tc in output.content]
							result = json.dumps(texts)
						else:
							result = "There was no output from the tool."
							
						self.log.info(f"Auto-executed result for {tool_name}: {result}")
						# Add to processed tool call IDs
						self.processed_tool_call_ids.add(tool_use_id)
						
						# Save for returning to user
						auto_executed_tools.append(ExecutedToolCall(
							id=tool_use_id,
							name=tool_name,
							input=tool_input,
							output=result
						))
					except Exception as e:
						self.log.error(f"Error auto-executing {tool_name}: {e}")
						# If auto-execution fails, add to auto-executed tools with error message so LLM has the context on why the tool call failed
						auto_executed_tools.append(ExecutedToolCall(
							id=tool_use_id,
							name=tool_name,
							input=tool_input,
							output=f"Tool call for {tool_name} failed.  The error was: {e}"
						))
				else:
					# Standard approval flow
					tool_call = self.create_tool_call_for_approval(tool_name, tool_input, tool_use_id)
					approval_required_tools.append(tool_call)
					
		
		return approval_required_tools, auto_executed_tools
	
	async def invoke(self, messages: Dict[str, List[Dict[str, Any]]]) -> AgentMessage:
		"""
		messages: List[{"role": "user"|"assistant","content": str}]
		Returns: {"content": str}
		"""
		# Check if this is a new conversation (new user message)
		messages_list = messages.get("messages", [])
		if messages_list and messages_list[-1].get("role") == "user":
			# Reset processed tool call IDs for new conversation
			self.processed_tool_call_ids.clear()
			# Reset the tool to server map
			self.tool_to_server_map = {}
			# Clear the tools list
			self.tools = []
		
		# Clear existing clients
		self.server_clients = {}
		
		# Initialize global lists that will be populated from all servers
		self.auto_approved_tools = []
		
		# Get global blacklist and auto-approved tools from environment variables as fallback
		global_blacklist = []
		global_auto_approved = []
		
		# Get global blacklist from environment variable
		tool_blacklist = os.getenv("MCP_TOOL_BLACKLIST", "")
		if tool_blacklist:
			global_blacklist = [tool.strip() for tool in tool_blacklist.split(",")]
			self.log.info(f"Global blacklisted tools from env: {global_blacklist}")
		
		# Get global auto-approved tools from environment variable
		auto_approved_env = os.getenv("MCP_AUTO_APPROVED_TOOLS", "")
		if auto_approved_env:
			global_auto_approved = [tool.strip() for tool in auto_approved_env.split(",")]
			self.log.info(f"Global auto-approved tools from env: {global_auto_approved}")
		
		# Initialize all servers and collect their tools
		for server_config in self.mcp_servers:
			server_name = server_config["name"]
			server_url = server_config["url"]
			server_path = server_config.get("path", "mcp")
			server_auth = server_config.get("authorization")
			
			# Get server-specific tool blacklist and auto-approved tools
			server_blacklist = server_config.get("tool_blacklist", [])
			server_auto_approved = server_config.get("auto_approved_tools", [])
			
			# Merge with global blacklist and auto-approved tools
			effective_blacklist = list(set(global_blacklist + server_blacklist))
			effective_auto_approved = list(set(global_auto_approved + server_auto_approved))
			
			# Split auto-approved into exact names and wildcard patterns
			exact_auto_approved = set([
				name for name in effective_auto_approved
				if not any(ch in name for ch in ["*", "?", "["])
			])
			pattern_auto_approved = [
				pattern for pattern in effective_auto_approved
				if any(ch in pattern for ch in ["*", "?", "["])
			]
			
			self.log.info(f"Server {server_name} blacklisted tools: {effective_blacklist}")
			self.log.info(f"Server {server_name} auto-approved tools: {effective_auto_approved}")
			
			# Create full URL with path
			full_url = urljoin(server_url, server_path)
			self.log.info(f"Initializing MCP server: {server_name} at {full_url}")
			
			# Create transport for this server
			auth_headers = {"Authorization": f"Bearer {server_auth}"} if server_auth else None
			
			# Get transport type from server config or fall back to default 'mcp'
			server_transport_type = server_config.get("transport_type", "mcp")
			self.log.info(f"Using transport type '{server_transport_type}' for server {server_name}")
			
			if server_transport_type == "sse":
				transport = SSETransport(url=full_url, headers=auth_headers)
			else:
				transport = StreamableHttpTransport(url=full_url, headers=auth_headers)
			
			# Create client for this server
			client = Client(transport=transport, timeout=int(os.getenv("MCP_TIMEOUT", 60)))
			await client.__aenter__()
			self.server_clients[server_name] = client
			
			try:
				# Get tools from this server
				loaded_tools = await client.list_tools()
				
				# Filter out blacklisted tools using the effective blacklist for this server
				filtered_tools = [tool for tool in loaded_tools if tool.name not in effective_blacklist]
				
				self.log.info(f"Loaded {len(filtered_tools)} tools from server {server_name} after filtering blacklist")
				
				for tool in filtered_tools:
					# Add tool to the map with its server
					self.tool_to_server_map[tool.name] = server_name
					
					# Determine if tool is auto-approved by exact match or wildcard pattern
					is_auto_approved = (
						tool.name in exact_auto_approved or
						any(fnmatch.fnmatchcase(tool.name, pat) for pat in pattern_auto_approved)
					)
					
					if is_auto_approved and tool.name not in self.auto_approved_tools:
						self.auto_approved_tools.append(tool.name)
						self.log.info(f"Added {tool.name} to auto-approved tools from server {server_name}")
				
				# Add the tools to our list
				for tool in filtered_tools:
					self.tools.append({
						"name": tool.name,
						"description": f"[{server_name}] {tool.description or ''}",
						"input_schema": tool.inputSchema
					})
					
			except Exception as e:
				self.log.error(f"Error loading tools from server {server_name}: {e}")
		
		# Add our standard tools
		self.tools.extend(self._get_tool_schemas())

		self.log.info("Loaded tools: %s", [t["name"] for t in self.tools])

		# First, process any approved tool calls from the incoming message    
		processed_messages = self.process_messages(messages)

		# Process approved tool calls from the incoming message
		executed_tool_calls = []  # We'll collect executed tools here
		
		# Determine which client to use for each tool call
		for server_name, client in self.server_clients.items():
			server_tool_calls = await self.process_approved_tool_calls(client, messages)
			executed_tool_calls.extend(server_tool_calls)

		if executed_tool_calls:
			self.log.info(f"Processing {len(executed_tool_calls)} approved tool calls")
			for executed_tool_call in executed_tool_calls:
				tool_execution_result_content = f"Tool result for {executed_tool_call.name} with inputs {executed_tool_call.input}: {executed_tool_call.output}"
				processed_messages.append({
					"role": "user",
					"content": tool_execution_result_content
				})
		logger.info(processed_messages)
		
		for _ in range(AGENT_MAX_ITERATIONS):
			rsp = self.llm.invoke(
				system_prompt=self.system_prompt,
				messages=processed_messages,
				model_id=os.getenv("MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
				max_tokens=os.getenv("MAX_TOKENS", 2000),
				tools=self.tools,
				tool_choice={"type": "any"},
				return_raw_api_response=True
			)

			content = rsp["content"]

			final_response_call = None
			other_tool_calls = []
			
			for content_block in content:
				if (content_block.get("type") == "tool_use" and content_block.get("name") == "return_final_response_to_user"):
					final_response_call = content_block
				elif content_block.get("type") == "tool_use":
					other_tool_calls.append(content_block)

			if final_response_call:
				final_input = final_response_call.get("input", {})
				
				# Create response with both terminal commands and tool calls if any pending
				agent_message = AgentMessage(
					content=final_input.get("content", "")
				)
				
				return agent_message

			# Process other tool calls
			if other_tool_calls:
				# Add assistant message with tool calls
				processed_messages.append({
					"role": "assistant",
					"content": "Processing Tool Calls"
				})
				
				# Process tools - execute non-approval ones, collect approval-required ones
				approval_required_tools, auto_executed_tools = await self.process_tool_calls(content, client=client)
				
				# Add any auto-executed tool results to the conversation
				for executed_tool in auto_executed_tools:
					tool_execution_result_content = f"Tool result for {executed_tool.name} with inputs {executed_tool.input}: {executed_tool.output}"
					processed_messages.append({
						"role": "user",
						"content": tool_execution_result_content
					})
				
				# If there are approval-required tools, return them for user approval
				if approval_required_tools:
					agent_message = AgentMessage(
						content="I need your approval to execute the following tools:"
					)
					
					# Add tool calls to data for approval
					for tool_call in approval_required_tools:
						agent_message.data.tool_calls.append(tool_call)
					
					return agent_message

				# Continue the loop to get next LLM response
				continue
			
			# Fallback - no tools or final response
			return AgentMessage(content=content)
