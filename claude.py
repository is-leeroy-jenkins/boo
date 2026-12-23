'''
	******************************************************************************************
	    Assembly:                Boo
	    Filename:                claude.py
	    Author:                  Terry D. Eppler
	    Created:                 12-20-2026

	    Last Modified By:        Terry D. Eppler
	    Last Modified On:        12-22-2026
	******************************************************************************************
	<copyright file="claude.py" company="Terry D. Eppler">

	           Boo is a df analysis tool integrating various Generative GPT, GptText-Processing,
	           and
	           Machine-Learning algorithms for federal analysts.
	           Copyright ©  2022  Terry Eppler

	   Permission is hereby granted, free of charge, to any person obtaining a copy
	   of this software and associated documentation files (the “Software”),
	   to deal in the Software without restriction,
	   including without limitation the rights to use,
	   copy, modify, merge, publish, distribute, sublicense,
	   and/or sell copies of the Software,
	   and to permit persons to whom the Software is furnished to do so,
	   subject to the following conditions:

	   The above copyright notice and this permission notice shall be included in all
	   copies or substantial portions of the Software.

	   THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
	   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
	   FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
	   IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
	   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
	   ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
	   DEALINGS IN THE SOFTWARE.

	   You can contact me at:  terryeppler@gmail.com or eppler.terry@epa.gov

	</copyright>
	<summary>
	  Claude text, media and document services for Boo.
	</summary>
	******************************************************************************************
'''
from __future__ import annotations
import base64
import mimetypes
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from anthropic import Anthropic
from boogr import Error, Logger
import config as cfg

def throw_if( name: str, value: object ) -> None:
	"""Throw if.

	Purpose:
	    Validates that a required argument contains a usable value so failures occur before provider, filesystem, or parsing work begins.

	Args:
	    name (str): Argument name included in validation error messages.
	    value (object): Candidate value to validate or normalize.

	Returns:
	    None: This method updates instance state or validates input and does not return a value.

	Raises:
	    ValueError: Raised when the method cannot satisfy its documented value requirement.
	"""
	if value is None:
		raise ValueError( f'Argument "{name}" cannot be empty!' )
	
	if isinstance( value, str ) and (not value.strip( )):
		raise ValueError( f'Argument "{name}" cannot be empty!' )
	
	if isinstance( value, (list, tuple, dict, set) ) and len( value ) == 0:
		raise ValueError( f'Argument "{name}" cannot be empty!' )

class Claude( ):
	"""Initialize the Anthropic SDK from Boo configuration.

	Purpose:
		Store provider credentials and model state shared by the specialized wrappers.

	Attributes:
		api_key (Optional[ str ]): Provider credential from config.py.
		client (Optional[ Anthropic ]): SDK client initialized on the first provider operation.
		model (Optional[ str ]): Current model identifier.
	"""

	api_key: Optional[ str ]
	client: Optional[ Anthropic ]
	model: Optional[ str ]

	def __init__( self ) -> None:
		"""Initialize provider state.

		Purpose:
			Read the API key from config.py and defer SDK client creation until the first provider operation.

		Returns:
			None.
		"""
		self.api_key = cfg.ANTHROPIC_API_KEY
		self.client = None
		self.model = None

	def get_client( self ) -> Anthropic:
		"""Return the configured SDK client.

		Purpose:
			Report missing configuration only when a provider operation requires it.

		Returns:
			Anthropic: The configured SDK client.

		Raises:
			Error: The provider API key is missing.
		"""
		try:
			if self.client is None:
				throw_if( 'ANTHROPIC_API_KEY', self.api_key )
				self.client = Anthropic( api_key=self.api_key )
			return self.client
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Claude'
			exception.method = 'get_client( self ) -> Anthropic'
			Logger( ).write( exception )
			raise exception from e

class Chat( Claude ):
	"""Generate text and retain structured provider results.

	Purpose:
		Build streaming and synchronous chat requests and expose text, tool calls and usage.

	Attributes:
		request (Optional[ Dict[ str, Any ] ]): Current SDK arguments, excluding credentials.
		response (Optional[ Dict[ str, Any ] ]): Last completed response or latest streamed event.
		output_text (Optional[ str ]): Generated text excluding reasoning blocks.
		usage (Optional[ Dict[ str, Any ] ]): Provider token counts.
		tool_calls (Optional[ List[ Dict[ str, Any ] ] ]): Client tool calls requiring a result.
		prompt (Optional[ str | List[ Dict[ str, Any ] ] ]): Latest user text or native content blocks.
		instruct (Optional[ str ]): System instructions.
		history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages including tool results.
		tools (Optional[ List[ str | Dict[ str, Any ] ] ]): Native tool definitions.
		format (Optional[ Dict[ str, Any ] ]): Output JSON schema.
		reasoning (Optional[ str ]): Requested thinking mode or effort.
		max_tokens (Optional[ int ]): Maximum output length.
		cache (Optional[ bool ]): Use ephemeral prompt caching.
		tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy.
		stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation.
		cache_ttl (Optional[ str ]): Cache lifetime of 5m or 1h, empty for the provider default.
		thinking_display (Optional[ str ]): Adaptive thinking display, summarized or omitted when specified.
		container (Optional[ str | Dict[ str, Any ] ]): Execution container ID or container settings with skills.
		mcp_servers (Optional[ List[ Dict[ str, Any ] ] ]): Remote MCP server definitions paired with mcp_toolset tools.
		token_model (Optional[ str ]): Model for the independent token-count request.
		token_prompt (Optional[ str | List[ Dict[ str, Any ] ] ]): Input to count.
		token_instruct (Optional[ str ]): System instructions for token counting.
		token_request (Optional[ Dict[ str, Any ] ]): Token count request arguments.
		stream (bool): Whether the most recent generation used streaming.
	"""
	
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]
	output_text: Optional[ str ]
	usage: Optional[ Dict[ str, Any ] ]
	tool_calls: Optional[ List[ Dict[ str, Any ] ] ]
	prompt: Optional[ str | List[ Dict[ str, Any ] ] ]
	instruct: Optional[ str ]
	history: Optional[ List[ Dict[ str, Any ] ] ]
	tools: Optional[ List[ str | Dict[ str, Any ] ] ]
	format: Optional[ Dict[ str, Any ] ]
	reasoning: Optional[ str ]
	max_tokens: Optional[ int ]
	cache: Optional[ bool ]
	tool_choice: Optional[ str | Dict[ str, Any ] ]
	stop_sequences: Optional[ List[ str ] ]
	cache_ttl: Optional[ str ]
	thinking_display: Optional[ str ]
	container: Optional[ str | Dict[ str, Any ] ]
	mcp_servers: Optional[ List[ Dict[ str, Any ] ] ]

	token_model: Optional[ str ]
	token_prompt: Optional[ str | List[ Dict[ str, Any ] ] ]
	token_instruct: Optional[ str ]
	token_request: Optional[ Dict[ str, Any ] ]
	stream: Optional[ bool ]

	def __init__( self, model: str = 'claude-sonnet-5-6' ) -> None:
		"""Initialize provider state.

		Purpose:
			Initialize the conversation, request options and response fields for the first turn.

		Args:
			model (str): Default provider model identifier.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.model = model
		self.request = { }
		self.response = { }
		self.output_text = ''
		self.usage = { }
		self.tool_calls = [ ]
		self.prompt = None
		self.instruct = ''
		self.history = [ ]
		self.tools = [ ]
		self.format = None
		self.reasoning = ''
		self.max_tokens = 4096
		self.cache = False
		self.tool_choice = None
		self.stop_sequences = None
		self.cache_ttl = ''
		self.thinking_display = ''
		self.container = None
		self.mcp_servers = None
		self.token_model = None
		self.token_prompt = None
		self.token_instruct = ''
		self.token_request = { }
		self.stream = False

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return [ 'claude-sonnet-5-6', 'claude-opus-5-6', 'claude-haiku-5-5', 'claude-fable-5-2' ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Return supported reasoning options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported reasoning options.
		"""
		return [ 'none', 'adaptive', 'low', 'medium', 'high', 'xhigh', 'max' ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Return supported tool options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported tool options.
		"""
		return [ 'custom', 'web_search', 'web_fetch', 'code_execution', 'computer', 'browser', 'memory',
			'bash', 'text_editor', 'tool_search_tool_regex', 'tool_search_tool_bm25', 'mcp_toolset' ]

	@property
	def choice_options( self ) -> List[ str ]:
		"""Return tool selection modes.

		Purpose:
			Expose supported choices for chat requests.

		Returns:
			List[ str ]: Native tool selection modes.
		"""
		return [ 'auto', 'any', 'tool', 'none' ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Return supported format options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported format options.
		"""
		return [ 'text', 'json_schema' ]

	@property
	def instructions( self ) -> str:
		"""Return current system instructions.

		Purpose:
			Expose the Boo provider instruction member without duplicating state.

		Returns:
			str: Current system instructions.
		"""
		return self.instruct

	@property
	def context( self ) -> List[ Dict[ str, Any ] ]:
		"""Return current conversation history.

		Purpose:
			Expose the Boo context member without duplicating history.

		Returns:
			List[ Dict[ str, Any ] ]: Current provider messages.
		"""
		return self.history

	def build_input( self ) -> List[ Dict[ str, Any ] ]:
		"""Return conversation messages.

		Purpose:
			Preserve history and append the current prompt without mutating caller data.

		Returns:
			List[ Dict[ str, Any ] ]: Conversation messages.
		"""
		return self.history + [ { 'role': 'user', 'content': self.prompt } ]

	def build_response_format( self ) -> Dict[ str, Any ]:
		"""Return the JSON schema configuration.

		Purpose:
			Wrap the supplied schema in the native output format.

		Returns:
			Dict[ str, Any ]: The JSON schema configuration.
		"""
		return { 'type': 'json_schema', 'schema': self.format }

	def build_tools( self ) -> List[ Dict[ str, Any ] ]:
		"""Return native tool definitions.

		Purpose:
			Expand shortcuts without changing caller data. Client tools only declare capabilities.
			The calling application handles tool requests and supplies their results.

		Returns:
			List[ Dict[ str, Any ] ]: Native tool definitions.
		"""
		versions = { 'web_search': 'web_search_20250305', 'web_fetch': 'web_fetch_20250910',
			'code_execution': 'code_execution_20260120', 'tool_search_tool_regex': 'tool_search_tool_regex_20251119',
			'tool_search_tool_bm25': 'tool_search_tool_bm25_20251119', 'memory': 'memory_20250818',
			'bash': 'bash_20250124', 'text_editor': 'text_editor_20250728' }
		tools = [ ]
		for tool in self.tools:
			if isinstance( tool, str ):
				tool = { 'type': tool }
			kind = tool.get( 'type' )
			if kind in ( 'computer', 'browser' ):
				tools.append( { **tool, 'type': f'{kind}_toolset_20260801' } )
			elif kind in versions:
				name = 'str_replace_based_edit_tool' if kind == 'text_editor' else kind
				tools.append( { **tool, 'type': versions[ kind ], 'name': name } )
			else:
				tools.append( tool )
		return tools

	def build_thinking( self ) -> Dict[ str, Any ]:
		"""Return adaptive thinking configuration.

		Purpose:
			Use adaptive thinking with effort set separately in the output configuration.

		Returns:
			Dict[ str, Any ]: Adaptive thinking configuration.
		"""
		if self.thinking_display:
			return { 'type': 'adaptive', 'display': self.thinking_display }
		return { 'type': 'adaptive' }

	def build_request( self ) -> Dict[ str, Any ]:
		"""Return SDK generation arguments.

		Purpose:
			Include only selected settings and discard prior response state.

		Returns:
			Dict[ str, Any ]: SDK arguments for the current turn.
		"""
		self.request = { 'model': self.model, 'messages': self.build_input( ),
			'max_tokens': self.max_tokens }
		if self.tools:
			self.request[ 'tools' ] = self.build_tools( )
		if self.instruct:
			self.request[ 'system' ] = self.instruct
		if self.cache:
			self.request[ 'cache_control' ] = { 'type': 'ephemeral' }
			if self.cache_ttl:
				self.request[ 'cache_control' ][ 'ttl' ] = self.cache_ttl
		output = { }
		if self.reasoning == 'none':
			self.request[ 'thinking' ] = { 'type': 'disabled' }
		elif self.reasoning:
			self.request[ 'thinking' ] = self.build_thinking( )
			if self.reasoning != 'adaptive':
				output[ 'effort' ] = self.reasoning
		if self.format:
			output[ 'format' ] = self.build_response_format( )
		if output:
			self.request[ 'output_config' ] = output
		if self.tool_choice is not None:
			self.request[ 'tool_choice' ] = self.tool_choice
		if self.stop_sequences:
			self.request[ 'stop_sequences' ] = self.stop_sequences
		if self.container is not None:
			self.request[ 'container' ] = self.container
		if self.mcp_servers:
			self.request[ 'mcp_servers' ] = self.mcp_servers
			self.request[ 'betas' ] = [ 'mcp-client-2025-11-20' ]
		self.response = { }
		self.output_text = ''
		self.tool_calls = [ ]
		self.usage = { }
		return self.request

	def count_tokens( self, prompt: str | List[ Dict[ str, Any ] ], model: str, instruct: str = '' ) -> int:
		"""Return the input token count.

		Purpose:
			Count a standalone prompt and optional instructions using the provider token endpoint.

		Args:
			prompt (str | List[ Dict[ str, Any ] ]): Nonblank text or user blocks including tool results.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.

		Returns:
			int: The input token count.

		Raises:
			Error: The prompt or model is invalid or token counting fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.token_model = model
			self.token_prompt = prompt
			self.token_instruct = instruct
			self.token_request = { 'model': self.token_model,
				'messages': [ { 'role': 'user', 'content': self.token_prompt } ] }
			if self.token_instruct:
				self.token_request[ 'system' ] = self.token_instruct
			self.client = self.get_client( )
			return self.client.messages.count_tokens( **self.token_request ).input_tokens
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Chat'
			exception.method = 'count_tokens( self, **args ) -> int'
			Logger( ).write( exception )
			raise exception from e

	def configure_options( self, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] | str ] = None, tools: Optional[ List[ str | Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, cache: bool = False, model: Optional[ str ] = None, tool_choice: Optional[ str | Dict[ str, Any ] ] = None, stop_sequences: Optional[ List[ str ] ] = None, cache_ttl: str = '', thinking_display: str = '', container: Optional[ str | Dict[ str, Any ] ] = None, mcp_servers: Optional[ List[ Dict[ str, Any ] ] ] = None, context: Optional[ List[ Dict[ str, Any ] ] ] = None, response_schema: Optional[ Dict[ str, Any ] ] = None ) -> None:
		"""Configure generation options for the selected model.

		Purpose:
			Check local options and message shapes before storing settings for the selected model.

		Args:
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] | str ]): Native schema, format selection, or None.
			tools (Optional[ List[ str | Dict[ str, Any ] ] ]): Server-tool names or native tool definitions; None omits tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			cache (bool): Enable ephemeral caching, disabled by default.
			model (Optional[ str ]): Selected model, or None to keep the current selection.
			tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy. Defaults to None.
			stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation. Defaults to None.
			cache_ttl (str): Cache lifetime of 5m or 1h, empty for the provider default. Defaults to ''.
			thinking_display (str): Adaptive thinking display, summarized or omitted when specified. Defaults to ''.
			container (Optional[ str | Dict[ str, Any ] ]): Execution container ID or container settings with skills. Defaults to None.
			mcp_servers (Optional[ List[ Dict[ str, Any ] ] ]): Remote MCP server definitions paired with mcp_toolset tools. Defaults to None.
			context (Optional[ List[ Dict[ str, Any ] ] ]): Alternative application conversation history.
			response_schema (Optional[ Dict[ str, Any ] ]): Schema for a json_schema format selection.

		Returns:
			None: Stores the validated options for streaming or synchronous generation.

		Raises:
			Error: The supplied options violate the local request constraints.
		"""
		try:
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			if type( max_tokens ) is not int or max_tokens <= 0:
				raise ValueError( 'max_tokens must be a positive integer.' )
			if reasoning != '' and reasoning not in self.reasoning_options:
				raise ValueError( 'Unsupported reasoning option.' )
			if context is not None:
				if history is not None:
					raise ValueError( 'Specify history or context, not both.' )
				history = context
			if isinstance( format, str ):
				if format == 'text' or format == '':
					format = None
				elif format == 'json_schema':
					throw_if( 'response_schema', response_schema )
					format = response_schema
				else:
					raise ValueError( 'Unsupported response format.' )
			if format is not None and (not isinstance( format, dict ) or not format):
				raise ValueError( 'format must be a nonempty JSON schema.' )
			if history is not None and (not isinstance( history, list ) or any( not isinstance( item, dict ) for item in history )):
				raise TypeError( 'history must be a list of dictionaries.' )
			if tools is not None:
				if not isinstance( tools, list ):
					raise TypeError( 'tools must be a list.' )
				for tool in tools:
					if isinstance( tool, str ):
						if tool not in self.tool_options or tool in ( 'custom', 'mcp_toolset' ):
							raise ValueError( 'Tool requires a native definition.' )
					elif not isinstance( tool, dict ):
						raise TypeError( 'Tool must be a name or native definition.' )
			if not isinstance( cache, bool ):
				raise TypeError( 'cache must be a boolean.' )
			if stop_sequences is not None:
				if not isinstance( stop_sequences, list ):
					raise TypeError( 'stop_sequences requires a list.' )
				if any( not isinstance( sequence, str ) or sequence == '' for sequence in stop_sequences ):
					raise ValueError( 'Stop sequences must be nonempty strings.' )
			if cache_ttl not in ( '', '5m', '1h' ) or (cache_ttl and not cache):
				raise ValueError( 'A cache lifetime requires caching and must be 5m or 1h.' )
			if thinking_display not in ( '', 'summarized', 'omitted' ) or (thinking_display and reasoning in ( '', 'none' )):
				raise ValueError( 'Select adaptive thinking before choosing its display.' )
			if tool_choice == '':
				tool_choice = None
			if isinstance( tool_choice, str ):
				tool_choice = { 'type': 'any' if tool_choice == 'required' else tool_choice }
			if tool_choice is not None:
				if not isinstance( tool_choice, dict ) or tool_choice.get( 'type' ) not in self.choice_options:
					raise ValueError( 'Invalid Claude tool choice.' )
				if tool_choice[ 'type' ] == 'tool':
					throw_if( 'tool_choice.name', tool_choice.get( 'name' ) )
				if reasoning not in ( '', 'none' ) and tool_choice[ 'type' ] in ( 'any', 'tool' ):
					raise ValueError( 'Thinking does not support forced tool use.' )
			if mcp_servers is not None:
				if not isinstance( mcp_servers, list ) or any( not isinstance( server, dict ) for server in mcp_servers ):
					raise TypeError( 'mcp_servers requires a list of server definitions.' )
				names = { tool.get( 'mcp_server_name' ) for tool in tools or [ ] if isinstance( tool, dict ) and tool.get( 'type' ) == 'mcp_toolset' }
				if any( server.get( 'name' ) not in names for server in mcp_servers ):
					raise ValueError( 'Each MCP server needs a matching mcp_toolset.' )
			if model is not None:
				self.model = model
			self.instruct = instruct
			self.max_tokens = max_tokens
			self.reasoning = reasoning
			self.format = format
			self.tools = tools if tools is not None else [ ]
			self.history = history if history is not None else [ ]
			self.cache = cache
			self.tool_choice = tool_choice
			self.stop_sequences = stop_sequences
			self.cache_ttl = cache_ttl
			self.thinking_display = thinking_display
			self.container = container
			self.mcp_servers = mcp_servers
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Chat'
			exception.method = 'configure_options( self, **args ) -> None'
			Logger( ).write( exception )
			raise exception from e

	def prepare_request( self ) -> None:
		"""Prepare the current generation request.

		Purpose:
			Check the output limit for manually configured requests before replacing the current turn.

		Returns:
			None: Updates the request on this instance.

		Raises:
			Error: The output limit is invalid or request construction fails.
		"""
		try:
			if type( self.max_tokens ) is not int or self.max_tokens <= 0:
				raise ValueError( 'max_tokens must be a positive integer.' )
			throw_if( 'prompt', self.prompt )
			throw_if( 'model', self.model )
			self.build_request( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Chat'
			exception.method = 'prepare_request( self ) -> None'
			Logger( ).write( exception )
			raise exception from e

	def capture_response( self ) -> None:
		"""Collect text, usage and tool requests.

		Purpose:
			Extract only visible text and retain the original content blocks.

		Returns:
			None: Updates the retained response fields.
		"""
		blocks = self.response[ 'content' ]
		self.output_text = ''.join( block[ 'text' ] for block in blocks if block[ 'type' ] == 'text' )
		self.tool_calls = [ block for block in blocks if block[ 'type' ] == 'tool_use' ]
		self.usage = self.response[ 'usage' ]

	def generate_text( self, prompt: str | List[ Dict[ str, Any ] ], model: str, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] | str ] = None, tools: Optional[ List[ str | Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, cache: bool = False, tool_choice: Optional[ str | Dict[ str, Any ] ] = None, stop_sequences: Optional[ List[ str ] ] = None, cache_ttl: str = '', thinking_display: str = '', container: Optional[ str | Dict[ str, Any ] ] = None, mcp_servers: Optional[ List[ Dict[ str, Any ] ] ] = None, stream: bool = False, context: Optional[ List[ Dict[ str, Any ] ] ] = None, stream_handler: Optional[ Callable[ [ str ], None ] ] = None, response_schema: Optional[ Dict[ str, Any ] ] = None ) -> str:
		"""Return generated text.

		Purpose:
			Submit the current turn and preserve usage and tool calls for the caller.

		Args:
			prompt (str | List[ Dict[ str, Any ] ]): Nonblank text or user blocks including tool results.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] | str ]): Native JSON schema, format selection, or None.
			tools (Optional[ List[ str | Dict[ str, Any ] ] ]): Server-tool names or native tool definitions; None omits tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			cache (bool): Enable ephemeral caching, disabled by default.
			tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy. Defaults to None.
			stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation. Defaults to None.
			cache_ttl (str): Cache lifetime of 5m or 1h, empty for the provider default. Defaults to ''.
			thinking_display (str): Adaptive thinking display, summarized or omitted when specified. Defaults to ''.
			container (Optional[ str | Dict[ str, Any ] ]): Execution container ID or container settings with skills. Defaults to None.
			mcp_servers (Optional[ List[ Dict[ str, Any ] ] ]): Remote MCP server definitions paired with mcp_toolset tools. Defaults to None.
			context (Optional[ List[ Dict[ str, Any ] ] ]): Application conversation history; alternative to history.
			response_schema (Optional[ Dict[ str, Any ] ]): Schema used with the json_schema format selection.
			stream (bool): Enable streaming while returning the complete generated text.
			stream_handler (Optional[ Callable[ [ str ], None ] ]): Receives each visible streaming fragment.

		Returns:
			str: Generated text.

		Raises:
			Error: The input is invalid or generation fails.
		"""
		try:
			if not isinstance( stream, bool ):
				raise TypeError( 'stream must be a boolean.' )
			if stream_handler is not None and not callable( stream_handler ):
				raise TypeError( 'stream_handler must be callable.' )
			if stream:
				for fragment in self.generate_text_stream( prompt, model, instruct, max_tokens, reasoning, format, tools, history, cache, tool_choice, stop_sequences, cache_ttl, thinking_display, container, mcp_servers, context=context, response_schema=response_schema ):
					if stream_handler is not None:
						stream_handler( fragment )
				return self.output_text

			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.configure_options( instruct, max_tokens, reasoning, format, tools, history, cache,
				model=model, tool_choice=tool_choice, stop_sequences=stop_sequences, cache_ttl=cache_ttl,
				thinking_display=thinking_display, container=container, mcp_servers=mcp_servers, context=context, response_schema=response_schema )
			self.prompt = prompt
			self.stream = False
			self.build_request( )
			self.client = self.get_client( )
			messages = self.client.beta.messages if self.mcp_servers else self.client.messages
			self.response = messages.create( **self.request ).model_dump( mode='json' )
			self.capture_response( )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Chat'
			exception.method = 'generate_text( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def generate_text_stream( self, prompt: str | List[ Dict[ str, Any ] ], model: str, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] | str ] = None, tools: Optional[ List[ str | Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, cache: bool = False, tool_choice: Optional[ str | Dict[ str, Any ] ] = None, stop_sequences: Optional[ List[ str ] ] = None, cache_ttl: str = '', thinking_display: str = '', container: Optional[ str | Dict[ str, Any ] ] = None, mcp_servers: Optional[ List[ Dict[ str, Any ] ] ] = None, context: Optional[ List[ Dict[ str, Any ] ] ] = None, response_schema: Optional[ Dict[ str, Any ] ] = None ) -> Iterator[ str ]:
		"""Yield generated text fragments.

		Purpose:
			Stream visible output and retain metadata when the stream finishes.

		Args:
			prompt (str | List[ Dict[ str, Any ] ]): Nonblank text or user blocks including tool results.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] | str ]): Native JSON schema, format selection, or None.
			tools (Optional[ List[ str | Dict[ str, Any ] ] ]): Server-tool names or native tool definitions; None omits tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			cache (bool): Enable ephemeral caching, disabled by default.
			tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy. Defaults to None.
			stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation. Defaults to None.
			cache_ttl (str): Cache lifetime of 5m or 1h, empty for the provider default. Defaults to ''.
			thinking_display (str): Adaptive thinking display, summarized or omitted when specified. Defaults to ''.
			container (Optional[ str | Dict[ str, Any ] ]): Execution container ID or container settings with skills. Defaults to None.
			mcp_servers (Optional[ List[ Dict[ str, Any ] ] ]): Remote MCP server definitions paired with mcp_toolset tools. Defaults to None.
			context (Optional[ List[ Dict[ str, Any ] ] ]): Application conversation history; alternative to history.
			response_schema (Optional[ Dict[ str, Any ] ]): Schema used with the json_schema format selection.

		Returns:
			Iterator[ str ]: Generated text fragments.

		Raises:
			Error: The input is invalid or the response stream fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.configure_options( instruct, max_tokens, reasoning, format, tools, history, cache,
				model=model, tool_choice=tool_choice, stop_sequences=stop_sequences, cache_ttl=cache_ttl,
				thinking_display=thinking_display, container=container, mcp_servers=mcp_servers, context=context, response_schema=response_schema )
			self.prompt = prompt
			self.stream = True
			self.build_request( )
			self.client = self.get_client( )
			messages = self.client.beta.messages if self.mcp_servers else self.client.messages
			with messages.stream( **self.request ) as stream:
				for fragment in stream.text_stream:
					self.output_text += fragment
					yield fragment
				self.response = stream.get_final_message( ).model_dump( mode='json' )
				self.capture_response( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Chat'
			exception.method = 'generate_text_stream( self, **args ) -> Iterator[ str ]'
			Logger( ).write( exception )
			raise exception from e

	def get_output_text( self ) -> str:
		"""Return visible text.

		Purpose:
			Read visible text from the latest generation.

		Returns:
			str: Visible text.
		"""
		return self.output_text

	def get_usage( self ) -> Dict[ str, Any ]:
		"""Return token usage.

		Purpose:
			Read token usage from the latest generation.

		Returns:
			Dict[ str, Any ]: Token usage.
		"""
		return self.usage

	def get_tool_calls( self ) -> List[ Dict[ str, Any ] ]:
		"""Return function calls.

		Purpose:
			Read client tool requests. Server tool activity remains in the response content.

		Returns:
			List[ Dict[ str, Any ] ]: Function calls.
		"""
		return self.tool_calls

	def get_citations( self ) -> List[ Dict[ str, Any ] ]:
		"""Return source citations.

		Purpose:
			Collect references attached to visible text blocks.

		Returns:
			List[ Dict[ str, Any ] ]: Source citations.
		"""
		return [ citation for block in self.response.get( 'content', [ ] ) if
			block[ 'type' ] == 'text' for citation in block.get( 'citations' ) or [ ] ]

class Images( Claude ):
	"""Analyze images with Claude.

	Purpose:
		Construct vision messages from local image data and retain provider results.

	Attributes:
		images (Optional[ List[ str ] ]): Local image paths.
		text (Optional[ str ]): Image analysis prompt.
		instruct (Optional[ str ]): System instructions.
		max_tokens (Optional[ int ]): Positive output token limit.
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
		output_text (Optional[ str ]): Visible text from the last generation.
	"""

	images: Optional[ List[ str ] ]
	text: Optional[ str ]
	instruct: Optional[ str ]
	max_tokens: Optional[ int ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]
	output_text: Optional[ str ]

	def __init__( self, model: str = 'claude-sonnet-5-6' ) -> None:
		"""Initialize Images state.

		Purpose:
			Initialize image sources, output limits and response storage.

		Args:
			model (str): Default provider model identifier.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.model = model
		self.images = [ ]
		self.text = None
		self.instruct = None
		self.max_tokens = 4096
		self.request = { }
		self.response = { }
		self.output_text = ''

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return [ 'claude-sonnet-5-6', 'claude-opus-5-6', 'claude-haiku-5-5', 'claude-fable-5-2' ]

	@property
	def mime_options( self ) -> List[ str ]:
		"""List supported image media types.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Supported image media types.
		"""
		return [ 'image/jpeg', 'image/png', 'image/gif', 'image/webp' ]

	def build_image_input( self ) -> List[ Dict[ str, Any ] ]:
		"""Encode local images.

		Purpose:
			Build provider-native blocks for the selected files.

		Returns:
			List[ Dict[ str, Any ] ]: Encoded image blocks.

		Raises:
			Error: An image format is unsupported or a source cannot be read.
		"""
		try:
			blocks = [ ]
			for path in self.images:
				mime = mimetypes.guess_type( path )[ 0 ]
				if mime not in self.mime_options:
					raise ValueError( 'Unsupported image type.' )
				data = base64.b64encode( Path( path ).read_bytes( ) ).decode( 'ascii' )
				blocks.append( { 'type': 'image',
					'source': { 'type': 'base64', 'media_type': mime, 'data': data } } )
			return blocks
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Images'
			exception.method = 'build_image_input( self ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception from e

	def analyze( self, text: str, path: str | List[ str ], model: str, instruct: str = '', max_tokens: int = 4096 ) -> str:
		"""Analyze one or more local images.

		Purpose:
			Send the images and question in one user turn.

		Args:
			text (str): Input text.
			path (str | List[ str ]): Local image path or list of paths.
			model (str): Provider model identifier.
			instruct (str): System instructions. Defaults to ''.
			max_tokens (int): Positive output token limit. Defaults to 4096.

		Returns:
			str: Visible model answer.

		Raises:
			Error: An image cannot be read or the vision request fails.
		"""
		try:
			throw_if( 'text', text )
			throw_if( 'path', path )
			if isinstance( path, list ):
				for image_path in path:
					throw_if( 'image_path', image_path )
					if not isinstance( image_path, str ):
						raise TypeError( 'path requires strings.' )
			elif not isinstance( path, str ):
				raise TypeError( 'path requires a string or list of strings.' )
			throw_if( 'model', model )
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			if type( max_tokens ) is not int or max_tokens < 1:
				raise ValueError( 'Invalid max_tokens.' )
			self.text = text
			self.images = [ path ] if isinstance( path, str ) else path
			self.model = model
			self.instruct = instruct
			self.max_tokens = max_tokens
			blocks = self.build_image_input( )
			blocks.append( { 'type': 'text', 'text': self.text } )
			self.request = { 'model': self.model, 'max_tokens': self.max_tokens,
				'messages': [ { 'role': 'user', 'content': blocks } ] }
			if self.instruct:
				self.request[ 'system' ] = self.instruct
			self.client = self.get_client( )
			self.response = self.client.messages.create( **self.request ).model_dump( mode='json' )
			self.output_text = ''.join( block[ 'text' ] for block in self.response[ 'content' ] if block[ 'type' ] == 'text' )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Images'
			exception.method = 'analyze( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def get_output_text( self ) -> str:
		"""Read visible text.

		Purpose:
			Exclude tool artifacts and reasoning blocks.

		Returns:
			str: Latest visible answer.
		"""
		return self.output_text

class Files( Claude ):
	"""Manage provider files.

	Purpose:
		Manage uploaded files and answer questions about one or more documents.

	Attributes:
		path (Optional[ str ]): Local file path.
		file_id (Optional[ str ]): Provider file identifier.
		file_ids (Optional[ List[ str ] ]): Uploaded document identifiers.
		prompt (Optional[ str ]): Instructions for the model.
		query (Optional[ str ]): Question to answer.
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
		output_text (Optional[ str ]): Visible text from the last generation.
		max_tokens (Optional[ int ]): Positive output token limit.
		limit (Optional[ int ]): Number of records to return, from 1 to 1000.
		page (Optional[ str ]): Cursor from the previous response.
		result (Optional[ Dict[ str, Any ] ]): Latest successful resource-management result.
	"""

	path: Optional[ str ]
	file_id: Optional[ str ]
	file_ids: Optional[ List[ str ] ]
	prompt: Optional[ str ]
	query: Optional[ str ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]
	output_text: Optional[ str ]
	max_tokens: Optional[ int ]
	limit: Optional[ int ]
	page: Optional[ str ]

	result: Optional[ Dict[ str, Any ] ]

	def __init__( self ) -> None:
		"""Initialize Files state.

		Purpose:
			Initialize upload, pagination and document question settings.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.path = None
		self.file_id = None
		self.file_ids = [ ]
		self.prompt = None
		self.query = None
		self.request = { }
		self.response = { }
		self.output_text = ''
		self.max_tokens = 4096
		self.limit = 100
		self.page = None
		self.result = None

	def upload( self, path: str ) -> Dict[ str, Any ]:
		"""Upload a local file.

		Purpose:
			Return the provider metadata and new identifier.

		Args:
			path (str): Local file path.

		Returns:
			Dict[ str, Any ]: Uploaded file metadata.

		Raises:
			Error: The file cannot be read or the provider rejects the upload.
		"""
		try:
			throw_if( 'path', path )
			self.path = path
			self.client = self.get_client( )
			self.result = self.client.files.upload( file=Path( self.path ) ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'upload( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, limit: int = 100, page: str = '' ) -> Dict[ str, Any ]:
		"""List files.

		Purpose:
			Return one page with provider pagination metadata.

		Args:
			limit (int): Page size from 1 to 1000. Defaults to 100.
			page (str): Opaque next_page cursor, empty for the first page.

		Returns:
			Dict[ str, Any ]: File listing and pagination metadata.

		Raises:
			Error: The provider cannot return the requested records.
		"""
		try:
			if type( limit ) is not int or not 1 <= limit <= 1000:
				raise ValueError( 'Invalid limit.' )
			if not isinstance( page, str ) or (page and not page.startswith( 'page_' )):
				raise ValueError( 'Invalid page cursor.' )
			self.limit = limit
			self.page = page
			self.request = { 'limit': self.limit }
			if self.page:
				self.request[ 'page' ] = self.page
			self.client = self.get_client( )
			self.result = self.client.files.list( **self.request ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'list( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, file_id: str ) -> Dict[ str, Any ]:
		"""Retrieve a file.

		Purpose:
			Look up the uploaded file by its provider identifier.

		Args:
			file_id (str): Provider file identifier.

		Returns:
			Dict[ str, Any ]: Provider response metadata.

		Raises:
			Error: The identifier is invalid or the provider cannot retrieve the record.
		"""
		try:
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			self.client = self.get_client( )
			self.result = self.client.files.retrieve_metadata(
				file_id=self.file_id ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def delete( self, file_id: str ) -> Dict[ str, Any ]:
		"""Delete a file.

		Purpose:
			Permanently remove the selected file from provider storage.

		Args:
			file_id (str): Provider file identifier.

		Returns:
			Dict[ str, Any ]: Provider response metadata.

		Raises:
			Error: The identifier is invalid or the provider rejects deletion.
		"""
		try:
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			self.client = self.get_client( )
			self.result = self.client.files.delete(
				file_id=self.file_id ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'delete( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def download( self, file_id: str ) -> bytes:
		"""Download a file.

		Purpose:
			Read the binary content of a downloadable file.

		Args:
			file_id (str): Provider file identifier.

		Returns:
			bytes: File bytes.

		Raises:
			Error: The file is unavailable or cannot be downloaded.
		"""
		try:
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			self.client = self.get_client( )
			files = self.client.files
			if not files.retrieve_metadata( file_id=self.file_id ).downloadable:
				raise ValueError( 'Only downloadable Claude artifacts can be retrieved.' )
			file = files.download( file_id=self.file_id )
			try:
				return file.read( )
			finally:
				file.close( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'download( self, **args ) -> bytes'
			Logger( ).write( exception )
			raise exception from e

	def build_document_block( self ) -> Dict[ str, Any ]:
		"""Reference a document.

		Purpose:
			Construct a provider-native document content block.

		Returns:
			Dict[ str, Any ]: Document input block.

		Raises:
			Error: The file reference cannot be prepared for the document request.
		"""
		try:
			return { 'type': 'document', 'source': { 'type': 'file', 'file_id': self.file_id } }
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'build_document_block( self ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def answer( self ) -> str:
		"""Answer a document question.

		Purpose:
			Assemble the selected documents and user question in one turn.

		Returns:
			str: Visible answer text.

		Raises:
			Error: The provider cannot answer the question using the selected resources.
		"""
		try:
			blocks = [ ]
			for item in self.file_ids:
				self.file_id = item
				blocks.append( self.build_document_block( ) )
			blocks.append( { 'type': 'text', 'text': self.prompt } )
			self.request = { 'model': self.model, 'max_tokens': self.max_tokens,
				'messages': [ { 'role': 'user', 'content': blocks } ] }
			self.client = self.get_client( )
			self.response = self.client.messages.create( **self.request ).model_dump( mode='json' )
			self.output_text = ''.join( block[ 'text' ] for block in self.response[ 'content' ] if
			block[ 'type' ] == 'text' )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'answer( self ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def summarize( self, file_id: str, model: str, max_tokens: int = 4096 ) -> str:
		"""Summarize a document.

		Purpose:
			Request a summary of the selected file.

		Args:
			file_id (str): Provider file identifier.
			model (str): Provider model identifier.
			max_tokens (int): Positive output token limit. Defaults to 4096.

		Returns:
			str: Document summary.

		Raises:
			Error: The document is unavailable or generation fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 1:
				raise ValueError( 'Invalid max_tokens.' )
			self.file_id = file_id
			self.model = model
			self.max_tokens = max_tokens
			self.file_ids = [ self.file_id ]
			self.prompt = 'Summarize the selected document.'
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'summarize( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def search( self, file_id: str, query: str, model: str, max_tokens: int = 4096 ) -> str:
		"""Query a document.

		Purpose:
			Answer a question using one uploaded document.

		Args:
			file_id (str): Provider file identifier.
			query (str): Question to answer.
			model (str): Provider model identifier.
			max_tokens (int): Positive output token limit. Defaults to 4096.

		Returns:
			str: Document answer.

		Raises:
			Error: The query or identifier is invalid or retrieval fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			throw_if( 'query', query )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 1:
				raise ValueError( 'Invalid max_tokens.' )
			self.file_id = file_id
			self.query = query
			self.model = model
			self.max_tokens = max_tokens
			self.file_ids = [ self.file_id ]
			self.prompt = self.query
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'search( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def survey( self, file_ids: List[ str ], prompt: str, model: str, max_tokens: int = 4096 ) -> str:
		"""Survey multiple documents.

		Purpose:
			Analyze all supplied documents in one request.

		Args:
			file_ids (List[ str ]): Uploaded document identifiers.
			prompt (str): Instructions for the model.
			model (str): Provider model identifier.
			max_tokens (int): Positive output token limit. Defaults to 4096.

		Returns:
			str: Cross-document answer.

		Raises:
			Error: The resource list is invalid or the provider cannot answer the question.
		"""
		try:
			throw_if( 'file_ids', file_ids )
			if not isinstance( file_ids, list ):
				raise TypeError( 'file_ids requires a list.' )
			for file_id in file_ids:
				throw_if( 'file_id', file_id )
				if not isinstance( file_id, str ):
					raise TypeError( 'file_ids requires string identifiers.' )
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 1:
				raise ValueError( 'Invalid max_tokens.' )
			self.file_ids = file_ids
			self.prompt = prompt
			self.model = model
			self.max_tokens = max_tokens
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'survey( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

class Batches( Claude ):
	"""Wrap Claude batches operations.

	Purpose:
		Submit asynchronous message requests and retrieve their individual outcomes.

	Attributes:
		requests (Optional[ List[ Dict[ str, Any ] ] ]): Inline requests with custom identifiers and provider payloads.
		batch_id (Optional[ str ]): Message batch identifier.
		limit (Optional[ int ]): Number of results from 1 through 1000.
		after_id (Optional[ str ]): Last batch ID on the previous page.
		response (Optional[ Dict[ str, Any ] ]): Latest successful provider result.
	"""

	requests: Optional[ List[ Dict[ str, Any ] ] ]
	batch_id: Optional[ str ]
	limit: Optional[ int ]
	after_id: Optional[ str ]

	response: Optional[ Dict[ str, Any ] ]

	def __init__( self ) -> None:
		"""Initialize batches state.

		Purpose:
			Configure the inherited client and clear operation parameters.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.requests = None
		self.batch_id = None
		self.limit = None
		self.after_id = None
		self.response = None

	def create( self, requests: List[ Dict[ str, Any ] ] ) -> Dict[ str, Any ]:
		"""Submit a Claude message batch.

		Purpose:
			Schedule requests containing custom_id and Messages API params.

		Args:
			requests (List[ Dict[ str, Any ] ]): Inline requests with custom identifiers and provider payloads.

		Returns:
			Dict[ str, Any ]: Batch identifier and processing state.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'requests', requests )
			if not isinstance( requests, list ) or any( not isinstance( item, dict ) for item in requests ):
				raise TypeError( 'requests requires a list of dictionaries.' )
			self.requests = requests
			self.client = self.get_client( )
			self.response = self.client.messages.batches.create( requests=self.requests ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Batches'
			exception.method = 'create( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, batch_id: str ) -> Dict[ str, Any ]:
		"""Inspect a batch.

		Purpose:
			Inspect a batch using its message batch identifier.

		Args:
			batch_id (str): Message batch identifier.

		Returns:
			Dict[ str, Any ]: Processing state and per-status counts.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'batch_id', batch_id )
			self.batch_id = batch_id
			self.client = self.get_client( )
			self.response = self.client.messages.batches.retrieve( message_batch_id=self.batch_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Batches'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def cancel( self, batch_id: str ) -> Dict[ str, Any ]:
		"""Request cancellation.

		Purpose:
			Request cancellation using its message batch identifier.

		Args:
			batch_id (str): Message batch identifier.

		Returns:
			Dict[ str, Any ]: Batch state while cancellation proceeds.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'batch_id', batch_id )
			self.batch_id = batch_id
			self.client = self.get_client( )
			self.response = self.client.messages.batches.cancel( message_batch_id=self.batch_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Batches'
			exception.method = 'cancel( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def delete( self, batch_id: str ) -> Dict[ str, Any ]:
		"""Delete a finished batch.

		Purpose:
			Delete a finished batch using its message batch identifier.

		Args:
			batch_id (str): Message batch identifier.

		Returns:
			Dict[ str, Any ]: Deletion confirmation.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'batch_id', batch_id )
			self.batch_id = batch_id
			self.client = self.get_client( )
			self.response = self.client.messages.batches.delete( message_batch_id=self.batch_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Batches'
			exception.method = 'delete( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, limit: int = 20, after_id: str = '' ) -> Dict[ str, Any ]:
		"""List message batches.

		Purpose:
			Read the first page or continue after a known batch.

		Args:
			limit (int): Number of results from 1 through 1000. Defaults to 20.
			after_id (str): Last batch ID on the previous page. Defaults to ''.

		Returns:
			Dict[ str, Any ]: Batch page with pagination metadata.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			if type( limit ) is not int or not 1 <= limit <= 1000:
				raise ValueError( 'Invalid limit.' )
			if after_id != '':
				throw_if( 'after_id', after_id )
				if not isinstance( after_id, str ):
					raise TypeError( 'after_id must be a string.' )
			self.limit = limit
			self.after_id = after_id
			self.client = self.get_client( )
			batches = self.client.messages.batches
			if self.after_id:
				self.response = batches.list( limit=self.limit, after_id=self.after_id ).model_dump( mode='json' )
				return self.response
			self.response = batches.list( limit=self.limit ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Batches'
			exception.method = 'list( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def results( self, batch_id: str ) -> Iterator[ Dict[ str, Any ] ]:
		"""Stream completed batch results.

		Purpose:
			Read JSONL incrementally and release the response on early exit.

		Args:
			batch_id (str): Message batch identifier.

		Returns:
			Iterator[ Dict[ str, Any ] ]: Individual outcomes keyed by custom_id.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'batch_id', batch_id )
			self.batch_id = batch_id
			self.client = self.get_client( )
			stream = self.client.messages.batches.results( message_batch_id=self.batch_id )
			try:
				for item in stream:
					yield item.model_dump( mode='json' )
			finally:
				stream.close( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Batches'
			exception.method = 'results( self, **args ) -> Iterator[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception from e

class Skills( Claude ):
	"""Wrap Claude skills operations.

	Purpose:
		Manage uploaded skill packages and their published versions.

	Attributes:
		files (Optional[ List[ tuple[ str, bytes ] ] ]): Skill files with relative paths rooted under one skill folder.
		skill_id (Optional[ str ]): Skill identifier.
		limit (Optional[ int ]): Number of results from 1 through 1000.
		page (Optional[ str ]): Cursor from the previous page.
		version (Optional[ str ]): Skill version identifier.
		response (Optional[ Dict[ str, Any ] ]): Latest successful provider result.
	"""

	files: Optional[ List[ tuple[ str, bytes ] ] ]
	skill_id: Optional[ str ]
	limit: Optional[ int ]
	page: Optional[ str ]
	version: Optional[ str ]

	response: Optional[ Dict[ str, Any ] ]

	def __init__( self ) -> None:
		"""Initialize skills state.

		Purpose:
			Configure the inherited client and clear operation parameters.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.files = None
		self.skill_id = None
		self.limit = None
		self.page = None
		self.version = None
		self.response = None

	def create( self, files: List[ tuple[ str, bytes ] ] ) -> Dict[ str, Any ]:
		"""Upload a new skill.

		Purpose:
			Upload relative filename and byte pairs including SKILL.md.

		Args:
			files (List[ tuple[ str, bytes ] ]): Skill files with relative paths rooted under one skill folder.

		Returns:
			Dict[ str, Any ]: Created skill metadata.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'files', files )
			self.files = files
			self.client = self.get_client( )
			self.response = self.client.skills.create( files=self.files ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Skills'
			exception.method = 'create( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, skill_id: str ) -> Dict[ str, Any ]:
		"""Retrieve a skill.

		Purpose:
			Read the selected skill by identifier.

		Args:
			skill_id (str): Skill identifier.

		Returns:
			Dict[ str, Any ]: Skill metadata.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			self.skill_id = skill_id
			self.client = self.get_client( )
			self.response = self.client.skills.retrieve( skill_id=self.skill_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Skills'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def delete( self, skill_id: str ) -> Dict[ str, Any ]:
		"""Delete a skill.

		Purpose:
			Remove the selected skill from the workspace.

		Args:
			skill_id (str): Skill identifier.

		Returns:
			Dict[ str, Any ]: Deletion confirmation.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			self.skill_id = skill_id
			self.client = self.get_client( )
			self.response = self.client.skills.delete( skill_id=self.skill_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Skills'
			exception.method = 'delete( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, limit: int = 20, page: str = '' ) -> Dict[ str, Any ]:
		"""List skills.

		Purpose:
			Continue from a prior page or read the first page.

		Args:
			limit (int): Number of results from 1 through 1000. Defaults to 20.
			page (str): Cursor from the previous page. Defaults to ''.

		Returns:
			Dict[ str, Any ]: Page of skills and next cursor.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			if type( limit ) is not int or not 1 <= limit <= 1000:
				raise ValueError( 'Invalid limit.' )
			if page != '':
				throw_if( 'page', page )
				if not isinstance( page, str ):
					raise TypeError( 'page must be a string.' )
			self.limit = limit
			self.page = page
			self.client = self.get_client( )
			resource = self.client.skills
			if self.page:
				self.response = resource.list( limit=self.limit, page=self.page ).model_dump( mode='json' )
				return self.response
			self.response = resource.list( limit=self.limit ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Skills'
			exception.method = 'list( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def create_version( self, skill_id: str, files: List[ tuple[ str, bytes ] ] ) -> Dict[ str, Any ]:
		"""Publish a new skill version.

		Purpose:
			Upload a complete replacement package for an existing skill.

		Args:
			skill_id (str): Skill identifier.
			files (List[ tuple[ str, bytes ] ]): Skill files with relative paths rooted under one skill folder.

		Returns:
			Dict[ str, Any ]: Published version metadata.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			throw_if( 'files', files )
			self.skill_id = skill_id
			self.files = files
			self.client = self.get_client( )
			self.response = self.client.skills.versions.create( skill_id=self.skill_id, files=self.files ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Skills'
			exception.method = 'create_version( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve_version( self, skill_id: str, version: str ) -> Dict[ str, Any ]:
		"""Retrieve a skill version.

		Purpose:
			Read the selected skill version by identifier.

		Args:
			skill_id (str): Skill identifier.
			version (str): Skill version identifier.

		Returns:
			Dict[ str, Any ]: Skill Version metadata.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			throw_if( 'version', version )
			self.skill_id = skill_id
			self.version = version
			self.client = self.get_client( )
			self.response = self.client.skills.versions.retrieve( skill_id=self.skill_id, version=self.version ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Skills'
			exception.method = 'retrieve_version( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def delete_version( self, skill_id: str, version: str ) -> Dict[ str, Any ]:
		"""Delete a skill version.

		Purpose:
			Remove the selected skill version from the workspace.

		Args:
			skill_id (str): Skill identifier.
			version (str): Skill version identifier.

		Returns:
			Dict[ str, Any ]: Deletion confirmation.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			throw_if( 'version', version )
			self.skill_id = skill_id
			self.version = version
			self.client = self.get_client( )
			self.response = self.client.skills.versions.delete( skill_id=self.skill_id, version=self.version ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Skills'
			exception.method = 'delete_version( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list_versions( self, skill_id: str, limit: int = 20, page: str = '' ) -> Dict[ str, Any ]:
		"""List skill versions.

		Purpose:
			Continue from a prior page or read the first page.

		Args:
			skill_id (str): Skill identifier.
			limit (int): Number of results from 1 through 1000. Defaults to 20.
			page (str): Cursor from the previous page. Defaults to ''.

		Returns:
			Dict[ str, Any ]: Page of skill versions and next cursor.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			if type( limit ) is not int or not 1 <= limit <= 1000:
				raise ValueError( 'Invalid limit.' )
			if page != '':
				throw_if( 'page', page )
				if not isinstance( page, str ):
					raise TypeError( 'page must be a string.' )
			self.skill_id = skill_id
			self.limit = limit
			self.page = page
			self.client = self.get_client( )
			resource = self.client.skills.versions
			if self.page:
				self.response = resource.list( skill_id=self.skill_id, limit=self.limit, page=self.page ).model_dump( mode='json' )
				return self.response
			self.response = resource.list( skill_id=self.skill_id, limit=self.limit ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Skills'
			exception.method = 'list_versions( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e
