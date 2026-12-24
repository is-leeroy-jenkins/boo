'''
	******************************************************************************************
	    Assembly:                Boo
	    Filename:                mistral.py
	    Author:                  Terry D. Eppler
	    Created:                 12-20-2026

	    Last Modified By:        Terry D. Eppler
	    Last Modified On:        12-22-2026
	******************************************************************************************
	<copyright file="mistral.py" company="Terry D. Eppler">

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
	  Mistral text, media and document services for Boo.
	</summary>
	******************************************************************************************
'''
from __future__ import annotations
import base64
import mimetypes
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from mistralai.client import Mistral as MistralClient
from boogr import Error, Logger
import config as cfg

def throw_if( name: str, value: object ) -> None:
	"""Throw if.

	Purpose:
	    Validates that a required argument contains a usable value so failures occur before provider, filesystem, or parsing work begins.

	Args:
	    name (str): Argument name included in validation error messages.
	    value (object): Candidate value to validate.

	Returns:
	    None: Validates the supplied value.

	Raises:
	    ValueError: Raised when the method cannot satisfy its documented value requirement.
	"""
	if value is None:
		raise ValueError( f'Argument "{name}" cannot be empty!' )

	if isinstance( value, str ) and (not value.strip( )):
		raise ValueError( f'Argument "{name}" cannot be empty!' )

	if isinstance( value, (list, tuple, dict, set) ) and len( value ) == 0:
		raise ValueError( f'Argument "{name}" cannot be empty!' )

class Mistral( ):
	"""Initialize the Mistral SDK from Boo configuration.

	Purpose:
		Store provider credentials and model state shared by the specialized wrappers.

	Attributes:
		api_key (Optional[ str ]): Provider credential from config.py.
		client (Optional[ MistralClient ]): SDK client initialized on the first provider operation.
		model (Optional[ str ]): Current model identifier.
	"""

	api_key: Optional[ str ]
	client: Optional[ MistralClient ]
	model: Optional[ str ]

	def __init__( self ) -> None:
		"""Initialize provider state.

		Purpose:
			Read the API key from config.py and defer SDK client creation until the first provider operation.

		Returns:
			None.
		"""
		self.api_key = cfg.MISTRAL_API_KEY
		self.client = None
		self.model = None

	def get_client( self ) -> MistralClient:
		"""Return the configured SDK client.

		Purpose:
			Report missing configuration only when a provider operation requires it.

		Returns:
			MistralClient: The configured SDK client.

		Raises:
			Error: The provider API key is missing.
		"""
		try:
			if self.client is None:
				throw_if( 'MISTRAL_API_KEY', self.api_key )
				self.client = MistralClient( api_key=self.api_key )
			return self.client
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Mistral'
			exception.method = 'get_client( self ) -> MistralClient'
			Logger( ).write( exception )
			raise exception from e

class Chat( Mistral ):
	"""Generate text and retain structured provider results.

	Purpose:
		Build streaming and synchronous chat requests and expose text, tool calls and usage.

	Attributes:
		request (Optional[ Dict[ str, Any ] ]): Current SDK arguments, excluding credentials.
		response (Optional[ Dict[ str, Any ] ]): Last completed response or latest streamed event.
		output_text (Optional[ str ]): Generated text excluding reasoning blocks.
		usage (Optional[ Dict[ str, Any ] ]): Provider token counts.
		sources (Optional[ List[ Dict[ str, Any ] ] ]): Native source reference chunks.
		conversation (Optional[ bool ]): Whether built-in tools require Conversations.
		tool_calls (Optional[ List[ Dict[ str, Any ] ] ]): Tool requests in provider format.
		prompt (Optional[ str ]): Latest user input.
		instruct (Optional[ str ]): System instructions.
		history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages including tool results.
		tools (Optional[ List[ str | Dict[ str, Any ] ] ]): Native tool definitions.
		format (Optional[ Dict[ str, Any ] ]): Output JSON schema.
		reasoning (Optional[ str ]): Requested thinking mode or effort.
		max_tokens (Optional[ int ]): Maximum output length.
		temperature (Optional[ float ]): Optional sampling temperature.
		frequency (Optional[ float ]): Frequency penalty.
		presence (Optional[ float ]): Presence penalty.
		top_p (Optional[ float ]): Optional nucleus sampling probability.
		tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy.
		stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation.
		parallel_tool_calls (Optional[ bool ]): Allow concurrent function calls.
		random_seed (Optional[ int ]): Nonnegative sampling seed.
		token_model (Optional[ str ]): Model for the independent token-count request.
		token_prompt (Optional[ str ]): Input to count.
		token_instruct (Optional[ str ]): System instructions for token counting.
		token_request (Optional[ Dict[ str, Any ] ]): Token count request arguments.
		stream (bool): Whether the most recent generation used streaming.
	"""

	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]
	output_text: Optional[ str ]
	usage: Optional[ Dict[ str, Any ] ]
	tool_calls: Optional[ List[ Dict[ str, Any ] ] ]
	sources: Optional[ List[ Dict[ str, Any ] ] ]
	conversation: Optional[ bool ]
	prompt: Optional[ str ]
	instruct: Optional[ str ]
	history: Optional[ List[ Dict[ str, Any ] ] ]
	tools: Optional[ List[ str | Dict[ str, Any ] ] ]
	format: Optional[ Dict[ str, Any ] ]
	reasoning: Optional[ str ]
	max_tokens: Optional[ int ]
	temperature: Optional[ float ]
	frequency: Optional[ float ]
	presence: Optional[ float ]
	top_p: Optional[ float ]
	tool_choice: Optional[ str | Dict[ str, Any ] ]
	stop_sequences: Optional[ List[ str ] ]
	parallel_tool_calls: Optional[ bool ]
	random_seed: Optional[ int ]

	token_model: Optional[ str ]
	token_prompt: Optional[ str ]
	token_instruct: Optional[ str ]
	token_request: Optional[ Dict[ str, Any ] ]
	stream: Optional[ bool ]

	def __init__( self, model: str='mistral-small-latest' ) -> None:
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
		self.sources = [ ]
		self.prompt = None
		self.instruct = ''
		self.history = [ ]
		self.tools = [ ]
		self.format = None
		self.reasoning = ''
		self.max_tokens = 4096
		self.temperature = None
		self.frequency = None
		self.presence = None
		self.top_p = None
		self.tool_choice = None
		self.stop_sequences = None
		self.parallel_tool_calls = None
		self.random_seed = None
		self.token_model = None
		self.token_prompt = None
		self.token_instruct = ''
		self.token_request = { }
		self.stream = False
		self.conversation = False

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return cfg.MISTRAL_MODELS.copy( )

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Return supported reasoning options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported reasoning options.
		"""
		return self.get_reasoning_options( self.model )

	def get_reasoning_options( self, model: str ) -> List[ str ]:
		"""Return model-specific reasoning choices.

		Purpose:
			Restrict advertised effort settings to documented model capabilities.

		Args:
			model (str): Provider model identifier.

		Returns:
			List[ str ]: Supported reasoning choices.
		"""
		try:
			throw_if( 'model', model )
			if model.startswith( ( 'mistral-large-latest', 'mistral-large-4' ) ):
				return [ 'low', 'medium', 'high' ]
			if model.startswith( ( 'mistral-small-latest', 'mistral-small-2603', 'mistral-medium-latest', 'mistral-medium-3-5' ) ):
				return [ 'none', 'high' ]
			return [ 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max' ]
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Chat'
			exception.method = 'get_reasoning_options( self, model: str ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception from e

	@property
	def tool_options( self ) -> List[ str ]:
		"""Return supported tool options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported tool options.
		"""
		return [ 'web_search', 'code_interpreter' ]

	@property
	def choice_options( self ) -> List[ str ]:
		"""Return tool selection modes.

		Purpose:
			Expose supported choices for chat requests.

		Returns:
			List[ str ]: Native tool selection modes.
		"""
		return [ 'auto', 'any', 'required', 'none' ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Return supported format options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported format options.
		"""
		return [ 'text', 'json_object', 'json_schema' ]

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
		messages = [ { 'role': 'system', 'content': self.instruct } ] if self.instruct else [ ]
		return messages + self.history + [ { 'role': 'user', 'content': self.prompt } ]

	def build_response_format( self ) -> Dict[ str, Any ]:
		"""Return the JSON schema configuration.

		Purpose:
			Wrap the supplied schema in the native output format.

		Returns:
			Dict[ str, Any ]: The JSON schema configuration.
		"""
		if self.format == { 'type': 'json_object' } or (self.format.get( 'type' ) == 'json_schema' and 'json_schema' in self.format):
			return self.format
		return { 'type': 'json_schema',
			'json_schema': { 'name': 'response', 'schema': self.format, 'strict': True } }

	def build_tools( self ) -> List[ Dict[ str, Any ] ]:
		"""Return native tool definitions.

		Purpose:
			Copy the tool list so later additions do not change a prepared request.

		Returns:
			List[ Dict[ str, Any ] ]: Native tool definitions.
		"""
		return [ { 'type': tool } if isinstance( tool, str ) else tool for tool in self.tools ]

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
		if self.temperature is not None:
			self.request[ 'temperature' ] = self.temperature
		if self.top_p is not None:
			self.request[ 'top_p' ] = self.top_p
		if self.frequency is not None:
			self.request[ 'frequency_penalty' ] = self.frequency
		if self.presence is not None:
			self.request[ 'presence_penalty' ] = self.presence
		if self.reasoning:
			self.request[ 'reasoning_effort' ] = self.reasoning
		if self.format:
			self.request[ 'response_format' ] = self.build_response_format( )
		if self.tool_choice is not None:
			self.request[ 'tool_choice' ] = self.tool_choice
		if self.stop_sequences:
			self.request[ 'stop' ] = self.stop_sequences
		if self.random_seed is not None:
			self.request[ 'random_seed' ] = self.random_seed
		if self.parallel_tool_calls is not None:
			self.request[ 'parallel_tool_calls' ] = self.parallel_tool_calls
		self.conversation = any( tool.get( 'type' ) in ( 'web_search', 'web_search_premium', 'code_interpreter' ) for tool in self.request.get( 'tools', [ ] ) )
		if self.conversation:
			if self.parallel_tool_calls is not None or isinstance( self.tool_choice, dict ):
				raise ValueError( 'Conversations does not support these tool configuration parameters.' )
			arguments = { key: value for key, value in self.request.items( ) if key not in ( 'model', 'messages', 'tools' ) }
			if any( item.get( 'role' ) not in ( 'user', 'assistant' ) or not item.get( 'content' ) for item in self.history ):
				raise ValueError( 'Conversations history requires user and assistant content.' )
			entries = [ { 'type': 'message.input', 'role': item[ 'role' ], 'content': item[ 'content' ] } for item in self.history ]
			entries.append( { 'type': 'message.input', 'role': 'user', 'content': self.prompt } )
			self.request = { 'model': self.model, 'inputs': entries, 'tools': self.build_tools( ), 'completion_args': arguments, 'store': False }
			if self.instruct:
				self.request[ 'instructions' ] = self.instruct
		self.response = { }
		self.output_text = ''
		self.tool_calls = [ ]
		self.sources = [ ]
		self.usage = { }
		return self.request

	def count_tokens( self, prompt: str, model: str, instruct: str='' ) -> int:
		"""Return the input token count.

		Purpose:
			Count a standalone prompt and optional instructions using the provider token endpoint.

		Args:
			prompt (str): Nonblank user text.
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
			self.token_request = { 'model': self.token_model, 'input': self.token_prompt }
			if self.token_instruct:
				self.token_request[ 'instructions' ] = self.token_instruct
			self.client = self.get_client( )
			return self.client.responses.count_input_tokens( **self.token_request ).input_tokens
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Chat'
			exception.method = 'count_tokens( self, **args ) -> int'
			Logger( ).write( exception )
			raise exception from e

	def create_response( self, prompt: str, model: str, instruct: str='' ) -> Dict[ str, Any ]:
		"""Return a stateless Responses API result.

		Purpose:
			Preserve the full response including non-text output items.

		Args:
			prompt (str): Nonblank user text.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.

		Returns:
			Dict[ str, Any ]: A stateless responses api result.

		Raises:
			Error: The prompt or model is invalid or response creation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			self.model = model
			self.prompt = prompt
			self.instruct = instruct
			self.request = { 'model': self.model, 'input': self.prompt }
			if self.instruct:
				self.request[ 'instructions' ] = self.instruct
			self.client = self.get_client( )
			self.response = self.client.responses.create( **self.request ).model_dump( mode='json' )
			self.stream = False
			self.sources = [ ]
			self.usage = self.response.get( 'usage' ) or { }
			items = self.response.get( 'output' ) or [ ]
			self.tool_calls = [ item for item in items if item.get( 'type' ) == 'function_call' ]
			self.output_text = ''.join(
				block[ 'text' ] for item in items if item.get( 'type' ) == 'message' for block in
				item[ 'content' ] if block.get( 'type' ) == 'output_text' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Chat'
			exception.method = 'create_response( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def configure_options( self, instruct: str='', max_tokens: int=4096, reasoning: str='', format: Optional[ Dict[ str, Any ] | str ]=None, tools: Optional[ List[ str | Dict[ str, Any ] ] ]=None, history: Optional[ List[ Dict[ str, Any ] ] ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, model: Optional[ str ]=None, tool_choice: Optional[ str | Dict[ str, Any ] ]=None, stop_sequences: Optional[ List[ str ] ]=None, parallel_tool_calls: Optional[ bool ]=None, random_seed: Optional[ int ]=None, context: Optional[ List[ Dict[ str, Any ] ] ]=None, response_schema: Optional[ Dict[ str, Any ] ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None ) -> None:
		"""Configure generation options for the selected model.

		Purpose:
			Check local options and message shapes before storing settings for the selected model.

		Args:
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] | str ]): Native schema, format selection, or None.
			tools (Optional[ List[ str | Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.
			model (Optional[ str ]): Selected model, or None to keep the current selection.
			tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy. Defaults to None.
			stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation. Defaults to None.
			parallel_tool_calls (Optional[ bool ]): Allow concurrent function calls. Defaults to None.
			random_seed (Optional[ int ]): Nonnegative sampling seed. Defaults to None.
			context (Optional[ List[ Dict[ str, Any ] ] ]): Alternative application conversation history.
			response_schema (Optional[ Dict[ str, Any ] ]): Schema for a json_schema format selection.
			frequency (Optional[ float ]): Frequency penalty from -2 to 2.
			presence (Optional[ float ]): Presence penalty from -2 to 2.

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
			selected_model = self.model if model is None else model
			if reasoning and reasoning not in self.get_reasoning_options( selected_model ):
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
				elif format == 'json_object':
					format = { 'type': 'json_object' }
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
						if tool not in self.tool_options:
							raise ValueError( 'Tool requires a supported name or native definition.' )
					elif not isinstance( tool, dict ):
						raise TypeError( 'Tool must be a name or native definition.' )
			if temperature is not None and (type( temperature ) not in (int, float) or not 0 <= temperature <= 1):
				raise ValueError( 'temperature must be between 0 and 1.' )
			if top_p is not None and (type( top_p ) not in (int, float) or not 0 <= top_p <= 1):
				raise ValueError( 'top_p must be between 0 and 1.' )
			for value in (frequency, presence):
				if value is not None and (type( value ) not in (int, float) or not -2 <= value <= 2):
					raise ValueError( 'Penalties must be numbers between -2 and 2.' )
			if stop_sequences is not None:
				if not isinstance( stop_sequences, list ):
					raise TypeError( 'stop_sequences requires a list.' )
				if any( not isinstance( sequence, str ) or
				        sequence == '' for sequence in stop_sequences ):
					raise ValueError( 'Stop sequences must be nonempty strings.' )
			if random_seed is not None and (type( random_seed ) is not int or random_seed < 0):
				raise ValueError( 'random_seed must be a nonnegative integer.' )
			if parallel_tool_calls is not None and not isinstance( parallel_tool_calls, bool ):
				raise TypeError( 'parallel_tool_calls must be a boolean.' )
			if tool_choice == '':
				tool_choice = None
			if tool_choice is not None and not isinstance( tool_choice, dict ) and \
					tool_choice not in self.choice_options:
				raise ValueError( 'Invalid Mistral tool choice.' )
			if model is not None:
				self.model = model
			self.instruct = instruct
			self.max_tokens = max_tokens
			self.reasoning = reasoning
			self.format = format
			self.tools = tools if tools is not None else [ ]
			self.history = history if history is not None else [ ]
			self.temperature = temperature
			self.frequency = frequency
			self.presence = presence
			self.top_p = top_p
			self.tool_choice = tool_choice
			self.stop_sequences = stop_sequences
			self.parallel_tool_calls = parallel_tool_calls
			self.random_seed = random_seed
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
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
			exception.module = 'mistral'
			exception.cause = 'Chat'
			exception.method = 'prepare_request( self ) -> None'
			Logger( ).write( exception )
			raise exception from e

	def capture_content( self, content: str | List[ Dict[ str, Any ] ]='' ) -> str:
		"""Extract visible text and collect source references.

		Purpose:
			Use the same content handling for Chat Completions and Conversations.

		Args:
			content (str | List[ Dict[ str, Any ] ]): Provider response content; empty if absent.

		Returns:
			str: Visible response text.
		"""
		if isinstance( content, str ):
			return content
		parts = [ ]
		for block in content:
			if block.get( 'type' ) == 'text':
				parts.append( block[ 'text' ] )
			elif block.get( 'type' ) in ( 'reference', 'tool_reference' ):
				if block not in self.sources:
					self.sources.append( block )
		return ''.join( parts )

	def capture_response( self ) -> str:
		"""Collect text, usage and tool requests.

		Purpose:
			Merge tool argument fragments by index and exclude private reasoning from rendered text.

		Returns:
			str: Visible text in this response or stream fragment.
		"""
		if self.response.get( 'usage' ):
			self.usage = self.response[ 'usage' ]
		choices = self.response.get( 'choices' ) or [ ]
		if not choices:
			return ''
		message = choices[ 0 ].get( 'delta' ) or choices[ 0 ].get( 'message' ) or { }
		content = self.capture_content( message.get( 'content' ) or '' )
		self.output_text += content
		for call in message.get( 'tool_calls' ) or [ ]:
			if 'delta' not in choices[ 0 ]:
				self.tool_calls.append( call )
				continue
			index = call.get( 'index' ) or 0
			target = next( ( item for item in self.tool_calls if item.get( 'index' ) == index ), None )
			if target is None:
				self.tool_calls.append( call )
				self.tool_calls.sort( key=lambda item: item.get( 'index' ) or 0 )
				continue
			if call.get( 'id' ):
				target[ 'id' ] = call[ 'id' ]
			function = call[ 'function' ]
			if function.get( 'name' ):
				target[ 'function' ][ 'name' ] = function[ 'name' ]
			arguments = function.get( 'arguments' )
			if isinstance( arguments, dict ):
				target[ 'function' ][ 'arguments' ] = arguments
			elif arguments:
				target[ 'function' ][ 'arguments' ] += arguments
		return content

	def generate_text( self, prompt: str, model: str, instruct: str='', max_tokens: int=4096, reasoning: str='', format: Optional[ Dict[ str, Any ] | str ]=None, tools: Optional[ List[ str | Dict[ str, Any ] ] ]=None, history: Optional[ List[ Dict[ str, Any ] ] ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, tool_choice: Optional[ str | Dict[ str, Any ] ]=None, stop_sequences: Optional[ List[ str ] ]=None, parallel_tool_calls: Optional[ bool ]=None, random_seed: Optional[ int ]=None, stream: bool=False, context: Optional[ List[ Dict[ str, Any ] ] ]=None, stream_handler: Optional[ Callable[ [ str ], None ] ]=None, response_schema: Optional[ Dict[ str, Any ] ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None ) -> str:
		"""Return generated text.

		Purpose:
			Submit the current turn and preserve usage and tool calls for the caller.

		Args:
			prompt (str): Nonblank user text.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] | str ]): Native JSON schema, format selection, or None.
			tools (Optional[ List[ str | Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.
			tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy. Defaults to None.
			stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation. Defaults to None.
			parallel_tool_calls (Optional[ bool ]): Allow concurrent function calls. Defaults to None.
			random_seed (Optional[ int ]): Nonnegative sampling seed. Defaults to None.
			context (Optional[ List[ Dict[ str, Any ] ] ]): Application conversation history; alternative to history.
			response_schema (Optional[ Dict[ str, Any ] ]): Schema used with the json_schema format selection.
			stream (bool): Enable streaming while returning the complete generated text.
			stream_handler (Optional[ Callable[ [ str ], None ] ]): Receives each visible streaming fragment.
			frequency (Optional[ float ]): Frequency penalty from -2 to 2.
			presence (Optional[ float ]): Presence penalty from -2 to 2.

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
				for fragment in self.generate_text_stream( prompt, model, instruct, max_tokens,
						reasoning, format, tools, history, temperature, top_p, tool_choice,
						stop_sequences, parallel_tool_calls, random_seed, context=context,
						response_schema=response_schema, frequency=frequency, presence=presence ):
					if stream_handler is not None:
						stream_handler( fragment )
				return self.output_text
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.configure_options( instruct, max_tokens, reasoning, format, tools, history, temperature, top_p,
				model=model, tool_choice=tool_choice, stop_sequences=stop_sequences,
				parallel_tool_calls=parallel_tool_calls, random_seed=random_seed, context=context,
				response_schema=response_schema, frequency=frequency, presence=presence )
			self.prompt = prompt
			self.stream = False
			self.build_request( )
			self.client = self.get_client( )
			if self.conversation:
				self.response = self.client.beta.conversations.start( **self.request ).model_dump( mode='json' )
				self.usage = self.response.get( 'usage' ) or { }
				for output in self.response[ 'outputs' ]:
					if output.get( 'type' ) == 'message.output':
						self.output_text += self.capture_content( output[ 'content' ] )
					elif output.get( 'type' ) == 'function.call':
						self.tool_calls.append( output )
			else:
				self.response = self.client.chat.complete( **self.request ).model_dump( mode='json' )
				self.capture_response( )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Chat'
			exception.method = 'generate_text( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def generate_text_stream( self, prompt: str, model: str, instruct: str='', max_tokens: int=4096, reasoning: str='', format: Optional[ Dict[ str, Any ] | str ]=None, tools: Optional[ List[ str | Dict[ str, Any ] ] ]=None, history: Optional[ List[ Dict[ str, Any ] ] ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, tool_choice: Optional[ str | Dict[ str, Any ] ]=None, stop_sequences: Optional[ List[ str ] ]=None, parallel_tool_calls: Optional[ bool ]=None, random_seed: Optional[ int ]=None, context: Optional[ List[ Dict[ str, Any ] ] ]=None, response_schema: Optional[ Dict[ str, Any ] ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None ) -> Iterator[ str ]:
		"""Yield generated text fragments.

		Purpose:
			Stream visible output and retain metadata when the stream finishes.

		Args:
			prompt (str): Nonblank user text.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] | str ]): Native JSON schema, format selection, or None.
			tools (Optional[ List[ str | Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.
			tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy. Defaults to None.
			stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation. Defaults to None.
			parallel_tool_calls (Optional[ bool ]): Allow concurrent function calls. Defaults to None.
			random_seed (Optional[ int ]): Nonnegative sampling seed. Defaults to None.
			context (Optional[ List[ Dict[ str, Any ] ] ]): Application conversation history; alternative to history.
			response_schema (Optional[ Dict[ str, Any ] ]): Schema used with the json_schema format selection.
			frequency (Optional[ float ]): Frequency penalty from -2 to 2.
			presence (Optional[ float ]): Presence penalty from -2 to 2.

		Returns:
			Iterator[ str ]: Generated text fragments.

		Raises:
			Error: The input is invalid or the response stream fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.configure_options( instruct, max_tokens, reasoning, format, tools, history,
				temperature, top_p, model=model, tool_choice=tool_choice,
				stop_sequences=stop_sequences, parallel_tool_calls=parallel_tool_calls,
				random_seed=random_seed, context=context, response_schema=response_schema,
				frequency=frequency, presence=presence )
			self.prompt = prompt
			self.stream = True
			self.build_request( )
			self.client = self.get_client( )
			if self.conversation:
				with self.client.beta.conversations.start_stream( **self.request ) as stream:
					for event in stream:
						data = event.data.model_dump( mode='json' )
						if data[ 'type' ] == 'message.output.delta':
							content = data[ 'content' ]
							fragment = self.capture_content( content if isinstance( content, (str, list) ) else [ content ] )
							self.output_text += fragment
							if fragment:
								yield fragment
						elif data[ 'type' ] == 'function.call.delta':
							target = next( ( call for call in self.tool_calls if call[ 'tool_call_id' ] == data[ 'tool_call_id' ] ), None )
							if target is None:
								self.tool_calls.append( data )
							else:
								target[ 'arguments' ] += data[ 'arguments' ]
						elif data[ 'type' ] == 'conversation.response.done':
							self.usage = data[ 'usage' ]
						elif data[ 'type' ] == 'conversation.response.error':
							raise ValueError( data[ 'message' ] )
			else:
				with self.client.chat.stream( **self.request ) as stream:
					for event in stream:
						self.response = event.data.model_dump( mode='json' )
						fragment = self.capture_response( )
						if fragment:
							yield fragment
			self.response[ 'usage' ] = self.usage
			self.response[ 'choices' ] = [ { 'message': { 'role': 'assistant', 'content': [ { 'type': 'text', 'text': self.output_text } ] + self.sources, 'tool_calls': self.tool_calls } } ]

		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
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
			Read function calls from the latest generation.

		Returns:
			List[ Dict[ str, Any ] ]: Function calls.
		"""
		return self.tool_calls


	def get_sources( self ) -> List[ Dict[ str, Any ] ]:
		"""Return reference chunks from the current response.

		Purpose:
			Supply Boo with native grounding and tool references.

		Returns:
			List[ Dict[ str, Any ] ]: Provider source records.
		"""
		return self.sources

class Images( Mistral ):
	"""Analyze images with Mistral.

	Purpose:
		Construct vision messages from local image data and retain provider results.

	Attributes:
		images (Optional[ List[ str ] ]): Local image paths.
		generated_images (Optional[ List[ bytes ] ]): Downloaded generated images.
		file_id (Optional[ str ]): Generated image identifier.
		text (Optional[ str ]): Image analysis prompt.
		instruct (Optional[ str ]): System instructions.
		max_tokens (Optional[ int ]): Positive output token limit.
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
		output_text (Optional[ str ]): Visible text from the last generation.
		prompt (Optional[ str ]): Instructions for the model.
	"""

	images: Optional[ List[ str ] ]
	file_id: Optional[ str ]
	generated_images: Optional[ List[ bytes ] ]
	text: Optional[ str ]
	instruct: Optional[ str ]
	max_tokens: Optional[ int ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]
	output_text: Optional[ str ]
	prompt: Optional[ str ]

	def __init__( self, model: str='mistral-small-latest' ) -> None:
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
		self.file_id = None
		self.generated_images = [ ]
		self.text = None
		self.instruct = None
		self.max_tokens = 4096
		self.request = { }
		self.response = { }
		self.output_text = ''
		self.prompt = None

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return cfg.MISTRAL_GENERATION.copy( )

	@property
	def analysis_model_options( self ) -> List[ str ]:
		"""Return vision model choices.

		Purpose:
			Expose the models available to Boo's image analysis controls.

		Returns:
			List[ str ]: Vision model identifiers.
		"""
		return cfg.MISTRAL_ANALYSIS.copy( )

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
				blocks.append( { 'type': 'image_url', 'image_url': f'data:{mime};base64,{data}' } )
			return blocks
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Images'
			exception.method = 'build_image_input( self ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception from e

	def analyze( self, text: str, path: str | List[ str ], model: str, instruct: str='', max_tokens: int=4096 ) -> str:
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
			throw_if( 'model', model )
			if isinstance( path, list ):
				for image_path in path:
					throw_if( 'image_path', image_path )
					if not isinstance( image_path, str ):
						raise TypeError( 'path requires strings.' )
			elif not isinstance( path, str ):
				raise TypeError( 'path requires a string or list of strings.' )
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
				self.request[ 'messages' ].insert( 0, { 'role': 'system', 'content': self.instruct } )
			self.client = self.get_client( )
			self.response = self.client.chat.complete( **self.request ).model_dump( mode='json' )
			content = self.response[ 'choices' ][ 0 ][ 'message' ][ 'content' ] or ''
			self.output_text = content if isinstance( content, str ) else ''.join(
				block[ 'text' ] for block in content if block[ 'type' ] == 'text' )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Images'
			exception.method = 'analyze( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def generate( self, prompt: str, model: str ) -> bytes:
		"""Generate an image.

		Purpose:
			Invoke the Conversations image tool and retain all returned images.

		Args:
			prompt (str): Instructions for the model.
			model (str): Provider model identifier.

		Returns:
			bytes: Generated image bytes.

		Raises:
			Error: Image generation fails or no generated image is available.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.prompt = prompt
			self.model = model
			self.file_id = None
			self.generated_images = [ ]
			self.request = { 'model': self.model, 'inputs': self.prompt,
				'tools': [ { 'type': 'image_generation' } ] }
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.start(
				**self.request ).model_dump( mode='json' )
			parts = [ ]
			for output in self.response[ 'outputs' ]:
				if output.get( 'type' ) == 'message.output':
					content = output[ 'content' ]
					if isinstance( content, str ):
						parts.append( content )
					else:
						parts.extend( block[ 'text' ] for block in content if block[ 'type' ] == 'text' )
			self.output_text = ''.join( parts )
			return self.extract_image( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Images'
			exception.method = 'generate( self, **args ) -> bytes'
			Logger( ).write( exception )
			raise exception from e

	def extract_image( self ) -> bytes:
		"""Download the generated image.

		Purpose:
			Download every image artifact and return the first for compatibility.

		Returns:
			bytes: Generated image bytes.

		Raises:
			Error: The response has no generated image or its download fails.
		"""
		try:
			self.generated_images = [ ]
			self.client = self.get_client( )
			first_file_id = None
			for output in self.response.get( 'outputs', [ ] ):
				content = output.get( 'content' )
				if isinstance( content, list ):
					for block in content:
						if block.get( 'type' ) == 'tool_file' and \
								block.get( 'tool' ) == 'image_generation':
							self.file_id = block[ 'file_id' ]
							if first_file_id is None:
								first_file_id = self.file_id
							file = self.client.files.download( file_id=self.file_id )
							try:
								self.generated_images.append( file.read( ) )
							finally:
								file.close( )
			if not self.generated_images:
				raise ValueError( 'The conversation returned no generated image.' )
			self.file_id = first_file_id
			return self.generated_images[ 0 ]
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Images'
			exception.method = 'extract_image( self ) -> bytes'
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

class Embeddings( Mistral ):
	"""Embed text and code.

	Purpose:
		Produce one vector per input and retain the provider usage record.

	Attributes:
		text (Optional[ str | List[ str ] ]): Text or ordered inputs to embed.
		dimensions (Optional[ int ]): Optional positive embedding width.
		dtype (Optional[ str ]): Embedding output data type.
		format (Optional[ str ]): Numeric response encoding.
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
	"""

	text: Optional[ str | List[ str ] ]
	dimensions: Optional[ int ]
	dtype: Optional[ str ]
	format: Optional[ str ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]

	def __init__( self, model: str='mistral-embed' ) -> None:
		"""Initialize Embeddings state.

		Purpose:
			Prepare input and vector settings for the first embedding request.

		Args:
			model (str): Default provider model identifier.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.model = model
		self.text = ''
		self.dimensions = None
		self.dtype = None
		self.format = None
		self.request = { }
		self.response = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return cfg.MISTRAL_EMBEDDINGS.copy( )

	@property
	def encoding_options( self ) -> List[ str ]:
		"""List vector output data types.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Vector output data types.
		"""
		return [ 'float' ]

	@property
	def dimension_options( self ) -> List[ int ]:
		"""Return supported dimension bounds.

		Purpose:
			Expose zero for the default and the Codestral Embed maximum.

		Returns:
			List[ int ]: Dimension control bounds.
		"""
		return [ 0, 3072 ]

	def supports_dimensions( self, model: str ) -> bool:
		"""Determine whether the selected model supports variable dimensions.

		Purpose:
			Keep fixed-dimension text embeddings separate from Codestral Embed.

		Args:
			model (str): Provider model identifier.

		Returns:
			bool: True for Codestral Embed.
		"""
		try:
			throw_if( 'model', model )
			return model.startswith( 'codestral-embed' )
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Embeddings'
			exception.method = 'supports_dimensions( self, model: str ) -> bool'
			Logger( ).write( exception )
			raise exception from e

	def build_request( self ) -> Dict[ str, Any ]:
		"""Prepare embedding inputs.

		Purpose:
			Include dimensions only when explicitly supplied.

		Returns:
			Dict[ str, Any ]: Embedding request.
		"""
		self.request = { 'inputs': self.text, 'model': self.model, 'output_dtype': self.dtype, 'encoding_format': self.format }
		if self.dimensions is not None:
			self.request[ 'output_dimension' ] = self.dimensions
		return self.request

	def create( self, text: str | List[ str ], model: str='mistral-embed', dimensions: Optional[ int ]=None, dtype: str='float', format: str='' ) -> List[ float ] | List[ List[ float ] ]:
		"""Create embeddings.

		Purpose:
			Return one vector for a string or ordered vectors for a batch.

		Args:
			text (str | List[ str ]): Nonblank text or a list of nonblank inputs.
			model (str): Provider model identifier. Defaults to 'mistral-embed'.
			dimensions (Optional[ int ]): Optional positive embedding width. Defaults to None.
			dtype (str): Embedding output data type. Defaults to 'float'.
			format (str): Numeric response encoding; empty uses 'float'.

		Returns:
			List[ float ] | List[ List[ float ] ]: Vector or list of vectors.

		Raises:
			Error: The embedding inputs are invalid or the provider rejects the request.
		"""
		try:
			throw_if( 'text', text )
			if isinstance( text, list ):
				for input_text in text:
					throw_if( 'input_text', input_text )
					if not isinstance( input_text, str ):
						raise TypeError( 'text requires strings.' )
			elif not isinstance( text, str ):
				raise TypeError( 'text requires a string or list of strings.' )
			throw_if( 'model', model )
			if dimensions is not None and (type( dimensions ) is not int or dimensions <= 0):
				raise ValueError( 'dimensions must be a positive integer.' )
			if dimensions and (not self.supports_dimensions( model ) or dimensions > 3072):
				raise ValueError( 'Custom dimensions are supported by Codestral Embed up to 3072.' )
			if format and format not in self.encoding_options:
				raise ValueError( 'Boo requires the numeric float encoding.' )
			if dtype not in ( 'float', 'int8', 'uint8' ) or (dtype != 'float' and not model.startswith( 'codestral-embed' )):
				raise ValueError( 'Use float embeddings or supported unpacked Codestral data types.' )
			self.text = text
			self.model = model
			self.dimensions = dimensions
			self.dtype = dtype
			self.format = format or 'float'
			self.build_request( )
			self.client = self.get_client( )
			self.response = self.client.embeddings.create( **self.request ).model_dump( mode='json' )
			vectors = self.extract_embeddings( )
			return vectors[ 0 ] if isinstance( self.text, str ) else vectors
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Embeddings'
			exception.method = 'create( self, **args ) -> List[ float ] | List[ List[ float ] ]'
			Logger( ).write( exception )
			raise exception from e

	def extract_embeddings( self ) -> List[ List[ float ] ]:
		"""Read embedding vectors.

		Purpose:
			Preserve the provider order.

		Returns:
			List[ List[ float ] ]: Ordered embedding vectors.
		"""
		return [ item[ 'embedding' ] for item in sorted(
			self.response.get( 'data', [ ] ), key=lambda item: item[ 'index' ] ) ]

	def get_usage( self ) -> Dict[ str, Any ]:
		"""Read embedding usage.

		Purpose:
			Return provider token accounting.

		Returns:
			Dict[ str, Any ]: Usage metadata.
		"""
		return self.response.get( 'usage' ) or { }

class TTS( Mistral ):
	"""Generate speech from text.

	Purpose:
		Synthesize audio with an account voice and decode the returned audio data.

	Attributes:
		text (Optional[ str ]): Text to synthesize.
		file_path (Optional[ str ]): Optional destination for generated audio.
		voice (Optional[ str ]): Account voice identifier.
		format (Optional[ str ]): Audio output format.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
		request (Optional[ Dict[ str, Any ] ]): Current speech request.
		stream (Optional[ bool ]): Stream audio chunks.
		expressiveness (Optional[ float ]): Voice expressiveness from 1 to 4.
		voices (Optional[ List[ str ] ]): Cached account voice identifiers.
		stream_handler (Optional[ Callable[[bytes], None] ]): Optional audio chunk callback.
	"""

	text: Optional[ str ]
	file_path: Optional[ str ]
	voice: Optional[ str ]
	format: Optional[ str ]
	response: Optional[ Dict[ str, Any ] ]
	request: Optional[ Dict[ str, Any ] ]
	stream: Optional[ bool ]
	expressiveness: Optional[ float ]
	voices: Optional[ List[ str ] ]
	stream_handler: Optional[ Callable[[bytes], None] ]

	def __init__( self, model: str='voxtral-mini-tts-3-0' ) -> None:
		"""Initialize TTS state.

		Purpose:
			Initialize the speech input, voice and audio output settings.

		Args:
			model (str): Default provider model identifier.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.model = model
		self.text = None
		self.file_path = None
		self.voice = None
		self.format = None
		self.response = { }
		self.request = { }
		self.stream = False
		self.expressiveness = None
		self.voices = [ ]
		self.stream_handler = None

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return cfg.MISTRAL_TTS.copy( )

	@property
	def format_options( self ) -> List[ str ]:
		"""List audio formats.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Audio formats.
		"""
		return [ 'pcm', 'wav', 'mp3', 'flac', 'opus' ]

	@property
	def voice_options( self ) -> List[ str ]:
		"""List voice identifiers.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Voice identifiers.
		"""
		return self.voices.copy( )

	def list_voices( self ) -> List[ str ]:
		"""Discover account voices.

		Purpose:
			Read all pages of voice identifiers.

		Returns:
			List[ str ]: Available voice identifiers.

		Raises:
			Error: The provider cannot return the available voices.
		"""
		try:
			voices = [ ]
			self.client = self.get_client( )
			voices_api = self.client.audio.voices
			page = voices_api.search( )
			while page is not None:
				voices.extend( voice.id for voice in page.result.data )
				cursor = page.result.next_page_token
				if not cursor:
					break
				page = voices_api.search( page_token=cursor )
			self.voices = voices
			return self.voices.copy( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'TTS'
			exception.method = 'list_voices( self ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception from e

	def create_speech( self, text: str, model: str, voice: str, format: str='mp3', file_path: str='', stream: bool=False, expressiveness: Optional[ float ]=None, stream_handler: Optional[ Callable[[bytes], None] ]=None ) -> bytes:
		"""Synthesize speech.

		Purpose:
			Request an audio file using an account voice.

		Args:
			text (str): Input text.
			model (str): Provider model identifier.
			voice (str): Account voice identifier.
			format (str): Audio output format. Defaults to 'mp3'.
			file_path (str): Optional local output destination.
			stream (bool): Receive streamed audio chunks. Defaults to False.
			expressiveness (Optional[ float ]): Voice expressiveness from 1 to 4.
			stream_handler (Optional[ Callable[[bytes], None] ]): Receives each decoded streaming chunk.

		Returns:
			bytes: Decoded audio bytes.

		Raises:
			Error: The voice or format is invalid or synthesis fails.
		"""
		try:
			throw_if( 'text', text )
			throw_if( 'model', model )
			throw_if( 'voice', voice )
			if format not in self.format_options:
				raise ValueError( 'Unsupported audio format.' )
			if type( stream ) is not bool:
				raise TypeError( 'stream must be boolean.' )
			if expressiveness is not None and (type( expressiveness ) not in ( int, float ) or not 1 <= expressiveness <= 4):
				raise ValueError( 'Invalid expressiveness.' )
			if stream_handler is not None and (not stream or not callable( stream_handler )):
				raise ValueError( 'stream_handler requires streaming and a callable.' )
			self.stream = stream
			self.expressiveness = expressiveness
			self.stream_handler = stream_handler
			self.text = text
			self.model = model
			self.voice = voice
			self.format = format
			self.file_path = file_path
			self.client = self.get_client( )
			self.request = { 'input': self.text, 'model': self.model, 'voice_id': self.voice,
				'response_format': self.format, 'stream': self.stream }
			if self.expressiveness is not None:
				self.request[ 'expressiveness' ] = self.expressiveness
			if self.stream:
				chunks = [ ]
				self.response = { }
				with self.client.audio.speech.complete( **self.request ) as events:
					for event in events:
						if event.event == 'speech.audio.delta':
							chunk = base64.b64decode( event.data.audio_data, validate=True )
							chunks.append( chunk )
							if self.stream_handler is not None:
								self.stream_handler( chunk )
						elif event.event == 'speech.audio.done':
							self.response = event.data.model_dump( mode='json' )
						elif event.event == 'error':
							raise RuntimeError( 'Speech stream failed.' )
				audio = b''.join( chunks )
				self.response[ 'audio_data' ] = base64.b64encode( audio ).decode( 'ascii' )
			else:
				self.response = self.client.audio.speech.complete( **self.request ).model_dump( mode='json' )
				audio = self.extract_audio( )
			if self.file_path:
				Path( self.file_path ).write_bytes( audio )
			return audio
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'TTS'
			exception.method = 'create_speech( self, **args ) -> bytes'
			Logger( ).write( exception )
			raise exception from e

	def extract_audio( self ) -> bytes:
		"""Decode the last speech response.

		Purpose:
			Convert the Base64 payload to audio bytes.

		Returns:
			bytes: Audio file content.

		Raises:
			Error: The speech response has no valid Base64 audio payload.
		"""
		try:
			return base64.b64decode( self.response[ 'audio_data' ], validate=True )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'TTS'
			exception.method = 'extract_audio( self ) -> bytes'
			Logger( ).write( exception )
			raise exception from e

class Transcription( Mistral ):
	"""Transcribe local audio.

	Purpose:
		Process a local recording with the synchronous or streaming transcription endpoint.

	Attributes:
		path (Optional[ str ]): Local file path.
		language (Optional[ str ]): Optional transcription language code.
		temperature (Optional[ float ]): Optional sampling temperature.
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
	"""

	path: Optional[ str ]
	language: Optional[ str ]
	temperature: Optional[ float ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]

	def __init__( self, model: str='voxtral-mini-transcribe-3-0' ) -> None:
		"""Initialize Transcription state.

		Purpose:
			Prepare local recording and transcript fields.

		Args:
			model (str): Default provider model identifier.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.model = model
		self.path = None
		self.language = None
		self.temperature = None
		self.request = { }
		self.response = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return cfg.MISTRAL_TRANSCRIPTION.copy( )

	@property
	def mime_options( self ) -> List[ str ]:
		"""List common input media types.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Common input media types.
		"""
		return [ 'audio/mpeg', 'audio/wav', 'audio/flac', 'audio/ogg', 'audio/mp4', 'audio/webm' ]

	@property
	def language_options( self ) -> List[ str ]:
		"""List language presets including automatic detection.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Language presets including automatic detection.
		"""
		return [ 'auto', 'en', 'fr', 'es', 'de', 'it', 'pt', 'nl', 'hi', 'ar' ]

	def build_request( self ) -> Dict[ str, Any ]:
		"""Build a transcription upload.

		Purpose:
			Omit the language hint for automatic detection.

		Returns:
			Dict[ str, Any ]: Multipart request arguments.

		Raises:
			Error: The local recording cannot be read.
		"""
		try:
			source = Path( self.path )
			self.request = { 'model': self.model,
				'file': { 'file_name': source.name, 'content': source.read_bytes( ) } }
			if self.language not in ( '', 'auto' ):
				self.request[ 'language' ] = self.language
			if self.temperature is not None:
				self.request[ 'temperature' ] = self.temperature
			return self.request
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Transcription'
			exception.method = 'build_request( self ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def transcribe( self, path: str, model: str, language: str='', temperature: Optional[ float ]=None ) -> str:
		"""Transcribe an audio recording.

		Purpose:
			Preserve the full transcript and usage metadata.

		Args:
			path (str): Local file path.
			model (str): Provider model identifier.
			language (str): Language code; '' or 'auto' detects the language.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1.

		Returns:
			str: Transcribed text.

		Raises:
			Error: Reading the recording or requesting a transcript fails.
		"""
		try:
			throw_if( 'path', path )
			throw_if( 'model', model )
			if not isinstance( language, str ):
				raise TypeError( 'language must be a string.' )
			if temperature is not None and (type( temperature ) not in ( int, float ) or not 0 <= temperature <= 1):
				raise ValueError( 'Invalid temperature.' )
			self.temperature = temperature
			self.path = path
			self.model = model
			self.language = language
			self.build_request( )
			self.client = self.get_client( )
			self.response = self.client.audio.transcriptions.complete(
				**self.request ).model_dump( mode='json' )
			return self.response[ 'text' ]
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Transcription'
			exception.method = 'transcribe( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def transcribe_stream( self, path: str, model: str, language: str='', temperature: Optional[ float ]=None ) -> Iterator[ str ]:
		"""Stream transcription.

		Purpose:
			Yield text deltas and retain the final result.

		Args:
			path (str): Local file path.
			model (str): Provider model identifier.
			language (str): Language code; '' or 'auto' detects the language.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1.

		Returns:
			Iterator[ str ]: Incremental transcript fragments.

		Raises:
			Error: Reading the recording or streaming transcription fails.
		"""
		try:
			throw_if( 'path', path )
			throw_if( 'model', model )
			if not isinstance( language, str ):
				raise TypeError( 'language must be a string.' )
			if temperature is not None and (type( temperature ) not in ( int, float ) or not 0 <= temperature <= 1):
				raise ValueError( 'Invalid temperature.' )
			self.temperature = temperature
			self.path = path
			self.model = model
			self.language = language
			self.build_request( )
			self.response = { 'text': '' }
			self.client = self.get_client( )
			with self.client.audio.transcriptions.stream( **self.request ) as stream:
				for event in stream:
					if event.event == 'transcription.text.delta':
						self.response[ 'text' ] += event.data.text
						yield event.data.text
					elif event.event == 'transcription.language':
						self.response[ 'language' ] = event.data.audio_language
					elif event.event == 'transcription.segment':
						self.response.setdefault( 'segments', [ ] ).append( event.data.model_dump( mode='json' ) )
					elif event.event == 'transcription.done':
						result = event.data.model_dump( mode='json' )
						for key in ( 'text', 'language', 'segments' ):
							if not result.get( key ) and key in self.response:
								result[ key ] = self.response[ key ]
						self.response = result
					elif event.event == 'error':
						raise RuntimeError( 'Transcription stream failed.' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Transcription'
			exception.method = 'transcribe_stream( self, **args ) -> Iterator[ str ]'
			Logger( ).write( exception )
			raise exception from e

	def get_result( self ) -> Dict[ str, Any ]:
		"""Read transcription metadata.

		Purpose:
			Return the most recent transcript record.

		Returns:
			Dict[ str, Any ]: Transcript, language and usage when available.
		"""
		return self.response

class Files( Mistral ):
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
		max_tokens (Optional[ int ]): Output token limit; 0 uses the default.
		instruct (Optional[ str ]): System instructions.
		page (Optional[ int ]): Zero-based page number.
		page_size (Optional[ int ]): Positive number of records per page.
		purpose (Optional[ str ]): Intended use of the uploaded file.
		expiry (Optional[ int ]): Positive signed URL lifetime in hours.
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
	instruct: Optional[ str ]
	page: Optional[ int ]
	page_size: Optional[ int ]
	purpose: Optional[ str ]
	expiry: Optional[ int ]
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
		self.instruct = ''
		self.page = 0
		self.page_size = 100
		self.purpose = None
		self.expiry = 24
		self.result = None

	@property
	def model_options( self ) -> List[ str ]:
		"""Return document question model choices.

		Purpose:
			Expose the same document-capable models used by the text wrapper.

		Returns:
			List[ str ]: Supported model identifiers.
		"""
		return cfg.MISTRAL_MODELS.copy( )

	def upload( self, path: str, purpose: str='ocr' ) -> Dict[ str, Any ]:
		"""Upload a local file.

		Purpose:
			Return the provider metadata and new identifier.

		Args:
			path (str): Local file path.
			purpose (str): Intended use of the uploaded file. Defaults to 'ocr'.

		Returns:
			Dict[ str, Any ]: Uploaded file metadata.

		Raises:
			Error: The file cannot be read or the provider rejects the upload.
		"""
		try:
			throw_if( 'path', path )
			throw_if( 'purpose', purpose )
			if purpose not in ( 'ocr', 'fine-tune', 'batch', 'agentic_safety' ):
				raise ValueError( 'Unsupported file purpose.' )
			self.path = path
			self.purpose = purpose
			source = Path( self.path )
			self.request = { 'file': { 'file_name': source.name,
				'content': source.read_bytes( ) }, 'purpose': self.purpose }
			self.client = self.get_client( )
			self.result = self.client.files.upload( **self.request ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'upload( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, page: int=0, page_size: int=100 ) -> Dict[ str, Any ]:
		"""List files.

		Purpose:
			Return one page with provider pagination metadata.

		Args:
			page (int): Zero-based page number. Defaults to 0.
			page_size (int): Positive number of records per page. Defaults to 100.

		Returns:
			Dict[ str, Any ]: File listing and pagination metadata.

		Raises:
			Error: The provider cannot return the requested records.
		"""
		try:
			if type( page ) is not int or page < 0:
				raise ValueError( 'Invalid page.' )
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			self.page = page
			self.page_size = page_size
			self.client = self.get_client( )
			self.result = self.client.files.list( page=self.page,
				page_size=self.page_size ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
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
			self.result = self.client.files.retrieve( file_id=self.file_id ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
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
			self.result = self.client.files.delete( file_id=self.file_id ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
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
			file = self.client.files.download( file_id=self.file_id )
			try:
				return file.read( )
			finally:
				file.close( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'download( self, **args ) -> bytes'
			Logger( ).write( exception )
			raise exception from e

	def get_signed_url( self, file_id: str, expiry: int=24 ) -> str:
		"""Request temporary file access.

		Purpose:
			Generate a time-limited download URL.

		Args:
			file_id (str): Provider file identifier.
			expiry (int): Positive signed URL lifetime in hours. Defaults to 24.

		Returns:
			str: Signed URL.

		Raises:
			Error: The file identifier or expiry is invalid or URL generation fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if type( expiry ) is not int or expiry < 1:
				raise ValueError( 'Invalid expiry.' )
			self.file_id = file_id
			self.expiry = expiry
			self.client = self.get_client( )
			return self.client.files.get_signed_url( file_id=self.file_id, expiry=self.expiry ).url
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'get_signed_url( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def extract( self, file_id: str, model: str=cfg.MISTRAL_OCR[ 0 ] ) -> str:
		"""Extract uploaded document text.

		Purpose:
			Use Mistral OCR to return document Markdown for Boo's Files workflow.

		Args:
			file_id (str): Uploaded OCR-compatible file identifier.
			model (str): OCR model identifier.

		Returns:
			str: Recognized document text.
		"""
		try:
			throw_if( 'file_id', file_id )
			throw_if( 'model', model )
			self.file_id = file_id
			self.model = model
			self.client = self.get_client( )
			ocr = OCR( )
			ocr.client = self.client
			self.response = ocr.process( self.file_id, model=self.model )
			self.output_text = ocr.extract_text( )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'extract( self, **args ) -> str'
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
			metadata = self.client.files.retrieve( file_id=self.file_id )
			suffix = Path( metadata.filename ).suffix.lower( ).lstrip( '.' )
			if suffix == 'pdf' or suffix in ( 'jpg', 'jpeg', 'png', 'webp', 'gif' ):
				url = self.client.files.get_signed_url( file_id=self.file_id ).url
				if suffix == 'pdf':
					return { 'type': 'document_url', 'document_url': url }
				return { 'type': 'image_url', 'image_url': url }
			if suffix in cfg.TEXT_TYPES:
				file = self.client.files.download( file_id=self.file_id )
				try:
					return { 'type': 'text', 'text': file.read( ).decode( 'utf-8' ) }
				finally:
					file.close( )
			if suffix in ( 'docx', 'pptx', 'xlsx' ):
				ocr = OCR( )
				ocr.client = self.client
				ocr.process( self.file_id )
				return { 'type': 'text', 'text': ocr.extract_text( ) }
			raise ValueError( 'Unsupported file format for document questions.' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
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
			self.client = self.get_client( )
			blocks = [ ]
			for item in self.file_ids:
				self.file_id = item
				blocks.append( self.build_document_block( ) )
			blocks.append( { 'type': 'text', 'text': self.prompt } )
			self.request = { 'model': self.model, 'max_tokens': self.max_tokens,
				'messages': [ { 'role': 'user', 'content': blocks } ] }
			if self.instruct:
				self.request[ 'messages' ].insert( 0, { 'role': 'system', 'content': self.instruct } )
			self.response = self.client.chat.complete( **self.request ).model_dump( mode='json' )
			content = self.response[ 'choices' ][ 0 ][ 'message' ][ 'content' ] or ''
			self.output_text = content if isinstance( content, str ) else ''.join(
				block[ 'text' ] for block in content if block[ 'type' ] == 'text' )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'answer( self ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def summarize( self, file_id: str, model: str, max_tokens: int=4096, instruct: str='' ) -> str:
		"""Summarize a document.

		Purpose:
			Request a summary of the selected file.

		Args:
			file_id (str): Provider file identifier.
			model (str): Provider model identifier.
			max_tokens (int): Output token limit; 0 uses the default. Defaults to 4096.
			instruct (str): Optional system instructions.

		Returns:
			str: Document summary.

		Raises:
			Error: The document is unavailable or generation fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 0:
				raise ValueError( 'Invalid max_tokens.' )
			self.file_id = file_id
			self.model = model
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			self.max_tokens = max_tokens or 4096
			self.instruct = instruct
			self.file_ids = [ self.file_id ]
			self.prompt = 'Summarize the selected document.'
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'summarize( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def search( self, file_id: str, query: str, model: str, max_tokens: int=4096, instruct: str='' ) -> str:
		"""Query a document.

		Purpose:
			Answer a question using one uploaded document.

		Args:
			file_id (str): Provider file identifier.
			query (str): Question to answer.
			model (str): Provider model identifier.
			max_tokens (int): Output token limit; 0 uses the default. Defaults to 4096.
			instruct (str): Optional system instructions.

		Returns:
			str: Document answer.

		Raises:
			Error: The query or identifier is invalid or retrieval fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			throw_if( 'query', query )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 0:
				raise ValueError( 'Invalid max_tokens.' )
			self.file_id = file_id
			self.query = query
			self.model = model
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			self.max_tokens = max_tokens or 4096
			self.instruct = instruct
			self.file_ids = [ self.file_id ]
			self.prompt = self.query
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'search( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def survey( self, file_ids: List[ str ], prompt: str, model: str, max_tokens: int=4096, instruct: str='' ) -> str:
		"""Survey multiple documents.

		Purpose:
			Analyze all supplied documents in one request.

		Args:
			file_ids (List[ str ]): Uploaded document identifiers.
			prompt (str): Instructions for the model.
			model (str): Provider model identifier.
			max_tokens (int): Output token limit; 0 uses the default. Defaults to 4096.
			instruct (str): Optional system instructions.

		Returns:
			str: Cross-document answer.

		Raises:
			Error: The resource list is invalid or the provider cannot answer the question.
		"""
		try:
			throw_if( 'file_ids', file_ids )
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( file_ids, list ):
				raise TypeError( 'file_ids requires a list.' )
			for file_id in file_ids:
				throw_if( 'file_id', file_id )
				if not isinstance( file_id, str ):
					raise TypeError( 'file_ids requires string identifiers.' )
			if type( max_tokens ) is not int or max_tokens < 0:
				raise ValueError( 'Invalid max_tokens.' )
			self.file_ids = file_ids
			self.prompt = prompt
			self.model = model
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			self.max_tokens = max_tokens or 4096
			self.instruct = instruct
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'survey( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e


	def get_usage( self ) -> Dict[ str, Any ]:
		"""Return document processing usage.

		Purpose:
			Expose usage metadata from the latest answer.

		Returns:
			Dict[ str, Any ]: Native provider usage.
		"""
		return self.response.get( 'usage', { } )

class OCR( Mistral ):
	"""Process uploaded documents.

	Purpose:
		Extract page content, images, tables and optional structured annotations.

	Attributes:
		file_id (Optional[ str ]): Provider file identifier.
		include_images (Optional[ bool ]): Include embedded image data.
		table_format (Optional[ str ]): Table representation, markdown or html.
		schema (Optional[ Dict[ str, Any ] ]): Optional JSON schema for document annotations.
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
	"""

	file_id: Optional[ str ]
	include_images: Optional[ bool ]
	table_format: Optional[ str ]
	schema: Optional[ Dict[ str, Any ] ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]

	def __init__( self, model: str='mistral-ocr-latest' ) -> None:
		"""Initialize OCR state.

		Purpose:
			Initialize document, table, image and annotation settings.

		Args:
			model (str): Default provider model identifier.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.model = model
		self.file_id = None
		self.include_images = False
		self.table_format = None
		self.schema = None
		self.request = { }
		self.response = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return cfg.MISTRAL_OCR.copy( )

	def process( self, file_id: str, model: str='mistral-ocr-latest', include_images: bool=False, table_format: str='markdown', schema: Optional[ Dict[ str, Any ] ]=None ) -> Dict[ str, Any ]:
		"""Run optical character recognition.

		Purpose:
			Submit an uploaded file with optional structured annotation instructions.

		Args:
			file_id (str): Provider file identifier.
			model (str): Provider model identifier. Defaults to 'mistral-ocr-latest'.
			include_images (bool): Include embedded image data. Defaults to False.
			table_format (str): Table representation, markdown or html. Defaults to 'markdown'.
			schema (Optional[ Dict[ str, Any ] ]): Optional JSON schema for document annotations. Defaults to None.

		Returns:
			Dict[ str, Any ]: OCR pages and document metadata.

		Raises:
			Error: The input or annotation schema is invalid or recognition fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			throw_if( 'model', model )
			if not isinstance( include_images, bool ):
				raise TypeError( 'include_images must be boolean.' )
			if schema is not None and (not isinstance( schema, dict ) or not schema):
				raise ValueError( 'A nonempty annotation schema is required.' )
			if table_format not in ( 'markdown', 'html' ):
				raise ValueError( 'Unsupported table format.' )
			self.file_id = file_id
			self.model = model
			self.include_images = include_images
			self.table_format = table_format
			self.schema = schema
			self.request = { 'model': self.model, 'document': { 'type': 'file', 'file_id': self.file_id },
				'include_image_base64': self.include_images, 'table_format': self.table_format }
			if self.schema is not None:
				self.request[ 'document_annotation_format' ] = { 'type': 'json_schema',
					'json_schema': { 'name': 'document', 'schema': self.schema } }
			self.client = self.get_client( )
			self.response = self.client.ocr.process( **self.request ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'OCR'
			exception.method = 'process( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def get_pages( self ) -> List[ Dict[ str, Any ] ]:
		"""Read OCR pages.

		Purpose:
			Preserve page order and page metadata.

		Returns:
			List[ Dict[ str, Any ] ]: OCR page records.
		"""
		return self.response.get( 'pages', [ ] )

	def extract_text( self ) -> str:
		"""Read recognized text.

		Purpose:
			Join Markdown pages in document order.

		Returns:
			str: Recognized Markdown.
		"""
		return '\n\n'.join( page[ 'markdown' ] for page in self.get_pages( ) )

	def extract_images( self ) -> List[ Dict[ str, Any ] ]:
		"""Collect images.

		Purpose:
			Flatten the page-level records.

		Returns:
			List[ Dict[ str, Any ] ]: Extracted images.
		"""
		return [ item for page in self.get_pages( ) for item in page.get( 'images' ) or [ ] ]

	def extract_tables( self ) -> List[ Dict[ str, Any ] ]:
		"""Collect tables.

		Purpose:
			Flatten the page-level records.

		Returns:
			List[ Dict[ str, Any ] ]: Extracted tables.
		"""
		return [ item for page in self.get_pages( ) for item in page.get( 'tables' ) or [ ] ]

	def extract_annotations( self ) -> Optional[ str ]:
		"""Read document annotations.

		Purpose:
			Preserve the provider JSON string.

		Returns:
			Optional[ str ]: Annotation JSON when requested.
		"""
		return self.response.get( 'document_annotation' )

class Libraries( Mistral ):
	"""Manage Mistral document libraries.

	Purpose:
		Manage indexed documents and query selected libraries through Conversations.

	Attributes:
		library_id (Optional[ str ]): Library identifier.
		library_ids (Optional[ List[ str ] ]): Library identifiers.
		document_id (Optional[ str ]): Indexed document identifier.
		name (Optional[ str ]): Resource name.
		description (Optional[ str ]): Library description.
		page_token (Optional[ str ]): Library continuation cursor.
		page (Optional[ int ]): Zero-based document page number.
		page_size (Optional[ int ]): Positive number of records per page.
		path (Optional[ str ]): Local file path.
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
		query (Optional[ str ]): Question to answer.
		output_text (Optional[ str ]): Visible text from the last generation.
		result (Optional[ Dict[ str, Any ] ]): Latest successful resource-management result.
		instruct (Optional[ str ]): System instructions.
		max_tokens (Optional[ int ]): Output token limit; 0 uses the provider default.
		sources (Optional[ List[ Dict[ str, Any ] ] ]): Native grounding references.
	"""

	library_id: Optional[ str ]
	library_ids: Optional[ List[ str ] ]
	document_id: Optional[ str ]
	name: Optional[ str ]
	description: Optional[ str ]
	page_token: Optional[ str ]
	page: Optional[ int ]
	page_size: Optional[ int ]
	path: Optional[ str ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]
	query: Optional[ str ]
	output_text: Optional[ str ]

	result: Optional[ Dict[ str, Any ] ]
	instruct: Optional[ str ]
	max_tokens: Optional[ int ]
	sources: Optional[ List[ Dict[ str, Any ] ] ]

	def __init__( self ) -> None:
		"""Initialize Libraries state.

		Purpose:
			Prepare library selection, paging and indexed document query fields.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.library_id = None
		self.library_ids = [ ]
		self.document_id = None
		self.name = None
		self.description = None
		self.page_token = None
		self.page = 0
		self.page_size = 100
		self.path = None
		self.request = { }
		self.response = { }
		self.query = None
		self.output_text = ''
		self.result = None
		self.instruct = ''
		self.max_tokens = 0
		self.sources = [ ]

	@property
	def model_options( self ) -> List[ str ]:
		"""Return library query models.

		Purpose:
			Expose local model choices for document retrieval.

		Returns:
			List[ str ]: Suggested model identifiers.
		"""
		return cfg.MISTRAL_MODELS.copy( )

	def create( self, name: str, description: str='' ) -> Dict[ str, Any ]:
		"""Create a document library.

		Purpose:
			Allocate a library with the supplied name and description.

		Args:
			name (str): Resource name.
			description (str): Library description. Defaults to ''.

		Returns:
			Dict[ str, Any ]: Created library metadata.

		Raises:
			Error: Library creation fails or the name is invalid.
		"""
		try:
			throw_if( 'name', name )
			if not isinstance( description, str ):
				raise TypeError( 'description must be a string.' )
			self.name = name
			self.description = description
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.create( name=self.name,
				description=self.description ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'create( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, page_token: str='', page_size: int=100 ) -> Dict[ str, Any ]:
		"""List libraries.

		Purpose:
			Read a page of accessible libraries.

		Args:
			page_token (str): Cursor from next_page_token, empty for the first page.
			page_size (int): Positive number of records per page. Defaults to 100.

		Returns:
			Dict[ str, Any ]: Library records and pagination metadata.

		Raises:
			Error: The provider cannot return the requested records.
		"""
		try:
			if page_token != '':
				throw_if( 'page_token', page_token )
				if not isinstance( page_token, str ):
					raise TypeError( 'page_token must be a string.' )
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			self.page_token = page_token
			self.page_size = page_size
			self.request = { 'page_size': self.page_size }
			if self.page_token:
				self.request[ 'page_token' ] = self.page_token
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.list( **self.request ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'list( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, library_id: str ) -> Dict[ str, Any ]:
		"""Retrieve a library.

		Purpose:
			Look up the selected library by identifier.

		Args:
			library_id (str): Library identifier.

		Returns:
			Dict[ str, Any ]: Library metadata.

		Raises:
			Error: The identifier is invalid or the provider cannot retrieve the record.
		"""
		try:
			throw_if( 'library_id', library_id )
			self.library_id = library_id
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.get( library_id=self.library_id ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def update( self, library_id: str, name: str, description: str='' ) -> Dict[ str, Any ]:
		"""Update a library.

		Purpose:
			Set the library name and description.

		Args:
			library_id (str): Library identifier.
			name (str): Resource name.
			description (str): Library description.

		Returns:
			Dict[ str, Any ]: Updated library metadata.

		Raises:
			Error: The library settings are invalid or the update fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			throw_if( 'name', name )
			if not isinstance( description, str ):
				raise TypeError( 'description must be a string.' )
			self.library_id = library_id
			self.name = name
			self.description = description
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.update( library_id=self.library_id,
				name=self.name, description=self.description ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'update( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def delete( self, library_id: str ) -> Dict[ str, Any ]:
		"""Delete a library.

		Purpose:
			Remove the selected library from the account.

		Args:
			library_id (str): Library identifier.

		Returns:
			Dict[ str, Any ]: Deleted library metadata or an empty dictionary for HTTP 204.

		Raises:
			Error: The identifier is invalid or the provider rejects deletion.
		"""
		try:
			throw_if( 'library_id', library_id )
			self.library_id = library_id
			self.client = self.get_client( )
			result = self.client.beta.libraries.delete( library_id=self.library_id )
			self.result = result.model_dump( mode='json' ) if result is not None else { }
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'delete( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list_documents( self, library_id: str, page: int=0, page_size: int=100 ) -> Dict[ str, Any ]:
		"""List indexed documents.

		Purpose:
			Read a page of documents from the selected library.

		Args:
			library_id (str): Library identifier.
			page (int): Zero-based page number. Defaults to 0.
			page_size (int): Positive number of records per page. Defaults to 100.

		Returns:
			Dict[ str, Any ]: Document records and pagination metadata.

		Raises:
			Error: The pagination settings are invalid or the library is unavailable.
		"""
		try:
			throw_if( 'library_id', library_id )
			if type( page ) is not int or page < 0:
				raise ValueError( 'Invalid page.' )
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			self.library_id = library_id
			self.page = page
			self.page_size = page_size
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.documents.list( library_id=self.library_id,
				page=self.page, page_size=self.page_size ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'list_documents( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve_document( self, library_id: str, document_id: str ) -> Dict[ str, Any ]:
		"""Retrieve a library document.

		Purpose:
			Look up document metadata and processing status.

		Args:
			library_id (str): Library identifier.
			document_id (str): Indexed document identifier.

		Returns:
			Dict[ str, Any ]: Document metadata.

		Raises:
			Error: The document cannot be retrieved from the selected library.
		"""
		try:
			throw_if( 'library_id', library_id )
			throw_if( 'document_id', document_id )
			self.library_id = library_id
			self.document_id = document_id
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.documents.get( library_id=self.library_id,
				document_id=self.document_id ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'retrieve_document( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def delete_document( self, library_id: str, document_id: str ) -> bool:
		"""Delete a library document.

		Purpose:
			Remove the selected document from the index.

		Args:
			library_id (str): Library identifier.
			document_id (str): Indexed document identifier.

		Returns:
			bool: True on successful deletion.

		Raises:
			Error: The document cannot be deleted from the selected library.
		"""
		try:
			throw_if( 'library_id', library_id )
			throw_if( 'document_id', document_id )
			self.library_id = library_id
			self.document_id = document_id
			self.client = self.get_client( )
			self.client.beta.libraries.documents.delete( library_id=self.library_id,
				document_id=self.document_id )
			return True
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'delete_document( self, **args ) -> bool'
			Logger( ).write( exception )
			raise exception from e

	def add_document( self, library_id: str, path: str ) -> Dict[ str, Any ]:
		"""Upload a library document.

		Purpose:
			Submit the source for indexing in the selected library.

		Args:
			library_id (str): Library identifier.
			path (str): Local file path.

		Returns:
			Dict[ str, Any ]: Document metadata including processing status.

		Raises:
			Error: The document cannot be read or indexing submission fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			throw_if( 'path', path )
			self.library_id = library_id
			self.path = path
			source = Path( self.path )
			self.request = { 'library_id': self.library_id, 'file': { 'file_name': source.name,
				'content': source.read_bytes( ) } }
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.documents.upload(
				**self.request ).model_dump( mode='json' )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'add_document( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def answer( self ) -> str:
		"""Query indexed documents.

		Purpose:
			Run the document library tool and retain the conversation outputs.

		Returns:
			str: Visible answer from the conversation.

		Raises:
			Error: The provider cannot answer the question using the selected resources.
		"""
		try:
			self.request = { 'model': self.model, 'inputs': self.query,
				'tools': [ { 'type': 'document_library', 'library_ids': self.library_ids } ] }
			if self.instruct:
				self.request[ 'instructions' ] = self.instruct
			if self.max_tokens:
				self.request[ 'completion_args' ] = { 'max_tokens': self.max_tokens }
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.start(
				**self.request ).model_dump( mode='json' )
			parts = [ ]
			self.sources = [ ]
			for output in self.response[ 'outputs' ]:
				if output.get( 'type' ) == 'message.output':
					content = output[ 'content' ]
					if isinstance( content, str ):
						parts.append( content )
					else:
						parts.extend( block[ 'text' ] for block in content if block[ 'type' ] == 'text' )
						self.sources.extend( block for block in content if block[ 'type' ] in
							( 'reference', 'tool_reference' ) )
			self.output_text = ''.join( parts )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'answer( self ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def search( self, library_id: str, query: str, model: str, max_tokens: int=0, instruct: str='' ) -> str:
		"""Search one library.

		Purpose:
			Restrict retrieval to the specified library.

		Args:
			library_id (str): Library identifier.
			query (str): Question to answer.
			model (str): Provider model identifier.
			max_tokens (int): Output limit; 0 uses the provider default.
			instruct (str): Optional system instructions.

		Returns:
			str: Generated answer.

		Raises:
			Error: The query or identifier is invalid or retrieval fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			throw_if( 'query', query )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 0:
				raise ValueError( 'Invalid max_tokens.' )
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			self.max_tokens = max_tokens
			self.instruct = instruct
			self.library_id = library_id
			self.query = query
			self.model = model
			self.library_ids = [ self.library_id ]
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'search( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def survey( self, library_ids: List[ str ], query: str, model: str, max_tokens: int=0, instruct: str='' ) -> str:
		"""Survey multiple libraries.

		Purpose:
			Query the specified libraries together.

		Args:
			library_ids (List[ str ]): Library identifiers.
			query (str): Question to answer.
			model (str): Provider model identifier.
			max_tokens (int): Output limit; 0 uses the provider default.
			instruct (str): Optional system instructions.

		Returns:
			str: Generated answer.

		Raises:
			Error: The resource list is invalid or the provider cannot answer the question.
		"""
		try:
			throw_if( 'library_ids', library_ids )
			throw_if( 'query', query )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 0:
				raise ValueError( 'Invalid max_tokens.' )
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			self.max_tokens = max_tokens
			self.instruct = instruct
			if not isinstance( library_ids, list ):
				raise TypeError( 'library_ids requires a list.' )
			for library_id in library_ids:
				throw_if( 'library_id', library_id )
				if not isinstance( library_id, str ):
					raise TypeError( 'library_ids requires string identifiers.' )
			self.library_ids = library_ids
			self.query = query
			self.model = model
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Libraries'
			exception.method = 'survey( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def get_sources( self ) -> List[ Dict[ str, Any ] ]:
		"""Return native library grounding references.

		Purpose:
			Expose citations without inventing search scores or results.

		Returns:
			List[ Dict[ str, Any ] ]: Provider reference records.
		"""
		return self.sources

	def get_usage( self ) -> Dict[ str, Any ]:
		"""Return conversation usage.

		Purpose:
			Expose token usage from the latest library answer.

		Returns:
			Dict[ str, Any ]: Native usage metadata.
		"""
		return self.response.get( 'usage', { } )
