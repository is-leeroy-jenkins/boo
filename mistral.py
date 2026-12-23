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
		tool_calls (Optional[ List[ Dict[ str, Any ] ] ]): Tool requests in provider format.
		prompt (Optional[ str ]): Latest user input.
		instruct (Optional[ str ]): System instructions.
		history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages including tool results.
		tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions.
		format (Optional[ Dict[ str, Any ] ]): Output JSON schema.
		reasoning (Optional[ str ]): Requested thinking mode or effort.
		max_tokens (Optional[ int ]): Maximum output length.
		temperature (Optional[ float ]): Optional sampling temperature.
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
	prompt: Optional[ str ]
	instruct: Optional[ str ]
	history: Optional[ List[ Dict[ str, Any ] ] ]
	tools: Optional[ List[ Dict[ str, Any ] ] ]
	format: Optional[ Dict[ str, Any ] ]
	reasoning: Optional[ str ]
	max_tokens: Optional[ int ]
	temperature: Optional[ float ]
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

	def __init__( self, model: str = 'mistral-small-latest' ) -> None:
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
		self.temperature = None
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

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return [ 'mistral-small-latest', 'mistral-medium-latest', 'mistral-large-latest' ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Return supported reasoning options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported reasoning options.
		"""
		return [ 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max' ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Return supported tool options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported tool options.
		"""
		return [ 'function' ]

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
		if self.format == { 'type': 'json_object' }:
			return self.format
		return { 'type': 'json_schema', 'json_schema': { 'name': 'response', 'schema': self.format, 'strict': True } }

	def build_tools( self ) -> List[ Dict[ str, Any ] ]:
		"""Return native tool definitions.

		Purpose:
			Copy the tool list so later additions do not change a prepared request.

		Returns:
			List[ Dict[ str, Any ] ]: Native tool definitions.
		"""
		return self.tools.copy( )

	def build_request( self ) -> Dict[ str, Any ]:
		"""Return SDK generation arguments.

		Purpose:
			Include only selected settings and discard prior response state.

		Returns:
			Dict[ str, Any ]: SDK arguments for the current turn.
		"""
		self.request = { 'model': self.model, 'messages': self.build_input( ), 'max_tokens': self.max_tokens }
		if self.tools:
			self.request[ 'tools' ] = self.build_tools( )
		if self.temperature is not None:
			self.request[ 'temperature' ] = self.temperature
		if self.top_p is not None:
			self.request[ 'top_p' ] = self.top_p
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
		self.response = { }
		self.output_text = ''
		self.tool_calls = [ ]
		self.usage = { }
		return self.request

	def count_tokens( self, prompt: str, model: str, instruct: str = '' ) -> int:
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

	def create_response( self, prompt: str, model: str, instruct: str = '' ) -> Dict[ str, Any ]:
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
			self.usage = self.response.get( 'usage' ) or { }
			items = self.response.get( 'output' ) or [ ]
			self.tool_calls = [ item for item in items if item.get( 'type' ) == 'function_call' ]
			self.output_text = ''.join( block[ 'text' ] for item in items if item.get( 'type' ) == 'message' for block in item[ 'content' ] if block.get( 'type' ) == 'output_text' )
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

	def configure_options( self, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] | str ] = None, tools: Optional[ List[ Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, temperature: Optional[ float ] = None, top_p: Optional[ float ] = None, model: Optional[ str ] = None, tool_choice: Optional[ str | Dict[ str, Any ] ] = None, stop_sequences: Optional[ List[ str ] ] = None, parallel_tool_calls: Optional[ bool ] = None, random_seed: Optional[ int ] = None, context: Optional[ List[ Dict[ str, Any ] ] ] = None, response_schema: Optional[ Dict[ str, Any ] ] = None ) -> None:
		"""Configure generation options for the selected model.

		Purpose:
			Check local options and message shapes before storing settings for the selected model.

		Args:
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] | str ]): Native schema, format selection, or None.
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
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
				elif format == 'json_object':
					format = { 'type': 'json_object' }
				else:
					raise ValueError( 'Unsupported response format.' )
			if format is not None and (not isinstance( format, dict ) or not format):
				raise ValueError( 'format must be a nonempty JSON schema.' )
			for items in (tools, history):
				if items is not None and (not isinstance( items, list ) or any( not isinstance( item, dict ) for item in items )):
					raise TypeError( 'tools and history must be lists of dictionaries.' )
			for value in (temperature, top_p):
				if value is not None and (type( value ) not in (int, float) or not 0 <= value <= 1):
					raise ValueError( 'temperature and top_p must be numbers between 0 and 1.' )
			if stop_sequences is not None:
				if not isinstance( stop_sequences, list ):
					raise TypeError( 'stop_sequences requires a list.' )
				if any( not isinstance( sequence, str ) or sequence == '' for sequence in stop_sequences ):
					raise ValueError( 'Stop sequences must be nonempty strings.' )
			if random_seed is not None and (type( random_seed ) is not int or random_seed < 0):
				raise ValueError( 'random_seed must be a nonnegative integer.' )
			if parallel_tool_calls is not None and not isinstance( parallel_tool_calls, bool ):
				raise TypeError( 'parallel_tool_calls must be a boolean.' )
			if tool_choice == '':
				tool_choice = None
			if tool_choice is not None and not isinstance( tool_choice, dict ) and tool_choice not in self.choice_options:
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
		content = message.get( 'content' ) or ''
		if isinstance( content, list ):
			content = ''.join( block[ 'text' ] for block in content if block.get( 'type' ) == 'text' )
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

	def generate_text( self, prompt: str, model: str, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] | str ] = None, tools: Optional[ List[ Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, temperature: Optional[ float ] = None, top_p: Optional[ float ] = None, tool_choice: Optional[ str | Dict[ str, Any ] ] = None, stop_sequences: Optional[ List[ str ] ] = None, parallel_tool_calls: Optional[ bool ] = None, random_seed: Optional[ int ] = None, stream: bool = False, context: Optional[ List[ Dict[ str, Any ] ] ] = None, stream_handler: Optional[ Callable[ [ str ], None ] ] = None, response_schema: Optional[ Dict[ str, Any ] ] = None ) -> str:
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
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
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
				for fragment in self.generate_text_stream( prompt, model, instruct, max_tokens, reasoning, format, tools, history, temperature, top_p, tool_choice, stop_sequences, parallel_tool_calls, random_seed, context=context, response_schema=response_schema ):
					if stream_handler is not None:
						stream_handler( fragment )
				return self.output_text

			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.configure_options( instruct, max_tokens, reasoning, format, tools, history, temperature, top_p,
				model=model, tool_choice=tool_choice, stop_sequences=stop_sequences,
				parallel_tool_calls=parallel_tool_calls, random_seed=random_seed, context=context, response_schema=response_schema )
			self.prompt = prompt
			self.stream = False
			self.build_request( )
			self.client = self.get_client( )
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

	def generate_text_stream( self, prompt: str, model: str, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] | str ] = None, tools: Optional[ List[ Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, temperature: Optional[ float ] = None, top_p: Optional[ float ] = None, tool_choice: Optional[ str | Dict[ str, Any ] ] = None, stop_sequences: Optional[ List[ str ] ] = None, parallel_tool_calls: Optional[ bool ] = None, random_seed: Optional[ int ] = None, context: Optional[ List[ Dict[ str, Any ] ] ] = None, response_schema: Optional[ Dict[ str, Any ] ] = None ) -> Iterator[ str ]:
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
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.
			tool_choice (Optional[ str | Dict[ str, Any ] ]): Native tool selection policy. Defaults to None.
			stop_sequences (Optional[ List[ str ] ]): Stop sequences for generation. Defaults to None.
			parallel_tool_calls (Optional[ bool ]): Allow concurrent function calls. Defaults to None.
			random_seed (Optional[ int ]): Nonnegative sampling seed. Defaults to None.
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
			self.configure_options( instruct, max_tokens, reasoning, format, tools, history, temperature, top_p,
				model=model, tool_choice=tool_choice, stop_sequences=stop_sequences,
				parallel_tool_calls=parallel_tool_calls, random_seed=random_seed, context=context, response_schema=response_schema )
			self.prompt = prompt
			self.stream = True
			self.build_request( )
			self.client = self.get_client( )
			with self.client.chat.stream( **self.request ) as stream:
				for event in stream:
					self.response = event.data.model_dump( mode='json' )
					fragment = self.capture_response( )
					if fragment:
						yield fragment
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

class Images( Mistral ):
	"""Analyze images with Mistral.

	Purpose:
		Construct vision messages from local image data and retain provider results.

	Attributes:
		images (Optional[ List[ str ] ]): Local image paths.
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
	text: Optional[ str ]
	instruct: Optional[ str ]
	max_tokens: Optional[ int ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]
	output_text: Optional[ str ]
	prompt: Optional[ str ]

	def __init__( self, model: str = 'mistral-small-latest' ) -> None:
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
		return [ 'mistral-small-latest', 'mistral-medium-latest', 'mistral-large-latest' ]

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
				self.request[ 'messages' ].insert( 0, { 'role': 'system', 'content': self.instruct } )
			self.client = self.get_client( )
			self.response = self.client.chat.complete( **self.request ).model_dump( mode='json' )
			content = self.response[ 'choices' ][ 0 ][ 'message' ][ 'content' ] or ''
			self.output_text = content if isinstance( content, str ) else ''.join( block[ 'text' ] for block in content if block[ 'type' ] == 'text' )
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
			Invoke the Conversations image tool and download the first image.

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
			self.request = { 'model': self.model, 'inputs': self.prompt, 'tools': [ { 'type': 'image_generation' } ] }
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.start( **self.request ).model_dump( mode='json' )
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
			Read the first image artifact from the last conversation.

		Returns:
			bytes: Generated image bytes.

		Raises:
			Error: The response has no generated image or its download fails.
		"""
		try:
			for output in self.response.get( 'outputs', [ ] ):
				content = output.get( 'content' )
				if isinstance( content, list ):
					for block in content:
						if block.get( 'type' ) == 'tool_file' and block.get( 'tool' ) == 'image_generation':
							self.file_id = block[ 'file_id' ]
							self.client = self.get_client( )
							file = self.client.files.download( file_id=self.file_id )
							try:
								return file.read( )
							finally:
								file.close( )
			raise ValueError( 'The conversation returned no generated image.' )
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
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
	"""

	text: Optional[ str | List[ str ] ]
	dimensions: Optional[ int ]
	dtype: Optional[ str ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]

	def __init__( self, model: str = 'mistral-embed' ) -> None:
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
		return [ 'mistral-embed', 'codestral-embed' ]

	@property
	def encoding_options( self ) -> List[ str ]:
		"""List vector output data types.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Vector output data types.
		"""
		return [ 'float', 'int8', 'uint8', 'binary', 'ubinary' ]

	def build_request( self ) -> Dict[ str, Any ]:
		"""Prepare embedding inputs.

		Purpose:
			Include dimensions only when explicitly supplied.

		Returns:
			Dict[ str, Any ]: Embedding request.
		"""
		self.request = { 'inputs': self.text, 'model': self.model, 'output_dtype': self.dtype }
		if self.dimensions is not None:
			self.request[ 'output_dimension' ] = self.dimensions
		return self.request

	def create( self, text: str | List[ str ], model: str = 'mistral-embed', dimensions: Optional[ int ] = None, dtype: str = 'float' ) -> List[ float ] | List[ List[ float ] ]:
		"""Create embeddings.

		Purpose:
			Return one vector for a string or ordered vectors for a batch.

		Args:
			text (str | List[ str ]): Nonblank text or a list of nonblank inputs.
			model (str): Provider model identifier. Defaults to 'mistral-embed'.
			dimensions (Optional[ int ]): Optional positive embedding width. Defaults to None.
			dtype (str): Embedding output data type. Defaults to 'float'.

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
			if dtype not in self.encoding_options:
				raise ValueError( 'Unsupported embedding data type.' )
			self.text = text
			self.model = model
			self.dimensions = dimensions
			self.dtype = dtype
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
		return [ item[ 'embedding' ] for item in self.response.get( 'data', [ ] ) ]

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
		voice (Optional[ str ]): Account voice identifier.
		format (Optional[ str ]): Audio output format.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
	"""

	text: Optional[ str ]
	voice: Optional[ str ]
	format: Optional[ str ]
	response: Optional[ Dict[ str, Any ] ]

	def __init__( self, model: str = 'voxtral-mini-tts-latest' ) -> None:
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
		self.voice = None
		self.format = None
		self.response = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""Return local model choices.

		Purpose:
			Provide suggestions without querying the account or restricting caller-supplied IDs.

		Returns:
			List[ str ]: Suggested identifiers for this operation.
		"""
		return [ 'voxtral-mini-tts-latest' ]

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
		return self.list_voices( )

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
			return voices
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'TTS'
			exception.method = 'list_voices( self ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception from e

	def create_speech( self, text: str, model: str, voice: str, format: str = 'mp3' ) -> bytes:
		"""Synthesize speech.

		Purpose:
			Request an audio file using an account voice.

		Args:
			text (str): Input text.
			model (str): Provider model identifier.
			voice (str): Account voice identifier.
			format (str): Audio output format. Defaults to 'mp3'.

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
			self.text = text
			self.model = model
			self.voice = voice
			self.format = format
			self.client = self.get_client( )
			self.response = self.client.audio.speech.complete( input=self.text, model=self.model,
				voice_id=self.voice, response_format=self.format, stream=False ).model_dump( mode='json' )
			return self.extract_audio( )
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
		request (Optional[ Dict[ str, Any ] ]): Arguments for the current SDK request.
		response (Optional[ Dict[ str, Any ] ]): Most recent provider response.
	"""

	path: Optional[ str ]
	language: Optional[ str ]
	request: Optional[ Dict[ str, Any ] ]
	response: Optional[ Dict[ str, Any ] ]

	def __init__( self, model: str = 'voxtral-mini-transcribe-latest' ) -> None:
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
		return [ 'voxtral-mini-transcribe-latest', 'voxtral-small-transcribe-latest' ]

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
		return [ '', 'en', 'fr', 'es', 'de', 'it', 'pt', 'nl', 'hi', 'ar' ]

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
			self.request = { 'model': self.model, 'file': { 'file_name': source.name, 'content': source.read_bytes( ) } }
			if self.language:
				self.request[ 'language' ] = self.language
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

	def transcribe( self, path: str, model: str, language: str = '' ) -> str:
		"""Transcribe an audio recording.

		Purpose:
			Preserve the full transcript and usage metadata.

		Args:
			path (str): Local file path.
			model (str): Provider model identifier.
			language (str): Optional transcription language code. Defaults to ''.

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
			self.path = path
			self.model = model
			self.language = language
			self.build_request( )
			self.client = self.get_client( )
			self.response = self.client.audio.transcriptions.complete( **self.request ).model_dump( mode='json' )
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

	def transcribe_stream( self, path: str, model: str, language: str = '' ) -> Iterator[ str ]:
		"""Stream transcription.

		Purpose:
			Yield text deltas and retain the final result.

		Args:
			path (str): Local file path.
			model (str): Provider model identifier.
			language (str): Optional transcription language code. Defaults to ''.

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
					elif event.event == 'transcription.done':
						self.response = event.data.model_dump( mode='json' )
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
		max_tokens (Optional[ int ]): Positive output token limit.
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
		self.page = 0
		self.page_size = 100
		self.purpose = None
		self.expiry = 24
		self.result = None

	def upload( self, path: str, purpose: str = 'ocr' ) -> Dict[ str, Any ]:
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
			self.path = path
			self.purpose = purpose
			source = Path( self.path )
			self.request = { 'file': { 'file_name': source.name, 'content': source.read_bytes( ) }, 'purpose': self.purpose }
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

	def list( self, page: int = 0, page_size: int = 100 ) -> Dict[ str, Any ]:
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
			self.result = self.client.files.list( page=self.page, page_size=self.page_size ).model_dump( mode='json' )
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

	def get_signed_url( self, file_id: str, expiry: int = 24 ) -> str:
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
			self.client = self.get_client( )
			url = self.client.files.get_signed_url( file_id=self.file_id ).url
			return { 'type': 'document_url', 'document_url': url }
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
			blocks = [ ]
			for item in self.file_ids:
				self.file_id = item
				blocks.append( self.build_document_block( ) )
			blocks.append( { 'type': 'text', 'text': self.prompt } )
			self.request = { 'model': self.model, 'max_tokens': self.max_tokens,
				'messages': [ { 'role': 'user', 'content': blocks } ] }
			self.client = self.get_client( )
			self.response = self.client.chat.complete( **self.request ).model_dump( mode='json' )
			content = self.response[ 'choices' ][ 0 ][ 'message' ][ 'content' ] or ''
			self.output_text = content if isinstance( content, str ) else ''.join( block[ 'text' ] for block in content if block[ 'type' ] == 'text' )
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
			exception.module = 'mistral'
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
			exception.module = 'mistral'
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
			exception.module = 'mistral'
			exception.cause = 'Files'
			exception.method = 'survey( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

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

	def __init__( self, model: str = 'mistral-ocr-latest' ) -> None:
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
		return [ 'mistral-ocr-latest' ]

	def process( self, file_id: str, model: str = 'mistral-ocr-latest', include_images: bool = False, table_format: str = 'markdown', schema: Optional[ Dict[ str, Any ] ] = None ) -> Dict[ str, Any ]:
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

	def create( self, name: str, description: str = '' ) -> Dict[ str, Any ]:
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
			self.result = self.client.beta.libraries.create( name=self.name, description=self.description ).model_dump( mode='json' )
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

	def list( self, page_token: str = '', page_size: int = 100 ) -> Dict[ str, Any ]:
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

	def update( self, library_id: str, name: str, description: str ) -> Dict[ str, Any ]:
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
			throw_if( 'description', description )
			self.library_id = library_id
			self.name = name
			self.description = description
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.update( library_id=self.library_id, name=self.name, description=self.description ).model_dump( mode='json' )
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

	def list_documents( self, library_id: str, page: int = 0, page_size: int = 100 ) -> Dict[ str, Any ]:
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
			self.result = self.client.beta.libraries.documents.list( library_id=self.library_id, page=self.page, page_size=self.page_size ).model_dump( mode='json' )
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
			self.result = self.client.beta.libraries.documents.get( library_id=self.library_id, document_id=self.document_id ).model_dump( mode='json' )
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
			self.client.beta.libraries.documents.delete( library_id=self.library_id, document_id=self.document_id )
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
			self.request = { 'library_id': self.library_id, 'file': { 'file_name': source.name, 'content': source.read_bytes( ) } }
			self.client = self.get_client( )
			self.result = self.client.beta.libraries.documents.upload( **self.request ).model_dump( mode='json' )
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
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.start( **self.request ).model_dump( mode='json' )
			parts = [ ]
			for output in self.response[ 'outputs' ]:
				if output.get( 'type' ) == 'message.output':
					content = output[ 'content' ]
					if isinstance( content, str ):
						parts.append( content )
					else:
						parts.extend( block[ 'text' ] for block in content if block[ 'type' ] == 'text' )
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

	def search( self, library_id: str, query: str, model: str ) -> str:
		"""Search one library.

		Purpose:
			Restrict retrieval to the specified library.

		Args:
			library_id (str): Library identifier.
			query (str): Question to answer.
			model (str): Provider model identifier.

		Returns:
			str: Generated answer.

		Raises:
			Error: The query or identifier is invalid or retrieval fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			throw_if( 'query', query )
			throw_if( 'model', model )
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

	def survey( self, library_ids: List[ str ], query: str, model: str ) -> str:
		"""Survey multiple libraries.

		Purpose:
			Query the specified libraries together.

		Args:
			library_ids (List[ str ]): Library identifiers.
			query (str): Question to answer.
			model (str): Provider model identifier.

		Returns:
			str: Generated answer.

		Raises:
			Error: The resource list is invalid or the provider cannot answer the question.
		"""
		try:
			throw_if( 'library_ids', library_ids )
			if not isinstance( library_ids, list ):
				raise TypeError( 'library_ids requires a list.' )
			for library_id in library_ids:
				throw_if( 'library_id', library_id )
				if not isinstance( library_id, str ):
					raise TypeError( 'library_ids requires string identifiers.' )
			throw_if( 'query', query )
			throw_if( 'model', model )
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

class Batches( Mistral ):
	"""Wrap Mistral batches operations.

	Purpose:
		Submit inline or file-based jobs and inspect their processing state.

	Attributes:
		requests (Optional[ List[ Dict[ str, Any ] ] ]): Inline requests with custom identifiers and provider payloads.
		endpoint (Optional[ str ]): Batch endpoint path.
		input_files (Optional[ List[ str ] ]): Uploaded JSONL file identifiers.
		job_id (Optional[ str ]): Batch job identifier.
		inline (Optional[ bool ]): Include completed outputs in the job record.
		page (Optional[ int ]): Zero-based page number.
		page_size (Optional[ int ]): Positive number of records per page.
		response (Optional[ Dict[ str, Any ] ]): Latest successful provider result.
	"""

	requests: Optional[ List[ Dict[ str, Any ] ] ]
	endpoint: Optional[ str ]
	input_files: Optional[ List[ str ] ]
	job_id: Optional[ str ]
	inline: Optional[ bool ]
	page: Optional[ int ]
	page_size: Optional[ int ]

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
		self.endpoint = None
		self.input_files = None
		self.job_id = None
		self.inline = None
		self.page = None
		self.page_size = None
		self.response = None

	def create( self, requests: List[ Dict[ str, Any ] ], model: str, endpoint: str = '/v1/chat/completions' ) -> Dict[ str, Any ]:
		"""Submit inline requests.

		Purpose:
			Schedule native request bodies without uploading a JSONL file.

		Args:
			requests (List[ Dict[ str, Any ] ]): Inline requests with custom identifiers and provider payloads.
			model (str): Provider model identifier.
			endpoint (str): Batch endpoint path. Defaults to '/v1/chat/completions'.

		Returns:
			Dict[ str, Any ]: Submitted batch job.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'requests', requests )
			if not isinstance( requests, list ) or any( not isinstance( item, dict ) for item in requests ):
				raise TypeError( 'requests requires a list of dictionaries.' )
			throw_if( 'model', model )
			self.requests = requests
			self.model = model
			self.endpoint = endpoint
			self.client = self.get_client( )
			self.response = self.client.batch.jobs.create( requests=self.requests, model=self.model, endpoint=self.endpoint ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Batches'
			exception.method = 'create( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def create_from_files( self, input_files: List[ str ], model: str, endpoint: str = '/v1/chat/completions' ) -> Dict[ str, Any ]:
		"""Submit uploaded batch files.

		Purpose:
			Schedule previously uploaded JSONL inputs.

		Args:
			input_files (List[ str ]): Uploaded JSONL file identifiers.
			model (str): Provider model identifier.
			endpoint (str): Batch endpoint path. Defaults to '/v1/chat/completions'.

		Returns:
			Dict[ str, Any ]: Submitted file-based job.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'input_files', input_files )
			throw_if( 'model', model )
			if not isinstance( input_files, list ):
				raise TypeError( 'input_files requires a list.' )
			for file_id in input_files:
				throw_if( 'file_id', file_id )
				if not isinstance( file_id, str ):
					raise TypeError( 'File identifiers must be strings.' )
			self.input_files = input_files
			self.model = model
			self.endpoint = endpoint
			self.client = self.get_client( )
			self.response = self.client.batch.jobs.create( input_files=self.input_files, model=self.model, endpoint=self.endpoint ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Batches'
			exception.method = 'create_from_files( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, job_id: str, inline: bool = False ) -> Dict[ str, Any ]:
		"""Inspect a batch job.

		Purpose:
			Read the output file reference or request inline results.

		Args:
			job_id (str): Batch job identifier.
			inline (bool): Include completed outputs in the job record. Defaults to False.

		Returns:
			Dict[ str, Any ]: Job status and requested outputs.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'job_id', job_id )
			if not isinstance( inline, bool ):
				raise TypeError( 'inline must be a boolean.' )
			self.job_id = job_id
			self.inline = inline
			self.client = self.get_client( )
			self.response = self.client.batch.jobs.get( job_id=self.job_id, inline=self.inline ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Batches'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, page: int = 0, page_size: int = 100 ) -> Dict[ str, Any ]:
		"""List batch jobs.

		Purpose:
			Read a page of workspace batch jobs.

		Args:
			page (int): Zero-based page number. Defaults to 0.
			page_size (int): Positive number of records per page. Defaults to 100.

		Returns:
			Dict[ str, Any ]: Batch jobs and pagination metadata.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			if type( page ) is not int or page < 0:
				raise ValueError( 'Invalid page.' )
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			self.page = page
			self.page_size = page_size
			self.client = self.get_client( )
			self.response = self.client.batch.jobs.list( page=self.page, page_size=self.page_size ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Batches'
			exception.method = 'list( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def cancel( self, job_id: str ) -> Dict[ str, Any ]:
		"""Cancel a running batch.

		Purpose:
			Stop processing outstanding requests for the selected job.

		Args:
			job_id (str): Batch job identifier.

		Returns:
			Dict[ str, Any ]: Updated job state.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'job_id', job_id )
			self.job_id = job_id
			self.client = self.get_client( )
			self.response = self.client.batch.jobs.cancel( job_id=self.job_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Batches'
			exception.method = 'cancel( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def delete( self, job_id: str ) -> Dict[ str, Any ]:
		"""Delete a batch job.

		Purpose:
			Remove the selected job from the workspace.

		Args:
			job_id (str): Batch job identifier.

		Returns:
			Dict[ str, Any ]: Deletion confirmation.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'job_id', job_id )
			self.job_id = job_id
			self.client = self.get_client( )
			self.response = self.client.batch.jobs.delete( job_id=self.job_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Batches'
			exception.method = 'delete( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

class Skills( Mistral ):
	"""Wrap Mistral skills operations.

	Purpose:
		Manage Mistral skill definitions and versions.

	Attributes:
		name (Optional[ str ]): Resource name.
		definition (Optional[ Dict[ str, Any ] ]): Skill content with description, body and optional assets.
		skill_id (Optional[ str ]): Skill identifier.
		page_size (Optional[ int ]): Positive number of records per page.
		page_token (Optional[ str ]): Cursor from the previous page.
		version (Optional[ int ]): Skill version identifier.
		response (Optional[ Dict[ str, Any ] ]): Latest successful provider result.
	"""

	name: Optional[ str ]
	definition: Optional[ Dict[ str, Any ] ]
	skill_id: Optional[ str ]
	page_size: Optional[ int ]
	page_token: Optional[ str ]
	version: Optional[ int ]

	response: Optional[ Dict[ str, Any ] ]

	def __init__( self ) -> None:
		"""Initialize skills state.

		Purpose:
			Configure the inherited client and clear operation parameters.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.name = None
		self.definition = None
		self.skill_id = None
		self.page_size = None
		self.page_token = None
		self.version = None
		self.response = None

	def create( self, name: str, definition: Dict[ str, Any ] ) -> Dict[ str, Any ]:
		"""Create a skill.

		Purpose:
			Publish the initial skill body and assets.

		Args:
			name (str): Resource name.
			definition (Dict[ str, Any ]): Skill content with description, body and optional assets.

		Returns:
			Dict[ str, Any ]: New skill record.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'name', name )
			throw_if( 'definition', definition )
			self.name = name
			self.definition = definition
			self.client = self.get_client( )
			self.response = self.client.beta.skills.create( name=self.name, definition=self.definition ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Skills'
			exception.method = 'create( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, skill_id: str ) -> Dict[ str, Any ]:
		"""Read a skill.

		Purpose:
			Load the latest version of the selected skill.

		Args:
			skill_id (str): Skill identifier.

		Returns:
			Dict[ str, Any ]: Current skill definition.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			self.skill_id = skill_id
			self.client = self.get_client( )
			self.response = self.client.beta.skills.get( skill_id=self.skill_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Skills'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, page_size: int = 20, page_token: str = '' ) -> Dict[ str, Any ]:
		"""List available skills.

		Purpose:
			Read skill metadata one page at a time.

		Args:
			page_size (int): Positive number of records per page. Defaults to 20.
			page_token (str): Cursor from the previous page. Defaults to ''.

		Returns:
			Dict[ str, Any ]: Available skills and cursor or an empty dictionary for no content.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			if page_token != '':
				throw_if( 'page_token', page_token )
				if not isinstance( page_token, str ):
					raise TypeError( 'page_token must be a string.' )
			self.page_size = page_size
			self.page_token = page_token
			self.client = self.get_client( )
			skills = self.client.beta.skills
			if self.page_token:
				page = skills.list( page_size=self.page_size, page_token=self.page_token )
			else:
				page = skills.list( page_size=self.page_size )
			self.response = page.result.model_dump( mode='json' ) if page is not None else { }
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Skills'
			exception.method = 'list( self, **args ) -> Dict[ str, Any ]'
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
			self.response = self.client.beta.skills.delete( skill_id=self.skill_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Skills'
			exception.method = 'delete( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list_versions( self, skill_id: str ) -> Dict[ str, Any ]:
		"""List skill versions.

		Purpose:
			Inspect revisions before selecting a specific version.

		Args:
			skill_id (str): Skill identifier.

		Returns:
			Dict[ str, Any ]: Available version records.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			self.skill_id = skill_id
			self.client = self.get_client( )
			self.response = self.client.beta.skills.list_versions( skill_id=self.skill_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Skills'
			exception.method = 'list_versions( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def create_version( self, skill_id: str, definition: Dict[ str, Any ] ) -> Dict[ str, Any ]:
		"""Publish a skill version.

		Purpose:
			Store an updated body and assets for the selected skill.

		Args:
			skill_id (str): Skill identifier.
			definition (Dict[ str, Any ]): Skill content with description, body and optional assets.

		Returns:
			Dict[ str, Any ]: New version record.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			throw_if( 'definition', definition )
			self.skill_id = skill_id
			self.definition = definition
			self.client = self.get_client( )
			self.response = self.client.beta.skills.create_version( skill_id=self.skill_id, definition=self.definition ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Skills'
			exception.method = 'create_version( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve_version( self, skill_id: str, version: int ) -> Dict[ str, Any ]:
		"""Read a skill version.

		Purpose:
			Retrieve a specific revision by its positive version number.

		Args:
			skill_id (str): Skill identifier.
			version (int): Skill version identifier.

		Returns:
			Dict[ str, Any ]: Versioned skill definition.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'skill_id', skill_id )
			throw_if( 'version', version )
			if type( version ) is not int or version < 1:
				raise ValueError( 'Invalid version.' )
			self.skill_id = skill_id
			self.version = version
			self.client = self.get_client( )
			self.response = self.client.beta.skills.get_version( skill_id=self.skill_id, version=self.version ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Skills'
			exception.method = 'retrieve_version( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

class Classifiers( Mistral ):
	"""Wrap Mistral classifiers operations.

	Purpose:
		Score text and conversations with moderation or custom classification models.

	Attributes:
		text (Optional[ str ]): Input text.
		messages (Optional[ List[ Dict[ str, Any ] ] ]): Ordered chat messages.
		response (Optional[ Dict[ str, Any ] ]): Latest successful provider result.
	"""

	text: Optional[ str ]
	messages: Optional[ List[ Dict[ str, Any ] ] ]

	response: Optional[ Dict[ str, Any ] ]

	def __init__( self ) -> None:
		"""Initialize classifiers state.

		Purpose:
			Configure the inherited client and clear operation parameters.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.text = None
		self.messages = None
		self.response = None

	def moderate( self, text: str, model: str ) -> Dict[ str, Any ]:
		"""Moderate a text input.

		Purpose:
			Score a single text using the selected model.

		Args:
			text (str): Input text.
			model (str): Provider model identifier.

		Returns:
			Dict[ str, Any ]: Moderation scores for the input.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'text', text )
			throw_if( 'model', model )
			self.text = text
			self.model = model
			self.client = self.get_client( )
			self.response = self.client.classifiers.moderate( inputs=self.text, model=self.model ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Classifiers'
			exception.method = 'moderate( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def moderate_chat( self, messages: List[ Dict[ str, Any ] ], model: str ) -> Dict[ str, Any ]:
		"""Moderate a conversation.

		Purpose:
			Preserve roles when evaluating a conversation.

		Args:
			messages (List[ Dict[ str, Any ] ]): Ordered chat messages.
			model (str): Provider model identifier.

		Returns:
			Dict[ str, Any ]: Moderation scores for the chat.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'messages', messages )
			if not isinstance( messages, list ) or any( not isinstance( item, dict ) for item in messages ):
				raise TypeError( 'messages requires a list of dictionaries.' )
			throw_if( 'model', model )
			self.messages = messages
			self.model = model
			self.client = self.get_client( )
			self.response = self.client.classifiers.moderate_chat( model=self.model, inputs=self.messages ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Classifiers'
			exception.method = 'moderate_chat( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def classify( self, text: str, model: str ) -> Dict[ str, Any ]:
		"""Classify a text input.

		Purpose:
			Score a single text using the selected model.

		Args:
			text (str): Input text.
			model (str): Provider model identifier.

		Returns:
			Dict[ str, Any ]: Class predictions for the input.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'text', text )
			throw_if( 'model', model )
			self.text = text
			self.model = model
			self.client = self.get_client( )
			self.response = self.client.classifiers.classify( inputs=self.text, model=self.model ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Classifiers'
			exception.method = 'classify( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def classify_chat( self, messages: List[ Dict[ str, Any ] ], model: str ) -> Dict[ str, Any ]:
		"""Classify a conversation.

		Purpose:
			Preserve roles when evaluating a conversation.

		Args:
			messages (List[ Dict[ str, Any ] ]): Ordered chat messages.
			model (str): Provider model identifier.

		Returns:
			Dict[ str, Any ]: Class predictions for the chat.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'messages', messages )
			if not isinstance( messages, list ) or any( not isinstance( item, dict ) for item in messages ):
				raise TypeError( 'messages requires a list of dictionaries.' )
			throw_if( 'model', model )
			self.messages = messages
			self.model = model
			self.client = self.get_client( )
			self.response = self.client.classifiers.classify_chat( model=self.model, input={ 'messages': self.messages } ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Classifiers'
			exception.method = 'classify_chat( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

class FIM( Mistral ):
	"""Wrap Mistral fim operations.

	Purpose:
		Complete source text between a prefix and suffix.

	Attributes:
		prompt (Optional[ str ]): Code before the insertion point.
		suffix (Optional[ str ]): Text following the insertion point.
		max_tokens (Optional[ int ]): Positive completion token limit.
		response (Optional[ Dict[ str, Any ] ]): Latest successful provider result.
	"""

	prompt: Optional[ str ]
	suffix: Optional[ str ]
	max_tokens: Optional[ int ]

	response: Optional[ Dict[ str, Any ] ]

	def __init__( self ) -> None:
		"""Initialize fim state.

		Purpose:
			Configure the inherited client and clear operation parameters.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.prompt = None
		self.suffix = None
		self.max_tokens = None
		self.response = None

	def complete( self, prompt: str, model: str, suffix: str = '', max_tokens: int = 256 ) -> Dict[ str, Any ]:
		"""Fill a gap in code.

		Purpose:
			Preserve surrounding code when predicting the missing span.

		Args:
			prompt (str): Code before the insertion point.
			model (str): Provider model identifier.
			suffix (str): Text following the insertion point. Defaults to ''.
			max_tokens (int): Positive completion token limit. Defaults to 256.

		Returns:
			Dict[ str, Any ]: Completion choices and token usage.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 1:
				raise ValueError( 'Invalid max_tokens.' )
			self.prompt = prompt
			self.model = model
			self.suffix = suffix
			self.max_tokens = max_tokens
			self.client = self.get_client( )
			self.response = self.client.fim.complete( prompt=self.prompt, model=self.model, suffix=self.suffix, max_tokens=self.max_tokens ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'FIM'
			exception.method = 'complete( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def stream( self, prompt: str, model: str, suffix: str = '', max_tokens: int = 256 ) -> Iterator[ Dict[ str, Any ] ]:
		"""Stream a code completion.

		Purpose:
			Yield incremental choices and usage as the model responds.

		Args:
			prompt (str): Code before the insertion point.
			model (str): Provider model identifier.
			suffix (str): Text following the insertion point. Defaults to ''.
			max_tokens (int): Positive completion token limit. Defaults to 256.

		Returns:
			Iterator[ Dict[ str, Any ] ]: Individual completion events.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if type( max_tokens ) is not int or max_tokens < 1:
				raise ValueError( 'Invalid max_tokens.' )
			self.prompt = prompt
			self.model = model
			self.suffix = suffix
			self.max_tokens = max_tokens
			self.client = self.get_client( )
			with self.client.fim.stream( model=self.model, prompt=self.prompt, suffix=self.suffix, max_tokens=self.max_tokens ) as stream:
				for event in stream:
					yield event.data.model_dump( mode='json' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'FIM'
			exception.method = 'stream( self, **args ) -> Iterator[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception from e

class Agents( Mistral ):
	"""Wrap Mistral agents operations.

	Purpose:
		Manage reusable agents and inspect prior versions.

	Attributes:
		name (Optional[ str ]): Resource name.
		instructions (Optional[ str ]): System instructions.
		tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions.
		agent_id (Optional[ str ]): Agent identifier.
		page_size (Optional[ int ]): Positive number of records per page.
		page_token (Optional[ str ]): Cursor from the previous page.
		page (Optional[ int ]): Zero-based page number.
		response (Optional[ Dict[ str, Any ] | List[ Dict[ str, Any ] ] ]): Latest successful provider result.
	"""

	name: Optional[ str ]
	instructions: Optional[ str ]
	tools: Optional[ List[ Dict[ str, Any ] ] ]
	agent_id: Optional[ str ]
	page_size: Optional[ int ]
	page_token: Optional[ str ]
	page: Optional[ int ]

	response: Optional[ Dict[ str, Any ] | List[ Dict[ str, Any ] ] ]

	def __init__( self ) -> None:
		"""Initialize agents state.

		Purpose:
			Configure the inherited client and clear operation parameters.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.name = None
		self.instructions = None
		self.tools = None
		self.agent_id = None
		self.page_size = None
		self.page_token = None
		self.page = None
		self.response = None

	def create( self, name: str, model: str, instructions: str = '', tools: Optional[ List[ Dict[ str, Any ] ] ] = None ) -> Dict[ str, Any ]:
		"""Create an agent.

		Purpose:
			Bind model instructions and tools to a reusable agent.

		Args:
			name (str): Resource name.
			model (str): Provider model identifier.
			instructions (str): System instructions. Defaults to ''.
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions. Defaults to None.

		Returns:
			Dict[ str, Any ]: Agent configuration and identifier.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'name', name )
			throw_if( 'model', model )
			self.name = name
			self.model = model
			self.instructions = instructions
			self.tools = tools
			self.client = self.get_client( )
			self.response = self.client.beta.agents.create( name=self.name, model=self.model, instructions=self.instructions, tools=self.tools ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Agents'
			exception.method = 'create( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, agent_id: str ) -> Dict[ str, Any ]:
		"""Read agent configuration.

		Purpose:
			Inspect the active version of an agent.

		Args:
			agent_id (str): Agent identifier.

		Returns:
			Dict[ str, Any ]: Agent details.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'agent_id', agent_id )
			self.agent_id = agent_id
			self.client = self.get_client( )
			self.response = self.client.beta.agents.get( agent_id=self.agent_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Agents'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def update( self, agent_id: str, instructions: str ) -> Dict[ str, Any ]:
		"""Revise agent instructions.

		Purpose:
			Change instructions without replacing the agent tools or model.

		Args:
			agent_id (str): Agent identifier.
			instructions (str): System instructions.

		Returns:
			Dict[ str, Any ]: Updated agent configuration.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'agent_id', agent_id )
			throw_if( 'instructions', instructions )
			self.agent_id = agent_id
			self.instructions = instructions
			self.client = self.get_client( )
			self.response = self.client.beta.agents.update( agent_id=self.agent_id, instructions=self.instructions ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Agents'
			exception.method = 'update( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, page_size: int = 20, page_token: str = '' ) -> Dict[ str, Any ]:
		"""List available agents.

		Purpose:
			Read workspace agents one page at a time.

		Args:
			page_size (int): Positive number of records per page. Defaults to 20.
			page_token (str): Cursor from the previous page. Defaults to ''.

		Returns:
			Dict[ str, Any ]: Agent records and next cursor or an empty dictionary for no content.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			if page_token != '':
				throw_if( 'page_token', page_token )
				if not isinstance( page_token, str ):
					raise TypeError( 'page_token must be a string.' )
			self.page_size = page_size
			self.page_token = page_token
			self.client = self.get_client( )
			agents = self.client.beta.agents
			if self.page_token:
				page = agents.list_pages( page_size=self.page_size, page_token=self.page_token )
			else:
				page = agents.list_pages( page_size=self.page_size )
			self.response = page.result.model_dump( mode='json' ) if page is not None else { }
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Agents'
			exception.method = 'list( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list_versions( self, agent_id: str, page: int = 0, page_size: int = 20 ) -> List[ Dict[ str, Any ] ]:
		"""List agent revisions.

		Purpose:
			Read one page of version history.

		Args:
			agent_id (str): Agent identifier.
			page (int): Zero-based page number. Defaults to 0.
			page_size (int): Positive number of records per page. Defaults to 20.

		Returns:
			List[ Dict[ str, Any ] ]: Requested page of agent configurations.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'agent_id', agent_id )
			if type( page ) is not int or page < 0:
				raise ValueError( 'Invalid page.' )
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			self.agent_id = agent_id
			self.page = page
			self.page_size = page_size
			self.client = self.get_client( )
			records = self.client.beta.agents.list_versions( agent_id=self.agent_id, page=self.page, page_size=self.page_size )
			self.response = [ record.model_dump( mode='json' ) for record in records ]
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Agents'
			exception.method = 'list_versions( self, **args ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception from e

	def delete( self, agent_id: str ) -> None:
		"""Delete an agent.

		Purpose:
			Remove an agent by its identifier.

		Args:
			agent_id (str): Agent identifier.

		Returns:
			None: No response body.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'agent_id', agent_id )
			self.agent_id = agent_id
			self.client = self.get_client( )
			self.client.beta.agents.delete( agent_id=self.agent_id )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Agents'
			exception.method = 'delete( self, **args ) -> None'
			Logger( ).write( exception )
			raise exception from e

class Conversations( Mistral ):
	"""Wrap Mistral conversations operations.

	Purpose:
		Run model or agent conversations and retain structured tool results.

	Attributes:
		prompt (Optional[ str ]): User input.
		instructions (Optional[ str ]): System instructions.
		tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions.
		store (Optional[ bool ]): Persist the conversation for subsequent turns.
		agent_id (Optional[ str ]): Agent identifier.
		conversation_id (Optional[ str ]): Stored conversation identifier.
		page (Optional[ int ]): Zero-based page number.
		page_size (Optional[ int ]): Positive number of records per page.
		response (Optional[ Dict[ str, Any ] | List[ Dict[ str, Any ] ] ]): Latest successful provider result.
	"""

	prompt: Optional[ str ]
	instructions: Optional[ str ]
	tools: Optional[ List[ Dict[ str, Any ] ] ]
	store: Optional[ bool ]
	agent_id: Optional[ str ]
	conversation_id: Optional[ str ]
	page: Optional[ int ]
	page_size: Optional[ int ]

	response: Optional[ Dict[ str, Any ] | List[ Dict[ str, Any ] ] ]

	def __init__( self ) -> None:
		"""Initialize conversations state.

		Purpose:
			Configure the inherited client and clear operation parameters.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.prompt = None
		self.instructions = None
		self.tools = None
		self.store = None
		self.agent_id = None
		self.conversation_id = None
		self.page = None
		self.page_size = None
		self.response = None

	def start( self, prompt: str, model: str, instructions: str = '', tools: Optional[ List[ Dict[ str, Any ] ] ] = None, store: bool = False ) -> Dict[ str, Any ]:
		"""Start a model conversation.

		Purpose:
			Enable native tools including web search, connectors and code interpretation.

		Args:
			prompt (str): User input.
			model (str): Provider model identifier.
			instructions (str): System instructions. Defaults to ''.
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions. Defaults to None.
			store (bool): Persist the conversation for subsequent turns. Defaults to False.

		Returns:
			Dict[ str, Any ]: Conversation outputs and usage.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( store, bool ):
				raise TypeError( 'store must be a boolean.' )
			self.prompt = prompt
			self.model = model
			self.instructions = instructions
			self.tools = tools
			self.store = store
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.start( inputs=self.prompt, model=self.model,
				instructions=self.instructions, tools=self.tools, store=self.store ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Conversations'
			exception.method = 'start( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def start_agent( self, prompt: str, agent_id: str, store: bool = False ) -> Dict[ str, Any ]:
		"""Start an agent conversation.

		Purpose:
			Run an existing agent with its configured model and tools.

		Args:
			prompt (str): User input.
			agent_id (str): Agent identifier.
			store (bool): Persist the conversation for subsequent turns. Defaults to False.

		Returns:
			Dict[ str, Any ]: Agent outputs and usage.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'agent_id', agent_id )
			if not isinstance( store, bool ):
				raise TypeError( 'store must be a boolean.' )
			self.prompt = prompt
			self.agent_id = agent_id
			self.store = store
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.start( inputs=self.prompt, agent_id=self.agent_id,
				store=self.store ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Conversations'
			exception.method = 'start_agent( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def append( self, conversation_id: str, prompt: str, store: bool = True ) -> Dict[ str, Any ]:
		"""Continue a stored conversation.

		Purpose:
			Reuse prior context with a follow-up prompt.

		Args:
			conversation_id (str): Stored conversation identifier.
			prompt (str): User input.
			store (bool): Persist the conversation for subsequent turns. Defaults to True.

		Returns:
			Dict[ str, Any ]: Next turn and usage.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'conversation_id', conversation_id )
			throw_if( 'prompt', prompt )
			if not isinstance( store, bool ):
				raise TypeError( 'store must be a boolean.' )
			self.conversation_id = conversation_id
			self.prompt = prompt
			self.store = store
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.append( conversation_id=self.conversation_id,
				inputs=self.prompt, store=self.store ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Conversations'
			exception.method = 'append( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def history( self, conversation_id: str ) -> Dict[ str, Any ]:
		"""Retrieve conversation history.

		Purpose:
			Read the complete sequence of stored conversation entries.

		Args:
			conversation_id (str): Stored conversation identifier.

		Returns:
			Dict[ str, Any ]: Stored entries including tools.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'conversation_id', conversation_id )
			self.conversation_id = conversation_id
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.get_history( conversation_id=self.conversation_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Conversations'
			exception.method = 'history( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def messages( self, conversation_id: str ) -> Dict[ str, Any ]:
		"""Retrieve conversation messages.

		Purpose:
			Read message history separately from tool executions.

		Args:
			conversation_id (str): Stored conversation identifier.

		Returns:
			Dict[ str, Any ]: Stored messages.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'conversation_id', conversation_id )
			self.conversation_id = conversation_id
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.get_messages( conversation_id=self.conversation_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Conversations'
			exception.method = 'messages( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, conversation_id: str ) -> Dict[ str, Any ]:
		"""Read conversation metadata.

		Purpose:
			Read settings without fetching the conversation messages.

		Args:
			conversation_id (str): Stored conversation identifier.

		Returns:
			Dict[ str, Any ]: Stored model or agent configuration.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'conversation_id', conversation_id )
			self.conversation_id = conversation_id
			self.client = self.get_client( )
			self.response = self.client.beta.conversations.get( conversation_id=self.conversation_id ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Conversations'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, page: int = 0, page_size: int = 100 ) -> List[ Dict[ str, Any ] ]:
		"""List stored conversations.

		Purpose:
			Inspect stored conversation identifiers and settings.

		Args:
			page (int): Zero-based page number. Defaults to 0.
			page_size (int): Positive number of records per page. Defaults to 100.

		Returns:
			List[ Dict[ str, Any ] ]: Conversation metadata for one page.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			if type( page ) is not int or page < 0:
				raise ValueError( 'Invalid page.' )
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			self.page = page
			self.page_size = page_size
			self.client = self.get_client( )
			records = self.client.beta.conversations.list( page=self.page, page_size=self.page_size )
			self.response = [ record.model_dump( mode='json' ) for record in records ]
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Conversations'
			exception.method = 'list( self, **args ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception from e

	def delete( self, conversation_id: str ) -> None:
		"""Delete a stored conversation.

		Purpose:
			Remove the stored conversation by identifier.

		Args:
			conversation_id (str): Stored conversation identifier.

		Returns:
			None: No response body.

		Raises:
			Error: Invalid input or a provider failure prevents this operation.
		"""
		try:
			throw_if( 'conversation_id', conversation_id )
			self.conversation_id = conversation_id
			self.client = self.get_client( )
			self.client.beta.conversations.delete( conversation_id=self.conversation_id )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Conversations'
			exception.method = 'delete( self, **args ) -> None'
			Logger( ).write( exception )
			raise exception from e
