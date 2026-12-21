'''
	******************************************************************************************
	    Assembly:                Boo
	    Filename:                ministral.py
	    Author:                  Terry D. Eppler
	    Created:                 12-20-2026

	    Last Modified By:        Terry D. Eppler
	    Last Modified On:        12-20-2026
	******************************************************************************************
	<copyright file="ministral.py" company="Terry D. Eppler">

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
	  Ministral model discovery, text generation and streaming for Boo.
	</summary>
	******************************************************************************************
'''
from __future__ import annotations
from typing import Any, Dict, Iterator, List, Optional
from mistralai.client import Mistral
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

class Ministral( ):
	"""Initialize the Mistral SDK from Boo configuration.

	Purpose:
		Initialize the Mistral SDK from Boo configuration.

	Attributes:
		api_key (Optional[ str ]): Provider credential from config.py.
		client (Optional[ Mistral ]): Configured SDK client when credentials exist.
		model (Optional[ str ]): Current model identifier.
	"""

	api_key: Optional[ str ]
	client: Optional[ Mistral ]
	model: Optional[ str ]

	def __init__( self ) -> None:
		"""Initialize provider state.

		Purpose:
			Prepare the client and instance fields without issuing a request.

		Returns:
			None.
		"""
		self.api_key = cfg.MISTRAL_API_KEY
		self.client = Mistral( api_key=self.api_key ) if self.api_key else None
		self.model = None

	def get_client( self ) -> Mistral:
		"""Return the configured SDK client.

		Purpose:
			Report missing configuration only when a provider operation requires it.

		Returns:
			Mistral: The configured sdk client.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			if self.client is None:
				raise ValueError( 'MISTRAL_API_KEY is not configured.' )
			return self.client
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
			exception.cause = 'Ministral'
			exception.method = 'get_client( self ) -> Mistral'
			Logger( ).write( exception )
			raise exception from e

class Models( Ministral ):
	"""Discover available models and inspect their capabilities.

	Purpose:
		Discover available models and inspect their capabilities.

	Attributes:
		metadata (Dict[ str, Any ]): Most recently retrieved model metadata.
	"""

	metadata: Dict[ str, Any ]

	def __init__( self ) -> None:
		"""Initialize provider state.

		Purpose:
			Prepare the client and instance fields without issuing a request.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.metadata = { }

	def list( self ) -> List[ Dict[ str, Any ] ]:
		"""Return model metadata records.

		Purpose:
			Read all pages available to the configured account.

		Returns:
			List[ Dict[ str, Any ] ]: Model metadata records.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			return [ item.model_dump( mode='json' ) for item in self.get_client( ).models.list( ).data or [ ] ]
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
			exception.cause = 'Models'
			exception.method = 'list( self ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, model: str ) -> Dict[ str, Any ]:
		"""Return model metadata.

		Purpose:
			Look up one model by identifier.

		Args:
			model (str): Nonblank provider model identifier.

		Returns:
			Dict[ str, Any ]: Model metadata.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			self.model = model
			self.load_metadata( )
			return self.metadata
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
			exception.cause = 'Models'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def load_metadata( self ) -> None:
		"""Load the selected model.

		Purpose:
			Store the SDK record for the current model identifier.

		Returns:
			None: Updates metadata on this instance.
		"""
		self.metadata = self.get_client( ).models.retrieve( model_id=self.model ).model_dump( mode='json' )

	def get_capabilities( self ) -> Dict[ str, Any ]:
		"""Return advertised model capabilities.

		Purpose:
			Read the capability fields of the most recently retrieved model.

		Returns:
			Dict[ str, Any ]: Advertised model capabilities.
		"""
		return self.metadata.get( 'capabilities' ) or { }

class Chat( Models ):
	"""Generate text and retain structured provider results.

	Purpose:
		Generate text and retain structured provider results.

	Attributes:
		request (Dict[ str, Any ]): Current SDK arguments, excluding credentials.
		response (Dict[ str, Any ]): Last completed response or latest streamed event.
		output_text (str): Generated text excluding reasoning blocks.
		usage (Dict[ str, Any ]): Provider token counts.
		tool_calls (List[ Dict[ str, Any ] ]): Requested function calls in provider format.
		prompt (Optional[ str ]): Latest user input.
		instruct (str): System instructions.
		history (List[ Dict[ str, Any ] ]): Prior provider messages including tool results.
		tools (List[ Dict[ str, Any ] ]): Native tool definitions.
		format (Optional[ Dict[ str, Any ] ]): Output JSON schema.
		reasoning (str): Requested thinking mode or effort.
		max_tokens (int): Maximum output length.
		temperature (Optional[ float ]): Optional sampling temperature.
		top_p (Optional[ float ]): Optional nucleus sampling probability.
	"""

	request: Dict[ str, Any ]
	response: Dict[ str, Any ]
	output_text: str
	usage: Dict[ str, Any ]
	tool_calls: List[ Dict[ str, Any ] ]
	prompt: Optional[ str ]
	instruct: str
	history: List[ Dict[ str, Any ] ]
	tools: List[ Dict[ str, Any ] ]
	format: Optional[ Dict[ str, Any ] ]
	reasoning: str
	max_tokens: int
	temperature: Optional[ float ]
	top_p: Optional[ float ]

	def __init__( self ) -> None:
		"""Initialize provider state.

		Purpose:
			Prepare the client and instance fields without issuing a request.

		Returns:
			None.
		"""
		super( ).__init__( )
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

	@property
	def model_options( self ) -> List[ str ]:
		"""Return available chat model identifiers.

		Purpose:
			Filter the provider catalog for usable text models.

		Returns:
			List[ str ]: Available chat model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'completion_chat' ) ]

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
	def format_options( self ) -> List[ str ]:
		"""Return supported format options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported format options.
		"""
		return [ 'text', 'json_schema' ]

	def supports_reasoning_model( self, model: str ) -> bool:
		"""Return reasoning support.

		Purpose:
			Inspect provider metadata for reasoning.

		Args:
			model (str): Nonblank provider model identifier.

		Returns:
			bool: Reasoning support.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			self.model = model
			self.load_metadata( )
			return self.reasoning_supported( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
			exception.cause = 'Chat'
			exception.method = 'supports_reasoning_model( self, **args ) -> bool'
			Logger( ).write( exception )
			raise exception from e

	def reasoning_supported( self ) -> bool:
		"""Read reasoning support.

		Purpose:
			Check the selected model's advertised thinking capabilities.

		Returns:
			bool: True when the requested reasoning mode is available.
		"""
		capabilities = self.get_capabilities( )
		return capabilities.get( 'reasoning' ) is True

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
			Dict[ str, Any ]: The json schema configuration.
		"""
		return { 'type': 'json_schema', 'json_schema': { 'name': 'response', 'schema': self.format, 'strict': True } }

	def build_tools( self ) -> List[ Dict[ str, Any ] ]:
		"""Return native tool definitions.

		Purpose:
			Keep provider-specific schemas intact.

		Returns:
			List[ Dict[ str, Any ] ]: Native tool definitions.
		"""
		return self.tools

	def build_request( self ) -> Dict[ str, Any ]:
		"""Return SDK generation arguments.

		Purpose:
			Include only selected settings and discard prior response state.

		Returns:
			Dict[ str, Any ]: Sdk generation arguments.
		"""
		self.response = { }
		self.output_text = ''
		self.tool_calls = [ ]
		self.usage = { }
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			if not isinstance( prompt, str ) or not isinstance( instruct, str ):
				raise TypeError( 'prompt and instruct must be strings.' )
			self.model = model
			self.prompt = prompt
			self.instruct = instruct
			self.request = { 'model': self.model, 'input': self.prompt }
			if self.instruct:
				self.request[ 'instructions' ] = self.instruct
			return self.get_client( ).responses.count_input_tokens( **self.request ).input_tokens
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			if not isinstance( prompt, str ) or not isinstance( instruct, str ):
				raise TypeError( 'prompt and instruct must be strings.' )
			self.model = model
			self.prompt = prompt
			self.instruct = instruct
			self.request = { 'model': self.model, 'input': self.prompt }
			if self.instruct:
				self.request[ 'instructions' ] = self.instruct
			self.response = self.get_client( ).responses.create( **self.request ).model_dump( mode='json' )
			self.usage = self.response.get( 'usage' ) or { }
			items = self.response.get( 'output' ) or [ ]
			self.tool_calls = [ item for item in items if item.get( 'type' ) == 'function_call' ]
			self.output_text = ''.join( block[ 'text' ] for item in items if item.get( 'type' ) == 'message' for block in item[ 'content' ] if block.get( 'type' ) == 'output_text' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
			exception.cause = 'Chat'
			exception.method = 'create_response( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def prepare_request( self ) -> None:
		"""Prepare the current generation request.

		Purpose:
			Check limits and model support before constructing SDK arguments.

		Returns:
			None: Updates the request on this instance.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			if type( self.max_tokens ) is not int or self.max_tokens <= 0:
				raise ValueError( 'max_tokens must be a positive integer.' )
			if self.reasoning != '' and self.reasoning not in self.reasoning_options:
				raise ValueError( 'Unsupported reasoning option.' )
			if self.format is not None and (not isinstance( self.format, dict ) or not self.format):
				raise ValueError( 'format must be a nonempty JSON schema.' )
			for items in (self.tools, self.history):
				if not isinstance( items, list ) or any( not isinstance( item, dict ) for item in items ):
					raise TypeError( 'tools and history must be lists of dictionaries.' )
			for value in (self.temperature, self.top_p):
				if value is not None and (type( value ) not in (int, float) or not 0 <= value <= 1):
					raise ValueError( 'temperature and top_p must be numbers between 0 and 1.' )
			if self.reasoning and self.reasoning != 'none':
				self.load_metadata( )
				if not self.reasoning_supported( ):
					raise ValueError( 'The selected model does not advertise the requested reasoning mode.' )
			self.build_request( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			index = call.get( 'index' ) or 0
			if 'delta' not in choices[ 0 ] or index == len( self.tool_calls ):
				self.tool_calls.append( call )
			else:
				target = self.tool_calls[ index ]
				if call.get( 'id' ):
					target[ 'id' ] = call[ 'id' ]
				function = call[ 'function' ]
				if function.get( 'name' ):
					target[ 'function' ][ 'name' ] = function[ 'name' ]
				target[ 'function' ][ 'arguments' ] += function[ 'arguments' ]
		return content

	def generate_text( self, prompt: str, model: str, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] ] = None, tools: Optional[ List[ Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, temperature: Optional[ float ] = None, top_p: Optional[ float ] = None ) -> str:
		"""Return generated text.

		Purpose:
			Submit the current turn and preserve usage and tool calls for the caller.

		Args:
			prompt (str): Nonblank user text.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Model-supported effort, empty for provider defaults.
			format (Optional[ Dict[ str, Any ] ]): Optional nonempty output JSON schema.
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Optional native tool definitions.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Optional conversation messages in provider format.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.

		Returns:
			str: Generated text.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			if not isinstance( prompt, str ) or not isinstance( instruct, str ):
				raise TypeError( 'prompt and instruct must be strings.' )
			self.model = model
			self.prompt = prompt
			self.instruct = instruct
			self.max_tokens = max_tokens
			self.reasoning = reasoning
			self.format = format
			self.tools = tools if tools is not None else [ ]
			self.history = history if history is not None else [ ]
			self.temperature = temperature
			self.top_p = top_p
			self.prepare_request( )
			self.response = self.get_client( ).chat.complete( **self.request ).model_dump( mode='json' )
			self.capture_response( )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
			exception.cause = 'Chat'
			exception.method = 'generate_text( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def generate_text_stream( self, prompt: str, model: str, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] ] = None, tools: Optional[ List[ Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, temperature: Optional[ float ] = None, top_p: Optional[ float ] = None ) -> Iterator[ str ]:
		"""Yield generated text fragments.

		Purpose:
			Stream visible output and retain metadata when the stream finishes.

		Args:
			prompt (str): Nonblank user text.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Model-supported effort, empty for provider defaults.
			format (Optional[ Dict[ str, Any ] ]): Optional nonempty output JSON schema.
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Optional native tool definitions.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Optional conversation messages in provider format.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.

		Returns:
			Iterator[ str ]: Generated text fragments.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			if not isinstance( prompt, str ) or not isinstance( instruct, str ):
				raise TypeError( 'prompt and instruct must be strings.' )
			self.model = model
			self.prompt = prompt
			self.instruct = instruct
			self.max_tokens = max_tokens
			self.reasoning = reasoning
			self.format = format
			self.tools = tools if tools is not None else [ ]
			self.history = history if history is not None else [ ]
			self.temperature = temperature
			self.top_p = top_p
			self.prepare_request( )
			with self.get_client( ).chat.stream( **self.request ) as stream:
				for event in stream:
					self.response = event.data.model_dump( mode='json' )
					fragment = self.capture_response( )
					if fragment:
						yield fragment
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
