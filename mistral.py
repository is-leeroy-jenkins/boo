'''
	******************************************************************************************
	    Assembly:                Boo
	    Filename:                mistral.py
	    Author:                  Terry D. Eppler
	    Created:                 12-20-2026

	    Last Modified By:        Terry D. Eppler
	    Last Modified On:        12-20-2026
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
from typing import Any, Dict, Iterator, List, Optional
from mistralai.client import Mistral as MistralClient
from boogr import Error, Logger
import config as cfg

def throw_if( name: str, value: object ) -> None:
	"""Check a required argument.

	Purpose:
		Reject missing values, blank strings and empty collections without changing the input.

	Args:
		name (str): Argument name used in the error message.
		value (object): Value supplied by the caller.

	Returns:
		None: The argument passed the presence check.

	Raises:
		ValueError: The value is None, blank or an empty list, tuple, dictionary or set.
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
		Provide a configured Mistral client to the provider wrappers without requiring a key at import time.

	Attributes:
		api_key (Optional[ str ]): Provider credential from config.py.
		client (Optional[ MistralClient ]): Configured SDK client when credentials exist.
		model (Optional[ str ]): Current model identifier.
	"""

	api_key: Optional[ str ]
	client: Optional[ MistralClient ]
	model: Optional[ str ]

	def __init__( self ) -> None:
		"""Initialize provider state.

		Purpose:
			Read the API key from config.py and initialize the SDK client only when configured.

		Returns:
			None.
		"""
		self.api_key = cfg.MISTRAL_API_KEY
		self.client = MistralClient( api_key=self.api_key ) if self.api_key else None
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
				raise ValueError( 'MISTRAL_API_KEY is not configured.' )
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

class Models( Mistral ):
	"""Discover available models and inspect their capabilities.

	Purpose:
		List account models and retain the latest model record for capability checks.

	Attributes:
		metadata (Dict[ str, Any ]): Most recently retrieved model metadata.
		_metadata_model (Optional[ str ]): Requested identifier for the cached record.
	"""

	metadata: Dict[ str, Any ]
	_metadata_model: Optional[ str ]

	def __init__( self ) -> None:
		"""Initialize provider state.

		Purpose:
			Start with an empty model record until a model is requested.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.metadata = { }
		self._metadata_model = None

	def list( self ) -> List[ Dict[ str, Any ] ]:
		"""Return model metadata records.

		Purpose:
			Read all pages available to the configured account.

		Returns:
			List[ Dict[ str, Any ] ]: Model metadata records.

		Raises:
			Error: The provider cannot return the requested records.
		"""
		try:
			return [ item.model_dump( mode='json' ) for item in
				self.get_client( ).models.list( ).data or [ ] ]
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Models'
			exception.method = 'list( self ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, model: str ) -> Dict[ str, Any ]:
		"""Return model metadata.

		Purpose:
			Refresh the cached capabilities for the requested model, even when the same model is selected.

		Args:
			model (str): Nonblank provider model identifier.

		Returns:
			Dict[ str, Any ]: Model metadata.

		Raises:
			Error: The identifier is invalid or the provider cannot retrieve the record.
		"""
		try:
			throw_if( 'model', model )
			self.model = model
			self.load_metadata( )
			return self.metadata
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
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
		self._metadata_model = self.model

	def get_capabilities( self ) -> Dict[ str, Any ]:
		"""Return advertised model capabilities.

		Purpose:
			Read the last retrieved record without making an SDK call. Use retrieve to refresh it.

		Returns:
			Dict[ str, Any ]: Advertised model capabilities.
		"""
		return self.metadata.get( 'capabilities' ) or { }

class Chat( Models ):
	"""Generate text and retain structured provider results.

	Purpose:
		Build streaming and synchronous chat requests and expose text, tool calls and usage.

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
			Initialize the conversation, request options and response fields for the first turn.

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
			Error: The model identifier is invalid or metadata lookup fails.
		"""
		try:
			throw_if( 'model', model )
			self.model = model
			if self._metadata_model != self.model:
				self.load_metadata( )
			return self.reasoning_supported( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'mistral'
			exception.cause = 'Chat'
			exception.method = 'supports_reasoning_model( self, **args ) -> bool'
			Logger( ).write( exception )
			raise exception from e

	def reasoning_supported( self ) -> bool:
		"""Read reasoning support.

		Purpose:
			Check the selected model's advertised thinking capabilities.

		Returns:
			bool: True when the loaded record advertises reasoning.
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
			Dict[ str, Any ]: The JSON schema configuration.
		"""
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
			Error: The prompt or model is invalid or token counting fails.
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
			return self.get_client( ).responses.count_input_tokens( **self.request ).input_tokens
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
			exception.module = 'mistral'
			exception.cause = 'Chat'
			exception.method = 'create_response( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def configure_options( self, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] ] = None, tools: Optional[ List[ Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, temperature: Optional[ float ] = None, top_p: Optional[ float ] = None, model: Optional[ str ] = None ) -> None:
		"""Configure generation options for the selected model.

		Purpose:
			Check limits, message shapes and model capabilities before replacing the current settings.

		Args:
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] ]): Nonempty JSON schema, or None for unstructured output.
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.
			model (Optional[ str ]): Selected model, or None to keep the current selection.

		Returns:
			None: Stores the validated options for streaming or synchronous generation.

		Raises:
			Error: An option is invalid or the model cannot support the requested reasoning mode.
		"""
		try:
			if not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )
			if type( max_tokens ) is not int or max_tokens <= 0:
				raise ValueError( 'max_tokens must be a positive integer.' )
			if reasoning != '' and reasoning not in self.reasoning_options:
				raise ValueError( 'Unsupported reasoning option.' )
			if format is not None and (not isinstance( format, dict ) or not format):
				raise ValueError( 'format must be a nonempty JSON schema.' )
			for items in (tools, history):
				if items is not None and (not isinstance( items, list ) or any( not isinstance( item, dict ) for item in items )):
					raise TypeError( 'tools and history must be lists of dictionaries.' )
			for value in (temperature, top_p):
				if value is not None and (type( value ) not in (int, float) or not 0 <= value <= 1):
					raise ValueError( 'temperature and top_p must be numbers between 0 and 1.' )
			previous_model = self.model
			previous_record = self._metadata_model, self.metadata
			if model is not None:
				self.model = model
			try:
				if reasoning and reasoning != 'none':
					if self._metadata_model != self.model:
						self.load_metadata( )
					if not self.reasoning_supported( ):
						raise ValueError( 'The selected model does not advertise reasoning mode.' )
			except Exception:
				self.model = previous_model
				self._metadata_model, self.metadata = previous_record
				raise
			self.instruct = instruct
			self.max_tokens = max_tokens
			self.reasoning = reasoning
			self.format = format
			self.tools = tools if tools is not None else [ ]
			self.history = history if history is not None else [ ]
			self.temperature = temperature
			self.top_p = top_p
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
			Build a request from settings supplied directly on this instance.

		Returns:
			None: Updates the request on this instance.

		Raises:
			Error: The current configuration is invalid or request construction fails.
		"""
		try:
			self.configure_options( self.instruct, self.max_tokens, self.reasoning, self.format, self.tools, self.history, self.temperature, self.top_p )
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
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] ]): Nonempty JSON schema, or None for unstructured output.
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.

		Returns:
			str: Generated text.

		Raises:
			Error: The input is invalid or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.configure_options( instruct, max_tokens, reasoning, format, tools, history, temperature, top_p, model=model )
			self.prompt = prompt
			self.build_request( )
			self.response = self.get_client( ).chat.complete( **self.request ).model_dump( mode='json' )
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

	def generate_text_stream( self, prompt: str, model: str, instruct: str = '', max_tokens: int = 4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] ] = None, tools: Optional[ List[ Dict[ str, Any ] ] ] = None, history: Optional[ List[ Dict[ str, Any ] ] ] = None, temperature: Optional[ float ] = None, top_p: Optional[ float ] = None ) -> Iterator[ str ]:
		"""Yield generated text fragments.

		Purpose:
			Stream visible output and retain metadata when the stream finishes.

		Args:
			prompt (str): Nonblank user text.
			model (str): Nonblank provider model identifier.
			instruct (str): Optional system instructions, empty by default.
			max_tokens (int): Positive output token limit, default 4096.
			reasoning (str): Reasoning option from reasoning_options, empty for the model default.
			format (Optional[ Dict[ str, Any ] ]): Nonempty JSON schema, or None for unstructured output.
			tools (Optional[ List[ Dict[ str, Any ] ] ]): Native tool definitions, or None to omit tools.
			history (Optional[ List[ Dict[ str, Any ] ] ]): Prior provider messages, or None for a new conversation.
			temperature (Optional[ float ]): Sampling temperature from 0 to 1, omitted by default.
			top_p (Optional[ float ]): Nucleus probability from 0 to 1, omitted by default.

		Returns:
			Iterator[ str ]: Generated text fragments.

		Raises:
			Error: The input is invalid or the response stream fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.configure_options( instruct, max_tokens, reasoning, format, tools, history, temperature, top_p, model=model )
			self.prompt = prompt
			self.build_request( )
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

class Images( Models ):
	"""Analyze images with Mistral.

	Purpose:
		Construct vision messages from local image data and retain provider results.

	Attributes:
		images (List[ str ]): Local image paths.
		file_id (Optional[ str ]): Generated image identifier.
		text (Optional[ str ]): Image analysis prompt.
		instruct (Optional[ str ]): System instructions.
		max_tokens (int): Positive output token limit.
		request (Dict[ str, Any ]): Arguments for the current SDK request.
		response (Dict[ str, Any ]): Most recent provider response.
		output_text (str): Visible text from the last generation.
		prompt (Optional[ str ]): Instructions for the model.
	"""

	images: List[ str ]
	file_id: Optional[ str ]
	text: Optional[ str ]
	instruct: Optional[ str ]
	max_tokens: int
	request: Dict[ str, Any ]
	response: Dict[ str, Any ]
	output_text: str
	prompt: Optional[ str ]

	def __init__( self ) -> None:
		"""Initialize Images state.

		Purpose:
			Initialize image sources, output limits and response storage.

		Returns:
			None.
		"""
		super( ).__init__( )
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
		"""List compatible model identifiers.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'vision' ) ]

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
			if not isinstance( path, str ) and (not isinstance( path, list ) or
				any( not isinstance( item, str ) or not item.strip( ) for item in path )):
				raise ValueError( 'path requires nonblank strings.' )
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
			self.response = self.get_client( ).chat.complete( **self.request ).model_dump( mode='json' )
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
			self.response = self.get_client( ).beta.conversations.start( **self.request ).model_dump( mode='json' )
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
							file = self.get_client( ).files.download( file_id=self.file_id )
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

class Embeddings( Models ):
	"""Embed text and code.

	Purpose:
		Produce one vector per input and retain the provider usage record.

	Attributes:
		text (str | List[ str ]): Text or ordered inputs to embed.
		dimensions (Optional[ int ]): Optional positive embedding width.
		dtype (Optional[ str ]): Embedding output data type.
		request (Dict[ str, Any ]): Arguments for the current SDK request.
		response (Dict[ str, Any ]): Most recent provider response.
	"""

	text: str | List[ str ]
	dimensions: Optional[ int ]
	dtype: Optional[ str ]
	request: Dict[ str, Any ]
	response: Dict[ str, Any ]

	def __init__( self ) -> None:
		"""Initialize Embeddings state.

		Purpose:
			Prepare input and vector settings for the first embedding request.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.text = ''
		self.dimensions = None
		self.dtype = None
		self.request = { }
		self.response = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""List compatible model identifiers.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'embedding' ) ]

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
			if not isinstance( text, str ) and (not isinstance( text, list ) or
				any( not isinstance( item, str ) or not item.strip( ) for item in text )):
				raise ValueError( 'text requires nonblank strings.' )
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
			self.response = self.get_client( ).embeddings.create( **self.request ).model_dump( mode='json' )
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

class TTS( Models ):
	"""Generate speech from text.

	Purpose:
		Synthesize audio with an account voice and decode the returned audio data.

	Attributes:
		text (Optional[ str ]): Text to synthesize.
		voice (Optional[ str ]): Account voice identifier.
		format (Optional[ str ]): Audio output format.
		response (Dict[ str, Any ]): Most recent provider response.
	"""

	text: Optional[ str ]
	voice: Optional[ str ]
	format: Optional[ str ]
	response: Dict[ str, Any ]

	def __init__( self ) -> None:
		"""Initialize TTS state.

		Purpose:
			Initialize the speech input, voice and audio output settings.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.text = None
		self.voice = None
		self.format = None
		self.response = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""List compatible model identifiers.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'audio_speech' ) ]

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
			page = self.get_client( ).audio.voices.search( )
			while page is not None:
				voices.extend( voice.id for voice in page.result.data )
				cursor = page.result.next_page_token
				if not cursor:
					break
				page = self.get_client( ).audio.voices.search( page_token=cursor )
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
			if not isinstance( voice, str ):
				raise TypeError( 'voice must be a string.' )
			if format not in self.format_options:
				raise ValueError( 'Unsupported audio format.' )
			self.text = text
			self.model = model
			self.voice = voice
			self.format = format
			self.response = self.get_client( ).audio.speech.complete( input=self.text, model=self.model,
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

class Transcription( Models ):
	"""Transcribe local audio.

	Purpose:
		Process a local recording with the synchronous or streaming transcription endpoint.

	Attributes:
		path (Optional[ str ]): Local file path.
		language (Optional[ str ]): Optional transcription language code.
		request (Dict[ str, Any ]): Arguments for the current SDK request.
		response (Dict[ str, Any ]): Most recent provider response.
	"""

	path: Optional[ str ]
	language: Optional[ str ]
	request: Dict[ str, Any ]
	response: Dict[ str, Any ]

	def __init__( self ) -> None:
		"""Initialize Transcription state.

		Purpose:
			Prepare local recording and transcript fields.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.path = None
		self.language = None
		self.request = { }
		self.response = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""List compatible model identifiers.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'audio_transcription' ) ]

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
			if not isinstance( path, str ) or not isinstance( language, str ):
				raise TypeError( 'path and language must be strings.' )
			self.path = path
			self.model = model
			self.language = language
			self.build_request( )
			self.response = self.get_client( ).audio.transcriptions.complete( **self.request ).model_dump( mode='json' )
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
			if not isinstance( path, str ) or not isinstance( language, str ):
				raise TypeError( 'path and language must be strings.' )
			self.path = path
			self.model = model
			self.language = language
			self.build_request( )
			self.response = { 'text': '' }
			with self.get_client( ).audio.transcriptions.stream( **self.request ) as stream:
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
		file_ids (List[ str ]): Uploaded document identifiers.
		prompt (Optional[ str ]): Instructions for the model.
		query (Optional[ str ]): Question to answer.
		request (Dict[ str, Any ]): Arguments for the current SDK request.
		response (Dict[ str, Any ]): Most recent provider response.
		output_text (str): Visible text from the last generation.
		max_tokens (int): Positive output token limit.
		page (int): Zero-based page number.
		page_size (int): Positive number of records per page.
		purpose (Optional[ str ]): Intended use of the uploaded file.
		expiry (int): Positive signed URL lifetime in hours.
	"""

	path: Optional[ str ]
	file_id: Optional[ str ]
	file_ids: List[ str ]
	prompt: Optional[ str ]
	query: Optional[ str ]
	request: Dict[ str, Any ]
	response: Dict[ str, Any ]
	output_text: str
	max_tokens: int
	page: int
	page_size: int
	purpose: Optional[ str ]
	expiry: int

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
			if not isinstance( path, str ):
				raise TypeError( 'path must be a string.' )
			self.path = path
			self.purpose = purpose
			source = Path( self.path )
			self.request = { 'file': { 'file_name': source.name, 'content': source.read_bytes( ) }, 'purpose': self.purpose }
			return self.get_client( ).files.upload( **self.request ).model_dump( mode='json' )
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
			return self.get_client( ).files.list( page=self.page, page_size=self.page_size ).model_dump( mode='json' )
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
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
			self.file_id = file_id
			return self.get_client( ).files.retrieve( file_id=self.file_id ).model_dump( mode='json' )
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
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
			self.file_id = file_id
			return self.get_client( ).files.delete( file_id=self.file_id ).model_dump( mode='json' )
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
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
			self.file_id = file_id
			file = self.get_client( ).files.download( file_id=self.file_id )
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
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
			if type( expiry ) is not int or expiry < 1:
				raise ValueError( 'Invalid expiry.' )
			self.file_id = file_id
			self.expiry = expiry
			return self.get_client( ).files.get_signed_url( file_id=self.file_id, expiry=self.expiry ).url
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
			url = self.get_client( ).files.get_signed_url( file_id=self.file_id ).url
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
			self.response = self.get_client( ).chat.complete( **self.request ).model_dump( mode='json' )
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
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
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
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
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
			if not isinstance( file_ids, list ) or any( not isinstance( item, str ) or not item.strip( ) for item in file_ids ):
				raise ValueError( 'file_ids requires nonblank strings.' )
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

class OCR( Models ):
	"""Process uploaded documents.

	Purpose:
		Extract page content, images, tables and optional structured annotations.

	Attributes:
		file_id (Optional[ str ]): Provider file identifier.
		include_images (bool): Include embedded image data.
		table_format (Optional[ str ]): Table representation, markdown or html.
		schema (Optional[ Dict[ str, Any ] ]): Optional JSON schema for document annotations.
		request (Dict[ str, Any ]): Arguments for the current SDK request.
		response (Dict[ str, Any ]): Most recent provider response.
	"""

	file_id: Optional[ str ]
	include_images: bool
	table_format: Optional[ str ]
	schema: Optional[ Dict[ str, Any ] ]
	request: Dict[ str, Any ]
	response: Dict[ str, Any ]

	def __init__( self ) -> None:
		"""Initialize OCR state.

		Purpose:
			Initialize document, table, image and annotation settings.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.file_id = None
		self.include_images = False
		self.table_format = None
		self.schema = None
		self.request = { }
		self.response = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""List compatible model identifiers.

		Purpose:
			Expose the supported choices for this provider operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'ocr' ) ]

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
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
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
			self.response = self.get_client( ).ocr.process( **self.request ).model_dump( mode='json' )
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
		library_ids (List[ str ]): Library identifiers.
		document_id (Optional[ str ]): Indexed document identifier.
		name (Optional[ str ]): Resource name.
		description (Optional[ str ]): Library description.
		page_token (Optional[ str ]): Library continuation cursor.
		page (int): Zero-based document page number.
		page_size (int): Positive number of records per page.
		path (Optional[ str ]): Local file path.
		request (Dict[ str, Any ]): Arguments for the current SDK request.
		response (Dict[ str, Any ]): Most recent provider response.
		query (Optional[ str ]): Question to answer.
		output_text (str): Visible text from the last generation.
	"""

	library_id: Optional[ str ]
	library_ids: List[ str ]
	document_id: Optional[ str ]
	name: Optional[ str ]
	description: Optional[ str ]
	page_token: Optional[ str ]
	page: int
	page_size: int
	path: Optional[ str ]
	request: Dict[ str, Any ]
	response: Dict[ str, Any ]
	query: Optional[ str ]
	output_text: str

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
			return self.get_client( ).beta.libraries.create( name=self.name, description=self.description ).model_dump( mode='json' )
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
			if not isinstance( page_token, str ) or (page_token and not page_token.strip( )):
				raise ValueError( 'Invalid library cursor.' )
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			self.page_token = page_token
			self.page_size = page_size
			self.request = { 'page_size': self.page_size }
			if self.page_token:
				self.request[ 'page_token' ] = self.page_token
			return self.get_client( ).beta.libraries.list( **self.request ).model_dump( mode='json' )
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
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			self.library_id = library_id
			return self.get_client( ).beta.libraries.get( library_id=self.library_id ).model_dump( mode='json' )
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
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			self.library_id = library_id
			self.name = name
			self.description = description
			return self.get_client( ).beta.libraries.update( library_id=self.library_id, name=self.name, description=self.description ).model_dump( mode='json' )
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
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			self.library_id = library_id
			result = self.get_client( ).beta.libraries.delete( library_id=self.library_id )
			return result.model_dump( mode='json' ) if result is not None else { }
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
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			if type( page ) is not int or page < 0:
				raise ValueError( 'Invalid page.' )
			if type( page_size ) is not int or page_size < 1:
				raise ValueError( 'Invalid page_size.' )
			self.library_id = library_id
			self.page = page
			self.page_size = page_size
			return self.get_client( ).beta.libraries.documents.list( library_id=self.library_id, page=self.page, page_size=self.page_size ).model_dump( mode='json' )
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
			if not isinstance( library_id, str ) or not isinstance( document_id, str ):
				raise TypeError( 'library_id and document_id must be strings.' )
			self.library_id = library_id
			self.document_id = document_id
			return self.get_client( ).beta.libraries.documents.get( library_id=self.library_id, document_id=self.document_id ).model_dump( mode='json' )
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
			if not isinstance( library_id, str ) or not isinstance( document_id, str ):
				raise TypeError( 'library_id and document_id must be strings.' )
			self.library_id = library_id
			self.document_id = document_id
			self.get_client( ).beta.libraries.documents.delete( library_id=self.library_id, document_id=self.document_id )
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
			if not isinstance( library_id, str ) or not isinstance( path, str ):
				raise TypeError( 'library_id and path must be strings.' )
			self.library_id = library_id
			self.path = path
			source = Path( self.path )
			self.request = { 'library_id': self.library_id, 'file': { 'file_name': source.name, 'content': source.read_bytes( ) } }
			return self.get_client( ).beta.libraries.documents.upload( **self.request ).model_dump( mode='json' )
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
			self.response = self.get_client( ).beta.conversations.start( **self.request ).model_dump( mode='json' )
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
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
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
			if not isinstance( library_ids, list ) or any( not isinstance( item, str ) or not item.strip( ) for item in library_ids ):
				raise ValueError( 'library_ids requires nonblank strings.' )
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
