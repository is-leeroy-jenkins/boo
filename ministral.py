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
	  Ministral text, media and document services for Boo.
	</summary>
	******************************************************************************************
'''
from __future__ import annotations
import base64
import mimetypes
from pathlib import Path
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

class Images( Models ):
	"""Analyze images with Ministral.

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
			Prepare instance fields without contacting the provider.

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
			Return choices for the selected operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'vision' ) ]

	@property
	def mime_options( self ) -> List[ str ]:
		"""List supported image media types.

		Purpose:
			Return choices for the selected operation.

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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'text', text )
			if not isinstance( text, str ):
				raise TypeError( 'text must be a string.' )
			throw_if( 'path', path )
			if not isinstance( path, (str, list) ) or (isinstance( path, list ) and any( not isinstance( item, str ) or not item.strip( ) for item in path )):
				raise ValueError( 'path requires nonblank strings.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			if not isinstance( prompt, str ):
				raise TypeError( 'prompt must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Prepare instance fields without contacting the provider.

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
			Return choices for the selected operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'embedding' ) ]

	@property
	def encoding_options( self ) -> List[ str ]:
		"""List vector output data types.

		Purpose:
			Return choices for the selected operation.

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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'text', text )
			if not isinstance( text, (str, list) ) or (isinstance( text, list ) and any( not isinstance( item, str ) or not item.strip( ) for item in text )):
				raise ValueError( 'text requires nonblank strings.' )
			if not isinstance( model, str ) or not model.strip( ):
				raise TypeError( 'model must be a string.' )
			if not isinstance( dtype, str ) or not dtype.strip( ):
				raise TypeError( 'dtype must be a string.' )
			self.text = text
			self.model = model
			self.dimensions = dimensions
			self.dtype = dtype
			if self.dimensions is not None and (type( self.dimensions ) is not int or self.dimensions <= 0):
				raise ValueError( 'dimensions must be a positive integer.' )
			if self.dtype not in self.encoding_options:
				raise ValueError( 'Unsupported embedding data type.' )
			self.build_request( )
			self.response = self.get_client( ).embeddings.create( **self.request ).model_dump( mode='json' )
			vectors = self.extract_embeddings( )
			return vectors[ 0 ] if isinstance( self.text, str ) else vectors
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Prepare instance fields without contacting the provider.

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
			Return choices for the selected operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'audio_speech' ) ]

	@property
	def format_options( self ) -> List[ str ]:
		"""List audio formats.

		Purpose:
			Return choices for the selected operation.

		Returns:
			List[ str ]: Audio formats.
		"""
		return [ 'pcm', 'wav', 'mp3', 'flac', 'opus' ]

	def list_voices( self ) -> List[ str ]:
		"""Discover account voices.

		Purpose:
			Read all pages of voice identifiers.

		Returns:
			List[ str ]: Available voice identifiers.

		Raises:
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
			exception.cause = 'TTS'
			exception.method = 'list_voices( self ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception from e

	@property
	def voice_options( self ) -> List[ str ]:
		"""List voice identifiers.

		Purpose:
			Return choices for the selected operation.

		Returns:
			List[ str ]: Voice identifiers.
		"""
		return self.list_voices( )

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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'text', text )
			if not isinstance( text, str ):
				raise TypeError( 'text must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			throw_if( 'voice', voice )
			if not isinstance( voice, str ):
				raise TypeError( 'voice must be a string.' )
			if not isinstance( format, str ) or not format.strip( ):
				raise TypeError( 'format must be a string.' )
			self.text = text
			self.model = model
			self.voice = voice
			self.format = format
			if self.format not in self.format_options:
				raise ValueError( 'Unsupported audio format.' )
			self.response = self.get_client( ).audio.speech.complete( input=self.text, model=self.model,
				voice_id=self.voice, response_format=self.format, stream=False ).model_dump( mode='json' )
			return self.extract_audio( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			return base64.b64decode( self.response[ 'audio_data' ], validate=True )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Prepare instance fields without contacting the provider.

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
			Return choices for the selected operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if (item.get( 'capabilities' ) or { }).get( 'audio_transcription' ) ]

	@property
	def mime_options( self ) -> List[ str ]:
		"""List common input media types.

		Purpose:
			Return choices for the selected operation.

		Returns:
			List[ str ]: Common input media types.
		"""
		return [ 'audio/mpeg', 'audio/wav', 'audio/flac', 'audio/ogg', 'audio/mp4', 'audio/webm' ]

	@property
	def language_options( self ) -> List[ str ]:
		"""List language presets including automatic detection.

		Purpose:
			Return choices for the selected operation.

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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'path', path )
			if not isinstance( path, str ):
				raise TypeError( 'path must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			if not isinstance( language, str ):
				raise TypeError( 'language must be a string.' )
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'path', path )
			if not isinstance( path, str ):
				raise TypeError( 'path must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			if not isinstance( language, str ):
				raise TypeError( 'language must be a string.' )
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
			exception.module = 'ministral'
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

class Files( Ministral ):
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
			Prepare instance fields without contacting the provider.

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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'path', path )
			if not isinstance( path, str ):
				raise TypeError( 'path must be a string.' )
			if not isinstance( purpose, str ) or not purpose.strip( ):
				raise TypeError( 'purpose must be a string.' )
			self.path = path
			self.purpose = purpose
			source = Path( self.path )
			self.request = { 'file': { 'file_name': source.name, 'content': source.read_bytes( ) }, 'purpose': self.purpose }
			return self.get_client( ).files.upload( **self.request ).model_dump( mode='json' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
			exception.cause = 'Files'
			exception.method = 'list( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def retrieve( self, file_id: str ) -> Dict[ str, Any ]:
		"""Retrieve a file.

		Purpose:
			Use the provider file identifier.

		Args:
			file_id (str): Provider file identifier.

		Returns:
			Dict[ str, Any ]: Provider response metadata.

		Raises:
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
			exception.cause = 'Files'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def delete( self, file_id: str ) -> Dict[ str, Any ]:
		"""Delete a file.

		Purpose:
			Use the provider file identifier.

		Args:
			file_id (str): Provider file identifier.

		Returns:
			Dict[ str, Any ]: Provider response metadata.

		Raises:
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			url = self.get_client( ).files.get_signed_url( file_id=self.file_id ).url
			return { 'type': 'document_url', 'document_url': url }
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
			throw_if( 'query', query )
			if not isinstance( query, str ):
				raise TypeError( 'query must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'file_ids', file_ids )
			if not isinstance( file_ids, list ) or any( not isinstance( item, str ) or not item.strip( ) for item in file_ids ):
				raise ValueError( 'file_ids requires nonblank strings.' )
			throw_if( 'prompt', prompt )
			if not isinstance( prompt, str ):
				raise TypeError( 'prompt must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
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
			exception.module = 'ministral'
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
			Prepare instance fields without contacting the provider.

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
			Return choices for the selected operation.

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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
			if not isinstance( model, str ) or not model.strip( ):
				raise TypeError( 'model must be a string.' )
			if not isinstance( include_images, bool ):
				raise TypeError( 'include_images must be boolean.' )
			if not isinstance( table_format, str ) or not table_format.strip( ):
				raise TypeError( 'table_format must be a string.' )
			self.file_id = file_id
			self.model = model
			self.include_images = include_images
			self.table_format = table_format
			self.schema = schema
			if self.table_format not in ( 'markdown', 'html' ):
				raise ValueError( 'Unsupported table format.' )
			self.request = { 'model': self.model, 'document': { 'type': 'file', 'file_id': self.file_id },
				'include_image_base64': self.include_images, 'table_format': self.table_format }
			if self.schema is not None:
				if not isinstance( self.schema, dict ) or not self.schema:
					raise ValueError( 'A nonempty annotation schema is required.' )
				self.request[ 'document_annotation_format' ] = { 'type': 'json_schema',
					'json_schema': { 'name': 'document', 'schema': self.schema } }
			self.response = self.get_client( ).ocr.process( **self.request ).model_dump( mode='json' )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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

class Libraries( Ministral ):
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
			Prepare instance fields without contacting the provider.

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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'name', name )
			if not isinstance( name, str ):
				raise TypeError( 'name must be a string.' )
			if not isinstance( description, str ):
				raise TypeError( 'description must be a string.' )
			self.name = name
			self.description = description
			return self.get_client( ).beta.libraries.create( name=self.name, description=self.description ).model_dump( mode='json' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			throw_if( 'name', name )
			if not isinstance( name, str ):
				raise TypeError( 'name must be a string.' )
			throw_if( 'description', description )
			if not isinstance( description, str ):
				raise TypeError( 'description must be a string.' )
			self.library_id = library_id
			self.name = name
			self.description = description
			return self.get_client( ).beta.libraries.update( library_id=self.library_id, name=self.name, description=self.description ).model_dump( mode='json' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			throw_if( 'document_id', document_id )
			if not isinstance( document_id, str ):
				raise TypeError( 'document_id must be a string.' )
			self.library_id = library_id
			self.document_id = document_id
			return self.get_client( ).beta.libraries.documents.get( library_id=self.library_id, document_id=self.document_id ).model_dump( mode='json' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			throw_if( 'document_id', document_id )
			if not isinstance( document_id, str ):
				raise TypeError( 'document_id must be a string.' )
			self.library_id = library_id
			self.document_id = document_id
			self.get_client( ).beta.libraries.documents.delete( library_id=self.library_id, document_id=self.document_id )
			return True
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			throw_if( 'path', path )
			if not isinstance( path, str ):
				raise TypeError( 'path must be a string.' )
			self.library_id = library_id
			self.path = path
			source = Path( self.path )
			self.request = { 'library_id': self.library_id, 'file': { 'file_name': source.name, 'content': source.read_bytes( ) } }
			return self.get_client( ).beta.libraries.documents.upload( **self.request ).model_dump( mode='json' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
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
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'library_id', library_id )
			if not isinstance( library_id, str ):
				raise TypeError( 'library_id must be a string.' )
			throw_if( 'query', query )
			if not isinstance( query, str ):
				raise TypeError( 'query must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			self.library_id = library_id
			self.query = query
			self.model = model
			self.library_ids = [ self.library_id ]
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'library_ids', library_ids )
			if not isinstance( library_ids, list ) or any( not isinstance( item, str ) or not item.strip( ) for item in library_ids ):
				raise ValueError( 'library_ids requires nonblank strings.' )
			throw_if( 'query', query )
			if not isinstance( query, str ):
				raise TypeError( 'query must be a string.' )
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			self.library_ids = library_ids
			self.query = query
			self.model = model
			return self.answer( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'ministral'
			exception.cause = 'Libraries'
			exception.method = 'survey( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e
