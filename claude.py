'''
	******************************************************************************************
	    Assembly:                Boo
	    Filename:                claude.py
	    Author:                  Terry D. Eppler
	    Created:                 12-20-2026

	    Last Modified By:        Terry D. Eppler
	    Last Modified On:        12-20-2026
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
from typing import Any, Dict, Iterator, List, Optional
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
		Initialize the Anthropic SDK from Boo configuration.

	Attributes:
		api_key (Optional[ str ]): Provider credential from config.py.
		client (Optional[ Anthropic ]): Configured SDK client when credentials exist.
		model (Optional[ str ]): Current model identifier.
	"""

	api_key: Optional[ str ]
	client: Optional[ Anthropic ]
	model: Optional[ str ]

	def __init__( self ) -> None:
		"""Initialize provider state.

		Purpose:
			Prepare the client and instance fields without issuing a request.

		Returns:
			None.
		"""
		self.api_key = cfg.ANTHROPIC_API_KEY
		self.client = Anthropic( api_key=self.api_key ) if self.api_key else None
		self.model = None

	def get_client( self ) -> Anthropic:
		"""Return the configured SDK client.

		Purpose:
			Report missing configuration only when a provider operation requires it.

		Returns:
			Anthropic: The configured sdk client.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			if self.client is None:
				raise ValueError( 'ANTHROPIC_API_KEY is not configured.' )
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

class Models( Claude ):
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
			return [ item.model_dump( mode='json' ) for item in self.get_client( ).models.list( ) ]
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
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
			exception.module = 'claude'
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
		cache (bool): Use ephemeral prompt caching.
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
	cache: bool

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
		self.cache = False

	@property
	def model_options( self ) -> List[ str ]:
		"""Return available chat model identifiers.

		Purpose:
			Filter the provider catalog for usable text models.

		Returns:
			List[ str ]: Available chat model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if item.get( 'lifecycle' ) != 'retired' ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Return supported reasoning options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported reasoning options.
		"""
		return [ 'adaptive', 'low', 'medium', 'high', 'xhigh', 'max' ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Return supported tool options.

		Purpose:
			Expose wrapper choices subject to individual model support.

		Returns:
			List[ str ]: Supported tool options.
		"""
		return [ 'custom', 'web_search' ]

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
			Inspect provider metadata for adaptive thinking.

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
			exception.module = 'claude'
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
		thinking = capabilities.get( 'thinking' ) or { }
		modes = thinking.get( 'types' ) or { }
		return (modes.get( 'adaptive' ) or { }).get( 'supported' ) is True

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
			Dict[ str, Any ]: The json schema configuration.
		"""
		return { 'type': 'json_schema', 'schema': self.format }

	def build_tools( self ) -> List[ Dict[ str, Any ] ]:
		"""Return native tool definitions.

		Purpose:
			Keep provider-specific schemas intact. Expand the web search shortcut.

		Returns:
			List[ Dict[ str, Any ] ]: Native tool definitions.
		"""
		return [ { 'type': 'web_search_20250305', 'name': 'web_search' } if tool == {
			'type': 'web_search' } else tool for tool in self.tools ]

	def build_thinking( self ) -> Dict[ str, Any ]:
		"""Return adaptive thinking configuration.

		Purpose:
			Use adaptive thinking with effort set separately in the output configuration.

		Returns:
			Dict[ str, Any ]: Adaptive thinking configuration.
		"""
		return { 'type': 'adaptive' }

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
		self.request = { 'model': self.model, 'messages': self.build_input( ),
			'max_tokens': self.max_tokens }
		if self.tools:
			self.request[ 'tools' ] = self.build_tools( )
		if self.instruct:
			self.request[ 'system' ] = self.instruct
		if self.cache:
			self.request[ 'cache_control' ] = { 'type': 'ephemeral' }
		output = { }
		if self.reasoning:
			self.request[ 'thinking' ] = self.build_thinking( )
			if self.reasoning != 'adaptive':
				output[ 'effort' ] = self.reasoning
		if self.format:
			output[ 'format' ] = self.build_response_format( )
		if output:
			self.request[ 'output_config' ] = output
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
			self.request = { 'model': self.model,
				'messages': [ { 'role': 'user', 'content': self.prompt } ] }
			if self.instruct:
				self.request[ 'system' ] = self.instruct
			return self.get_client( ).messages.count_tokens( **self.request ).input_tokens
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Chat'
			exception.method = 'count_tokens( self, **args ) -> int'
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
			if not isinstance( self.cache, bool ):
				raise TypeError( 'cache must be a boolean.' )
			if self.reasoning and self.reasoning != 'none':
				self.load_metadata( )
				if not self.reasoning_supported( ):
					raise ValueError( 'The selected model does not advertise the requested reasoning mode.' )
				if self.reasoning != 'adaptive':
					effort = self.get_capabilities( ).get( 'effort' ) or { }
					if not (effort.get( self.reasoning ) or { }).get( 'supported' ):
						raise ValueError( 'The selected model does not support this effort.' )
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

	def generate_text( self, prompt: str, model: str, instruct: str = '', max_tokens: int=4096,
		reasoning: str = '', format: Optional[ Dict[ str, Any ] ] = None,
		tools: Optional[ List[ Dict[ str, Any ] ] ] = None,
		history: Optional[ List[ Dict[ str, Any ] ] ] = None, cache: bool = False ) -> str:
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
			cache (bool): Enable ephemeral caching, disabled by default.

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
			self.cache = cache
			self.prepare_request( )
			self.response = self.get_client( ).messages.create(
				**self.request ).model_dump( mode='json' )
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

	def generate_text_stream( self, prompt: str, model: str, instruct: str = '',
		max_tokens: int=4096, reasoning: str = '', format: Optional[ Dict[ str, Any ] ] = None,
		tools: Optional[ List[ Dict[ str, Any ] ] ] = None,
		history: Optional[ List[ Dict[ str, Any ] ] ] = None,
		cache: bool = False ) -> Iterator[ str ]:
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
			cache (bool): Enable ephemeral caching, disabled by default.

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
			self.cache = cache
			self.prepare_request( )
			with self.get_client( ).messages.stream( **self.request ) as stream:
				yield from stream.text_stream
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
			Read function calls from the latest generation.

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

class Images( Models ):
	"""Analyze images with Claude.

	Purpose:
		Construct vision messages from local image data and retain provider results.

	Attributes:
		images (List[ str ]): Local image paths.
		text (Optional[ str ]): Image analysis prompt.
		instruct (Optional[ str ]): System instructions.
		max_tokens (int): Positive output token limit.
		request (Dict[ str, Any ]): Arguments for the current SDK request.
		response (Dict[ str, Any ]): Most recent provider response.
		output_text (str): Visible text from the last generation.
	"""

	images: List[ str ]
	text: Optional[ str ]
	instruct: Optional[ str ]
	max_tokens: int
	request: Dict[ str, Any ]
	response: Dict[ str, Any ]
	output_text: str

	def __init__( self ) -> None:
		"""Initialize Images state.

		Purpose:
			Prepare instance fields without contacting the provider.

		Returns:
			None.
		"""
		super( ).__init__( )
		self.images = [ ]
		self.text = None
		self.instruct = None
		self.max_tokens = 4096
		self.request = { }
		self.response = { }
		self.output_text = ''

	@property
	def model_options( self ) -> List[ str ]:
		"""List compatible model identifiers.

		Purpose:
			Return choices for the selected operation.

		Returns:
			List[ str ]: Compatible model identifiers.
		"""
		return [ item[ 'id' ] for item in self.list( ) if
			((item.get( 'capabilities' ) or { }).get( 'image_input' ) or { }).get( 'supported' ) ]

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

	def analyze( self, text: str, path: str | List[ str ], model: str, instruct: str = '',
		max_tokens: int=4096 ) -> str:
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
				self.request[ 'system' ] = self.instruct
			self.response = self.get_client( ).messages.create( **self.request ).model_dump( mode='json' )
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
		file_ids (List[ str ]): Uploaded document identifiers.
		prompt (Optional[ str ]): Instructions for the model.
		query (Optional[ str ]): Question to answer.
		request (Dict[ str, Any ]): Arguments for the current SDK request.
		response (Dict[ str, Any ]): Most recent provider response.
		output_text (str): Visible text from the last generation.
		max_tokens (int): Positive output token limit.
		limit (int): Number of records to return, from 1 to 1000.
		page (Optional[ str ]): Cursor from the previous response.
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
	limit: int
	page: Optional[ str ]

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
		self.limit = 100
		self.page = None

	def upload( self, path: str ) -> Dict[ str, Any ]:
		"""Upload a local file.

		Purpose:
			Return the provider metadata and new identifier.

		Args:
			path (str): Local file path.

		Returns:
			Dict[ str, Any ]: Uploaded file metadata.

		Raises:
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'path', path )
			if not isinstance( path, str ):
				raise TypeError( 'path must be a string.' )
			self.path = path
			return self.get_client( ).files.upload( file=Path( self.path ) ).model_dump( mode='json' )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'upload( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception from e

	def list( self, limit: int=100, page: str = '' ) -> Dict[ str, Any ]:
		"""List files.

		Purpose:
			Return one page with provider pagination metadata.

		Args:
			limit (int): Page size from 1 to 1000. Defaults to 100.
			page (str): Opaque next_page cursor, empty for the first page.

		Returns:
			Dict[ str, Any ]: File listing and pagination metadata.

		Raises:
			Error: If validation or provider processing fails.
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
			return self.get_client( ).files.list( **self.request ).model_dump( mode='json' )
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
			return self.get_client( ).files.retrieve_metadata( 
				file_id=self.file_id ).model_dump( mode='json' )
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
			return self.get_client( ).files.delete( 
				file_id=self.file_id ).model_dump( mode='json' )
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
			Error: If validation or provider processing fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ):
				raise TypeError( 'file_id must be a string.' )
			self.file_id = file_id
			if not self.get_client( ).files.retrieve_metadata( file_id=self.file_id ).downloadable:
				raise ValueError( 'Only downloadable Claude artifacts can be retrieved.' )
			file = self.get_client( ).files.download( file_id=self.file_id )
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
			Error: If validation or provider processing fails.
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
			self.response = self.get_client( ).messages.create( **self.request ).model_dump( mode='json' )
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

	def summarize( self, file_id: str, model: str, max_tokens: int=4096 ) -> str:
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
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'summarize( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def search( self, file_id: str, query: str, model: str, max_tokens: int=4096 ) -> str:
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
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'search( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e

	def survey( self, file_ids: List[ str ], prompt: str, model: str, max_tokens: int=4096 ) -> str:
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
			exception.module = 'claude'
			exception.cause = 'Files'
			exception.method = 'survey( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception from e
