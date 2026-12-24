"""Offline contract tests for Boo's Claude and Mistral wrappers."""
import ast
import json
from pathlib import Path
from unittest.mock import patch
import httpx2
import pytest
from anthropic import Anthropic
from mistralai.client import Mistral
from boogr import Error
import claude
import mistral

@pytest.fixture( params=[ claude, mistral ] )
def provider( request ):
	"""Supply a real provider SDK with a queued, in-memory HTTP transport."""
	module = request.param
	calls = [ ]
	replies = [ ]

	def handle( message: httpx2.Request ) -> httpx2.Response:
		"""Record serialized arguments and return the next provider fixture."""
		calls.append( (message.url.path, json.loads( message.content ) if message.content else { }) )
		reply = replies.pop( 0 )
		if isinstance( reply, str ):
			return httpx2.Response( 200, text=reply, headers={ 'content-type': 'text/event-stream' } )
		return httpx2.Response( 200, json=reply )

	with httpx2.Client( transport=httpx2.MockTransport( handle ) ) as client:
		with patch.object( module.Logger, 'write' ), patch.object( module.cfg, 'ANTHROPIC_API_KEY', None ), patch.object( module.cfg, 'MISTRAL_API_KEY', None ):
			chat = module.Chat( )
			if module is claude:
				chat.client = Anthropic( api_key='test', http_client=client )
			else:
				chat.client = Mistral( api_key='test', client=client )
			yield module, chat, calls, replies

def test_generation( provider ):
	"""Verify native request serialization, history preservation and tool extraction."""
	module, chat, calls, replies = provider
	history = [ { 'role': 'user', 'content': 'first' }, { 'role': 'assistant', 'content': 'answer' } ]
	schema = { 'type': 'object', 'properties': { }, 'additionalProperties': False }
	if module is claude:
		tool = { 'name': 'lookup', 'input_schema': { 'type': 'object' } }
		replies.append( { 'id': 'msg_1', 'model': 'test', 'type': 'message', 'role': 'assistant',
			'content': [ { 'type': 'text', 'text': '{}' }, { 'type': 'tool_use', 'id': 'x', 'name': 'lookup', 'input': { } } ],
			'usage': { 'input_tokens': 4, 'output_tokens': 2 }, 'stop_reason': 'tool_use' } )
	else:
		tool = { 'type': 'function', 'function': { 'name': 'lookup', 'parameters': { 'type': 'object' } } }
		replies.append( { 'id': '1', 'model': 'test', 'created': 1, 'object': 'chat.completion',
			'choices': [ { 'index': 0, 'finish_reason': 'tool_calls', 'message': { 'role': 'assistant', 'content': '{}',
				'tool_calls': [ { 'id': 'x', 'type': 'function', 'function': { 'name': 'lookup', 'arguments': '{}' } } ] } } ],
			'usage': { 'prompt_tokens': 4, 'completion_tokens': 2, 'total_tokens': 6 } } )
	assert chat.generate_text( 'next', 'test', instruct='system', history=history, format=schema, tools=[ tool ] ) == '{}'
	path, body = calls[ 0 ]
	assert len( history ) == 2
	assert body[ 'messages' ][ -1 ][ 'content' ] == 'next'
	assert body[ 'tools' ]
	assert chat.get_tool_calls( )[ 0 ][ 'id' ] == 'x'
	assert chat.get_usage( )[ 'prompt_tokens' ] == 4
	assert chat.get_usage( )[ 'completion_tokens' ] == 2
	assert chat.response[ 'usage' ][ 'total_tokens' ] == 6
	if module is claude:
		assert body[ 'system' ] == 'system'
		assert body[ 'output_config' ][ 'format' ][ 'schema' ] == schema
	else:
		assert body[ 'messages' ][ 0 ][ 'role' ] == 'system'
		assert body[ 'response_format' ][ 'json_schema' ][ 'schema' ] == schema

def test_count( provider ):
	"""Count instructions and input using the dedicated provider endpoint."""
	module, chat, calls, replies = provider
	replies.append( { 'input_tokens': 8, 'object': 'response.input_tokens' } )
	assert chat.count_tokens( 'hello', 'test', 'system' ) == 8
	assert calls[ 0 ][ 0 ].endswith( 'count_tokens' if module is claude else 'input_tokens' )

def test_validation( provider ):
	"""Reject blank input and invalid limits before sending requests."""
	module, chat, calls, replies = provider
	with pytest.raises( Error ):
		chat.generate_text( ' ', 'test' )
	with pytest.raises( Error ):
		chat.generate_text( 'hello', 'test', max_tokens=True )
	with pytest.raises( Error ):
		list( chat.generate_text_stream( 'hello', 'test', max_tokens=-1 ) )
	assert not calls

def test_stream( provider ):
	"""Verify native SSE parsing and retention of final token counts."""
	module, chat, calls, replies = provider
	if module is claude:
		events = [
			{ 'type': 'message_start', 'message': { 'id': 'msg_1', 'model': 'test', 'type': 'message', 'role': 'assistant', 'content': [ ], 'usage': { 'input_tokens': 2, 'output_tokens': 0 } } },
			{ 'type': 'content_block_start', 'index': 0, 'content_block': { 'type': 'text', 'text': '' } },
			{ 'type': 'content_block_delta', 'index': 0, 'delta': { 'type': 'text_delta', 'text': 'ok' } },
			{ 'type': 'content_block_stop', 'index': 0 },
			{ 'type': 'message_delta', 'delta': { 'stop_reason': 'end_turn', 'stop_sequence': None }, 'usage': { 'output_tokens': 1 } },
			{ 'type': 'message_stop' } ]
		replies.append( ''.join( 'event: ' + event[ 'type' ] + '\ndata: ' + json.dumps( event ) + '\n\n' for event in events ) )
	else:
		event = { 'id': '1', 'model': 'test', 'created': 1, 'object': 'chat.completion.chunk',
			'choices': [ { 'index': 0, 'delta': { 'content': 'ok' }, 'finish_reason': 'stop' } ],
			'usage': { 'prompt_tokens': 2, 'completion_tokens': 1, 'total_tokens': 3 } }
		final_event = { 'id': '1', 'model': 'test', 'created': 1, 'object': 'chat.completion.chunk',
			'choices': [ ] }
		replies.append( 'data: ' + json.dumps( event ) + '\n\ndata: ' + json.dumps( final_event ) +
			'\n\ndata: [DONE]\n\n' )
	assert list( chat.generate_text_stream( 'hello', 'test', reasoning='high', stop_sequences=[ '\n\n' ] ) ) == [ 'ok' ]
	assert calls[ 0 ][ 1 ][ 'stop_sequences' if module is claude else 'stop' ] == [ '\n\n' ]
	assert len( calls ) == 1
	assert calls[ 0 ][ 0 ].endswith( '/messages' if module is claude else '/chat/completions' )
	assert chat.get_output_text( ) == 'ok'
	assert chat.get_usage( )[ 'prompt_tokens' ] == 2
	assert chat.get_usage( )[ 'completion_tokens' ] == 1
	assert chat.response[ 'usage' ][ 'total_tokens' ] == 3

def test_local_model_options( provider: tuple ) -> None:
	"""Check model choices offline.

	Purpose:
		Access every model selector without credentials or a provider client.

	Args:
		provider (tuple): Isolated provider fixture.

	Returns:
		None.
	"""
	module, _, calls, _ = provider
	wrappers = [ module.Chat, module.Images ]
	if module is mistral:
		wrappers.extend( [ mistral.Embeddings, mistral.TTS, mistral.Transcription, mistral.OCR ] )
	for wrapper in wrappers:
		options = wrapper( ).model_options
		assert options and all( isinstance( item, str ) and item for item in options )
	assert not calls

def test_invalid_reasoning_option( provider: tuple ) -> None:
	"""Reject an invalid reasoning option locally.

	Purpose:
		Check that an invalid setting never triggers a model lookup or generation.

	Args:
		provider (tuple): Offline chat and HTTP request history.

	Returns:
		None.
	"""
	_, chat, calls, _ = provider
	with pytest.raises( Error, match='Unsupported reasoning option' ):
		chat.generate_text( 'question', 'custom-id', reasoning='invalid' )
	assert not calls

def test_model_reasoning_options( provider: tuple ) -> None:
	"""Verify model-specific reasoning and usable tool selections.

	Purpose:
		Reject unsupported settings before an API call and preserve the existing text mode.

	Args:
		provider (tuple): Offline wrapper, recorded requests and response fixtures.

	Returns:
		None.
	"""
	module, chat, calls, _ = provider
	if module is claude:
		assert 'none' not in chat.get_reasoning_options( 'claude-sonnet-5-6' )
		assert 'none' not in chat.get_reasoning_options( 'claude-opus-5-6' )
		assert 'none' in chat.get_reasoning_options( 'claude-haiku-5-5' )
		assert chat.tool_options == [ 'web_search', 'web_fetch', 'code_execution' ]
		assert chat.choice_options == [ 'auto', 'none' ]
		with pytest.raises( Error, match='Unsupported reasoning option' ):
			chat.generate_text( 'question', 'claude-sonnet-5-6', reasoning='none' )
	else:
		assert chat.get_reasoning_options( 'mistral-large-latest' ) == [ 'low', 'medium', 'high' ]
		assert chat.get_reasoning_options( 'mistral-small-latest' ) == [ 'none', 'high' ]
		assert chat.tool_options == [ 'web_search', 'code_interpreter' ]
		with pytest.raises( Error, match='Unsupported reasoning option' ):
			chat.generate_text( 'question', 'mistral-large-latest', reasoning='none' )
	assert not calls


def test_missing_credentials( provider ):
	"""Allow construction without credentials and fail at the provider boundary."""
	module, chat, calls, replies = provider
	with pytest.raises( Error, match='API_KEY' ):
		module.Chat( ).generate_text( 'hello', 'test' )

def test_mistral_response( monkeypatch: pytest.MonkeyPatch ):
	"""Verify stateless Responses API text extraction with the installed SDK."""
	def respond( message: httpx2.Request ) -> httpx2.Response:
		"""Return a completed response containing a single text block."""
		assert json.loads( message.content )[ 'input' ] == 'hello'
		return httpx2.Response( 200, json={ 'id': 'resp_1', 'model': 'test', 'created_at': 1,
			'parallel_tool_calls': True, 'tool_choice': 'auto', 'tools': [ ], 'object': 'response',
			'output': [ { 'type': 'message', 'id': 'msg_1', 'status': 'completed', 'role': 'assistant',
				'content': [ { 'type': 'output_text', 'text': 'ok', 'annotations': [ ] } ] } ] } )

	monkeypatch.setattr( mistral.cfg, 'MISTRAL_API_KEY', None )
	with httpx2.Client( transport=httpx2.MockTransport( respond ) ) as client:
		chat = mistral.Chat( )
		chat.client = Mistral( api_key='test', client=client )
		assert chat.create_response( 'hello', 'test' )[ 'id' ] == 'resp_1'
		assert chat.get_output_text( ) == 'ok'

def test_reasoning( provider ):
	"""Keep native reasoning settings separate from ordinary generation defaults."""
	module, chat, calls, replies = provider
	if module is claude:
		replies.extend( [
			{ 'id': 'msg_1', 'type': 'message', 'role': 'assistant', 'model': 'test',
				'content': [ { 'type': 'text', 'text': 'ok', 'citations': [ { 'type': 'web_search_result_location', 'url': 'https://example.com' } ] } ],
				'usage': { 'input_tokens': 8, 'output_tokens': 1 } } ] )
		assert chat.generate_text( 'hello', 'test', reasoning='high', cache=True, tools=[ { 'type': 'web_search' } ] ) == 'ok'
		body = calls[ 0 ][ 1 ]
		assert body[ 'thinking' ][ 'type' ] == 'adaptive'
		assert body[ 'cache_control' ][ 'type' ] == 'ephemeral'
		assert body[ 'output_config' ][ 'effort' ] == 'high'
		assert body[ 'tools' ][ 0 ][ 'name' ] == 'web_search'
		assert chat.get_citations( )[ 0 ][ 'url' ] == 'https://example.com'
	else:
		replies.extend( [
			{ 'id': '1', 'model': 'test', 'created': 1, 'object': 'chat.completion',
				'choices': [ { 'index': 0, 'finish_reason': 'stop', 'message': { 'role': 'assistant', 'content': 'ok' } } ],
				'usage': { 'prompt_tokens': 4, 'completion_tokens': 2, 'total_tokens': 6 } } ] )
		assert chat.generate_text( 'hello', 'test', reasoning='high', temperature=0.0 ) == 'ok'
		assert calls[ 0 ][ 1 ][ 'reasoning_effort' ] == 'high'
		assert calls[ 0 ][ 1 ][ 'temperature' ] == 0.0
	assert len( calls ) == 1
	assert calls[ 0 ][ 0 ].endswith( '/messages' if module is claude else '/chat/completions' )

@pytest.mark.parametrize( 'wrapper', [
	claude.Claude, claude.Chat, claude.Images, claude.Files,
	mistral.Mistral, mistral.Chat, mistral.Images, mistral.Embeddings,
	mistral.TTS, mistral.Transcription, mistral.Files, mistral.OCR, mistral.Libraries,
] )
def test_provider_initialization( wrapper: type, monkeypatch: pytest.MonkeyPatch ) -> None:
	"""Verify SDK binding without sending provider requests.

	Purpose:
		Exercise both credential paths and catch stale base classes or SDK name collisions.

	Args:
		wrapper (type): Provider class under test.
		monkeypatch (pytest.MonkeyPatch): Isolated configuration overrides.

	Returns:
		None.
	"""
	is_claude = issubclass( wrapper, claude.Claude )
	assert is_claude or issubclass( wrapper, mistral.Mistral )
	module = claude if is_claude else mistral
	key = 'ANTHROPIC_API_KEY' if is_claude else 'MISTRAL_API_KEY'
	monkeypatch.setattr( module.cfg, key, None )
	assert wrapper( ).client is None
	monkeypatch.setattr( module.cfg, key, 'offline-test' )
	instance = wrapper( )
	assert instance.api_key == 'offline-test'
	with instance.get_client( ) as client:
		assert isinstance( client, Anthropic if is_claude else Mistral )

def test_nested_error_logging( provider: tuple ) -> None:
	"""Check propagation across nested streaming calls.

	Purpose:
		Ensure a missing credential produces one log entry with the original method and cause.

	Args:
		provider (tuple): SDK fixture with provider credentials disabled.

	Returns:
		None.
	"""
	module, _, calls, _ = provider
	with patch.object( module.Logger, 'write' ) as write:
		with pytest.raises( Error ) as failure:
			list( module.Chat( ).generate_text_stream( 'hello', 'test', reasoning='high' ) )
		error = failure.value
		write.assert_called_once_with( error )
		assert error.module == module.__name__
		assert error.cause == ('Claude' if module is claude else 'Mistral')
		assert error.method.startswith( 'get_client( self )' )
		assert error.__cause__ is error.error
		assert isinstance( error.error, ValueError )
	assert not calls

def test_model_selection_without_discovery( provider: tuple ) -> None:
	"""Prepare requests for identifiers outside the local suggestions.

	Purpose:
		Ensure changing models with reasoning enabled requires no metadata call.

	Args:
		provider (tuple): Offline provider and recorded requests.

	Returns:
		None.
	"""
	_, chat, calls, _ = provider
	chat.prompt = 'question'
	for model in ( 'custom-one', 'custom-two' ):
		chat.configure_options( model=model, reasoning='high' )
		chat.prepare_request( )
		assert chat.request[ 'model' ] == model
	assert not calls

def test_invalid_generation_state( provider: tuple ) -> None:
	"""Protect a previously configured turn from invalid options.

	Purpose:
		Check synchronous and streaming failures before any network request.

	Args:
		provider (tuple): Provider and its offline chat client.

	Returns:
		None.
	"""
	module, chat, calls, _ = provider
	chat.configure_options( model='known', max_tokens=128, instruct='brief' )
	chat.prompt = 'original'
	with patch.object( chat, 'configure_options', wraps=chat.configure_options ) as configure:
		chat.prepare_request( )
		configure.assert_not_called( )
	assert chat.request[ 'max_tokens' ] == 128
	messages = [ { 'role': 'user', 'content': 'original' } ]
	if module is claude:
		assert chat.request[ 'system' ] == 'brief'
	else:
		messages.insert( 0, { 'role': 'system', 'content': 'brief' } )
		assert 'system' not in chat.request
	assert chat.request[ 'messages' ] == messages
	previous = chat.request
	with pytest.raises( Error ):
		chat.generate_text( 'new', 'other', history=[ None ] )
	with pytest.raises( Error ):
		list( chat.generate_text_stream( 'new', 'other', max_tokens=False ) )
	assert chat.request is previous
	assert (chat.model, chat.prompt, chat.max_tokens, chat.instruct) == ('known', 'original', 128, 'brief')
	assert not calls

@pytest.mark.parametrize( 'module', [ claude, mistral ] )
def test_required_argument_guards( module: object ) -> None:
	"""Check the validation convention independently of SDK behavior.

	Purpose:
		Require one throw_if guard per mandatory argument and flag additional direct
		type or whitespace checks on mandatory strings.

	Args:
		module (object): Provider module under review.

	Returns:
		None.
	"""
	tree = ast.parse( Path( module.__file__ ).read_text( encoding='utf-8' ) )
	for wrapper in tree.body:
		if not isinstance( wrapper, ast.ClassDef ):
			continue
		for method in wrapper.body:
			if not isinstance( method, ast.FunctionDef ) or method.name == '__init__':
				continue
			args = method.args
			required = args.args[ 1:len( args.args ) - len( args.defaults ) ]
			calls = [ node for node in ast.walk( method ) if isinstance( node, ast.Call ) ]
			for arg in required:
				label = f'{wrapper.name}.{method.name}({arg.arg})'
				guards = [ call for call in calls if ast.unparse( call.func ) == 'throw_if'
					and len( call.args ) == 2 and ast.unparse( call.args[ 1 ] ) == arg.arg ]
				assert len( guards ) == 1, label
				if ast.unparse( arg.annotation ) != 'str':
					continue
				for call in calls:
					function = ast.unparse( call.func )
					if function in ( 'isinstance', 'type' ) and call.args:
						assert ast.unparse( call.args[ 0 ] ) != arg.arg, label
					assert function != f'{arg.arg}.strip', label

@pytest.mark.parametrize( 'limit', [ 0, -1, False, 1.5 ] )
def test_manual_token_limit( provider: tuple, limit: object ) -> None:
	"""Reject invalid manually assigned output limits.

	Purpose:
		Protect the preceding turn when preparation fails before an SDK call.

	Args:
		provider (tuple): Offline client, wrapper and HTTP queues.
		limit (object): Invalid output limit.

	Returns:
		None.
	"""
	_, chat, calls, _ = provider
	chat.configure_options( model='test', max_tokens=64 )
	chat.prompt = 'test'
	chat.prepare_request( )
	previous = chat.request
	chat.max_tokens = limit
	with pytest.raises( Error, match='max_tokens' ):
		chat.prepare_request( )
	assert chat.request is previous
	assert not calls
