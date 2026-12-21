"""Offline contract tests for Boo's Claude and Mistral wrappers."""
import json
from unittest.mock import patch
import httpx2
import pytest
from anthropic import Anthropic
from mistralai.client import Mistral
from boogr import Error
import claude
import ministral

@pytest.fixture( params=[ claude, ministral ] )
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
	assert chat.get_usage( )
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
		replies.append( 'data: ' + json.dumps( event ) + '\n\ndata: [DONE]\n\n' )
	assert list( chat.generate_text_stream( 'hello', 'test' ) ) == [ 'ok' ]
	assert chat.get_output_text( ) == 'ok'
	assert chat.get_usage( )

def test_discovery( provider ):
	"""Read provider catalogs and verify model-specific reasoning checks."""
	module, chat, calls, replies = provider
	if module is claude:
		model = { 'id': 'test', 'type': 'model', 'display_name': 'Test', 'created_at': '2026-01-01T00:00:00Z',
			'lifecycle': 'active', 'capabilities': { 'thinking': { 'supported': True, 'types': { 'adaptive': { 'supported': True } } } } }
	else:
		model = { 'id': 'test', 'object': 'model', 'type': 'base', 'capabilities': { 'completion_chat': True, 'reasoning': True } }
	replies.extend( [ { 'data': [ model ], 'has_more': False, 'object': 'list' }, model, model ] )
	assert chat.model_options == [ 'test' ]
	assert chat.retrieve( 'test' )[ 'id' ] == 'test'
	assert chat.supports_reasoning_model( 'test' )

def test_unavailable_model( provider ):
	"""Do not send a generation request for an unsupported reasoning model."""
	module, chat, calls, replies = provider
	replies.append( { 'id': 'test', 'type': 'model' if module is claude else 'base', 'capabilities': { 'reasoning': False } } )
	with pytest.raises( Error ) as failure:
		chat.generate_text( 'test', 'test', reasoning='high' )
	assert isinstance( failure.value.error, ValueError )
	assert 'does not advertise' in str( failure.value.error )
	assert len( calls ) == 1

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

	monkeypatch.setattr( ministral.cfg, 'MISTRAL_API_KEY', None )
	with httpx2.Client( transport=httpx2.MockTransport( respond ) ) as client:
		chat = ministral.Chat( )
		chat.client = Mistral( api_key='test', client=client )
		assert chat.create_response( 'hello', 'test' )[ 'id' ] == 'resp_1'
		assert chat.get_output_text( ) == 'ok'

def test_reasoning( provider ):
	"""Keep native reasoning settings separate from ordinary generation defaults."""
	module, chat, calls, replies = provider
	if module is claude:
		replies.extend( [
			{ 'id': 'test', 'type': 'model', 'capabilities': {
				'thinking': { 'types': { 'adaptive': { 'supported': True } } },
				'effort': { 'high': { 'supported': True } } } },
			{ 'id': 'msg_1', 'type': 'message', 'role': 'assistant', 'model': 'test',
				'content': [ { 'type': 'text', 'text': 'ok', 'citations': [ { 'type': 'web_search_result_location', 'url': 'https://example.com' } ] } ],
				'usage': { 'input_tokens': 8, 'output_tokens': 1 } } ] )
		assert chat.generate_text( 'hello', 'test', reasoning='high', cache=True, tools=[ { 'type': 'web_search' } ] ) == 'ok'
		body = calls[ 1 ][ 1 ]
		assert body[ 'thinking' ][ 'type' ] == 'adaptive'
		assert body[ 'cache_control' ][ 'type' ] == 'ephemeral'
		assert body[ 'output_config' ][ 'effort' ] == 'high'
		assert body[ 'tools' ][ 0 ][ 'name' ] == 'web_search'
		assert chat.get_citations( )[ 0 ][ 'url' ] == 'https://example.com'
	else:
		replies.extend( [
			{ 'id': 'test', 'type': 'base', 'capabilities': { 'reasoning': True } },
			{ 'id': '1', 'model': 'test', 'created': 1, 'object': 'chat.completion',
				'choices': [ { 'index': 0, 'finish_reason': 'stop', 'message': { 'role': 'assistant', 'content': 'ok' } } ],
				'usage': { 'prompt_tokens': 4, 'completion_tokens': 2, 'total_tokens': 6 } } ] )
		assert chat.generate_text( 'hello', 'test', reasoning='high', temperature=0.0 ) == 'ok'
		assert calls[ 1 ][ 1 ][ 'reasoning_effort' ] == 'high'
		assert calls[ 1 ][ 1 ][ 'temperature' ] == 0.0
