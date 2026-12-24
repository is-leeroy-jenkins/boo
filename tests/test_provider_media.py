"""Exercise Boo media and document workflows through offline SDK transports."""
import json
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import httpx2
import pytest
from anthropic import Anthropic
from mistralai.client import Mistral

import claude
import mistral
from boogr import Error

CLAUDE_MESSAGE = { 'id': 'msg_1', 'type': 'message', 'model': 'test', 'role': 'assistant',
	'content': [ { 'type': 'text', 'text': 'answer' } ], 'usage': { 'input_tokens': 2, 'output_tokens': 1 } }
MISTRAL_MESSAGE = { 'id': '1', 'model': 'test', 'created': 1, 'object': 'chat.completion',
	'choices': [ { 'index': 0, 'finish_reason': 'stop', 'message': { 'role': 'assistant', 'content': 'answer' } } ],
	'usage': { 'prompt_tokens': 2, 'completion_tokens': 1, 'total_tokens': 3 } }
CLAUDE_FILE = { 'id': 'file_1', 'type': 'file', 'filename': 'source.pdf', 'size_bytes': 3,
	'mime_type': 'application/pdf', 'created_at': '2026-01-01T00:00:00Z', 'downloadable': False }
MISTRAL_FILE = { 'id': 'file_1', 'object': 'file', 'filename': 'source.pdf', 'bytes': 3,
	'created_at': 1, 'purpose': 'ocr', 'source': 'upload', 'sample_type': 'ocr', 'deleted': False }

@pytest.fixture
def transport( ) -> Iterator[ tuple ]:
	"""Route both SDKs to queued responses and record the serialized requests."""
	requests = [ ]
	replies = [ ]

	def handle( request: httpx2.Request ) -> httpx2.Response:
		"""Consume one queued response per HTTP call."""
		request.read( )
		requests.append( request )
		reply = replies.pop( 0 )
		if isinstance( reply, httpx2.Response ):
			return reply
		return httpx2.Response( 200, json=reply )

	with httpx2.Client( transport=httpx2.MockTransport( handle ) ) as client:
		with patch.object( claude.Logger, 'write' ), patch.object( claude.cfg, 'ANTHROPIC_API_KEY', None ), patch.object( mistral.cfg, 'MISTRAL_API_KEY', None ):
			yield Anthropic( api_key='test', http_client=client ), Mistral( api_key='test', client=client ), requests, replies

@pytest.mark.parametrize( 'module', [ claude, mistral ] )
def test_images( transport: tuple, tmp_path: Path, module: object ) -> None:
	"""Check multi-image payloads and rejection of unsupported files."""
	anthropic, mistral_client, calls, replies = transport
	images = module.Images( )
	images.client = anthropic if module is claude else mistral_client
	path = tmp_path / 'test.png'
	path.write_bytes( b'png' )
	replies.append( CLAUDE_MESSAGE if module is claude else MISTRAL_MESSAGE )
	assert images.analyze( 'describe', [ str( path ), str( path ) ], 'test', instruct='brief' ) == 'answer'
	content = json.loads( calls[ 0 ].content )[ 'messages' ][ -1 ][ 'content' ]
	assert len( content ) == 3
	assert content[ 0 ][ 'type' ] == ('image' if module is claude else 'image_url')
	assert images.get_output_text( ) == 'answer'
	with pytest.raises( Error ):
		images.analyze( 'describe', 'bad.exe', 'test' )
	assert len( calls ) == 1

@pytest.mark.parametrize( 'module', [ claude, mistral ] )
def test_documents( transport: tuple, module: object ) -> None:
	"""Check uploaded references, signed URLs and document selection."""
	anthropic, mistral_client, calls, replies = transport
	files = module.Files( )
	files.client = anthropic if module is claude else mistral_client
	for count in [ 1, 1, 2 ]:
		for _ in range( count ):
			replies.append( CLAUDE_FILE if module is claude else MISTRAL_FILE )
			if module is mistral:
				replies.append( { 'url': 'https://example.org/document.pdf' } )
		replies.append( CLAUDE_MESSAGE if module is claude else MISTRAL_MESSAGE )
	assert files.summarize( 'file_1', 'test' ) == 'answer'
	assert files.search( 'file_1', 'find', 'test' ) == 'answer'
	assert files.survey( [ 'file_1', 'file_2' ], 'compare', 'test' ) == 'answer'
	blocks = json.loads( calls[ -1 ].content )[ 'messages' ][ 0 ][ 'content' ]
	assert len( blocks ) == 3
	if module is claude:
		assert blocks[ 1 ][ 'source' ][ 'file_id' ] == 'file_2'
	else:
		assert blocks[ 0 ][ 'document_url' ].endswith( '.pdf' )

@pytest.mark.parametrize( 'module', [ claude, mistral ] )
def test_files( transport: tuple, module: object, tmp_path: Path ) -> None:
	"""Exercise multipart upload, metadata, listing, download eligibility and deletion."""
	anthropic, mistral_client, calls, replies = transport
	files = module.Files( )
	files.client = anthropic if module is claude else mistral_client
	source = tmp_path / 'source.pdf'
	source.write_bytes( b'pdf' )
	record = CLAUDE_FILE if module is claude else MISTRAL_FILE
	replies.extend( [ record, record, { 'data': [ record ], 'object': 'list', 'has_more': False } ] )
	assert files.upload( str( source ) )[ 'id' ] == 'file_1'
	assert b'source.pdf' in calls[ 0 ].content
	assert files.retrieve( 'file_1' )[ 'filename' ] == 'source.pdf'
	assert files.list( )[ 'data' ][ 0 ][ 'id' ] == 'file_1'
	if module is claude:
		replies.extend( [ record, dict( record, downloadable=True ) ] )
		with pytest.raises( Error ) as failure:
			files.download( 'file_1' )
		assert isinstance( failure.value.error, ValueError )
	else:
		replies.append( { 'url': 'https://example.org/download' } )
		assert files.get_signed_url( 'file_1' ).endswith( 'download' )
	replies.extend( [ httpx2.Response( 200, content=b'pdf', headers={ 'content-type': 'application/octet-stream' } ),
		{ 'id': 'file_1', 'type': 'file_deleted', 'object': 'file', 'deleted': True } ] )
	with patch.object( files, 'get_client', wraps=files.get_client ) as get_client:
		assert files.download( 'file_1' ) == b'pdf'
		get_client.assert_called_once_with( )
	assert files.delete( 'file_1' )[ 'id' ] == 'file_1'

def test_embeddings( transport: tuple ) -> None:
	"""Distinguish a single vector from a batch and retain usage."""
	_, client, calls, replies = transport
	wrapper = mistral.Embeddings( )
	wrapper.client = client
	item = { 'index': 0, 'object': 'embedding', 'embedding': [ 0.5 ] }
	data = { 'id': '1', 'object': 'list', 'model': 'test', 'usage': { 'prompt_tokens': 2 }, 'data': [ item ] }
	replies.extend( [ data, dict( data, data=[ item, dict( item, index=1 ) ] ) ] )
	assert wrapper.create( 'text' ) == [ 0.5 ]
	assert wrapper.create( [ 'one', 'two' ], model='codestral-embed', dimensions=1 ) == [ [ 0.5 ], [ 0.5 ] ]
	assert wrapper.get_usage( )[ 'prompt_tokens' ] == 2
	assert 'output_dimension' not in json.loads( calls[ 0 ].content )
	request = json.loads( calls[ 1 ].content )
	assert request[ 'model' ] == 'codestral-embed'
	assert request[ 'output_dimension' ] == 1
	assert request[ 'encoding_format' ] == 'float'
	assert request[ 'output_dtype' ] == 'float'
	assert not wrapper.supports_dimensions( 'mistral-embed' )
	assert wrapper.supports_dimensions( 'codestral-embed' )
	assert max( wrapper.dimension_options ) == 3072
	with pytest.raises( Error ):
		wrapper.create( 'text', dimensions=0 )
	with pytest.raises( Error, match='Custom dimensions' ):
		wrapper.create( 'text', dimensions=1 )
	with pytest.raises( Error, match='Custom dimensions' ):
		wrapper.create( 'text', model='codestral-embed', dimensions=3073 )
	with pytest.raises( Error, match='numeric float encoding' ):
		wrapper.create( 'text', format='base64' )
	with pytest.raises( Error, match='unpacked' ):
		wrapper.create( 'text', model='codestral-embed', dtype='binary' )
	assert len( calls ) == 2

def test_speech( transport: tuple ) -> None:
	"""Decode synthesized audio and reject unknown formats."""
	_, client, calls, replies = transport
	wrapper = mistral.TTS( )
	wrapper.client = client
	replies.append( { 'audio_data': 'YWJj' } )
	assert wrapper.create_speech( 'hello', 'test', 'voice' ) == b'abc'
	assert json.loads( calls[ 0 ].content )[ 'voice_id' ] == 'voice'
	with pytest.raises( Error ):
		wrapper.create_speech( 'hello', 'test', 'voice', format='bad' )

def test_transcription( transport: tuple, tmp_path: Path ) -> None:
	"""Read completed and streamed transcripts from multipart audio requests."""
	_, client, calls, replies = transport
	wrapper = mistral.Transcription( )
	wrapper.client = client
	path = tmp_path / 'test.wav'
	path.write_bytes( b'audio' )
	result = { 'text': 'hello', 'model': 'test', 'language': 'en', 'usage': { } }
	replies.append( result )
	assert wrapper.transcribe( str( path ), 'test' ) == 'hello'
	assert b'test.wav' in calls[ 0 ].content
	events = [ { 'type': 'transcription.text.delta', 'text': 'hello' }, dict( result, type='transcription.done' ) ]
	stream = ''.join( 'event: ' + item[ 'type' ] + '\ndata: ' + json.dumps( item ) + '\n\n' for item in events )
	replies.append( httpx2.Response( 200, text=stream, headers={ 'content-type': 'text/event-stream' } ) )
	assert list( wrapper.transcribe_stream( str( path ), 'test' ) ) == [ 'hello' ]
	assert wrapper.get_result( )[ 'language' ] == 'en'

def test_ocr( transport: tuple ) -> None:
	"""Request annotation and table extraction for an uploaded document."""
	_, client, calls, replies = transport
	wrapper = mistral.OCR( )
	wrapper.client = client
	page = { 'index': 0, 'markdown': 'body', 'images': [ ], 'dimensions': None,
		'tables': [ { 'id': 't', 'content': 'data', 'format': 'markdown' } ] }
	replies.append( { 'model': 'test', 'pages': [ page ], 'usage_info': { 'pages_processed': 1 }, 'document_annotation': '{}' } )
	wrapper.process( 'file_1', schema={ 'type': 'object' } )
	assert json.loads( calls[ 0 ].content )[ 'document' ][ 'file_id' ] == 'file_1'
	assert wrapper.extract_text( ) == 'body'
	assert wrapper.extract_tables( )[ 0 ][ 'content' ] == 'data'
	assert not wrapper.extract_images( )
	assert wrapper.extract_annotations( ) == '{}'

def test_conversations( transport: tuple ) -> None:
	"""Retrieve all generated images and query one or more document libraries."""
	_, client, calls, replies = transport
	images = mistral.Images( )
	images.client = client
	message = { 'type': 'message.output', 'object': 'entry', 'role': 'assistant', 'id': 'entry_1',
		'content': [ { 'type': 'tool_file', 'file_id': 'image_1', 'tool': 'image_generation' },
			{ 'type': 'tool_file', 'file_id': 'image_2', 'tool': 'image_generation' } ] }
	record = { 'object': 'conversation.response', 'conversation_id': '1', 'usage': { }, 'outputs': [ message ] }
	answer = dict( record, outputs=[ dict( message, content='found' ) ] )
	replies.extend( [ record,
		httpx2.Response( 200, content=b'png', headers={ 'content-type': 'application/octet-stream' } ),
		httpx2.Response( 200, content=b'png2', headers={ 'content-type': 'application/octet-stream' } ),
		answer, answer ] )
	assert images.generate( 'draw', 'mistral-medium-latest' ) == b'png'
	assert images.generated_images == [ b'png', b'png2' ]
	assert images.file_id == 'image_1'
	assert 'image_1' in calls[ 1 ].url.path
	assert 'image_2' in calls[ 2 ].url.path
	assert json.loads( calls[ 0 ].content )[ 'tools' ] == [ { 'type': 'image_generation' } ]
	libraries = mistral.Libraries( )
	libraries.client = client
	assert libraries.search( 'first', 'question', 'test' ) == 'found'
	assert libraries.survey( [ 'first', 'second' ], 'question', 'test' ) == 'found'
	assert json.loads( calls[ -1 ].content )[ 'tools' ][ 0 ][ 'library_ids' ] == [ 'first', 'second' ]

@pytest.mark.parametrize( 'stream', [ False, True ] )
def test_builtin_tools( transport: tuple, stream: bool ) -> None:
	"""Exercise Mistral Conversations tool routing and source retention.

	Purpose:
		Verify web search and code interpreter requests, history, source extraction and token
		usage through the same Chat interface for synchronous and streamed responses.

	Args:
		transport (tuple): Offline clients, recorded requests and response fixtures.
		stream (bool): Whether to supply a streaming provider response.

	Returns:
		None.
	"""
	_, client, calls, replies = transport
	chat = mistral.Chat( )
	chat.client = client
	reference = { 'type': 'tool_reference', 'title': 'Source', 'url': 'https://example.com',
		'tool': 'web_search' }
	usage = { 'prompt_tokens': 2, 'completion_tokens': 1, 'total_tokens': 3 }
	if stream:
		events = [
			{ 'type': 'message.output.delta', 'id': 'entry_1', 'role': 'assistant',
				'content': { 'type': 'text', 'text': 'answer' } },
			{ 'type': 'message.output.delta', 'id': 'entry_1', 'role': 'assistant', 'content': reference },
			{ 'type': 'conversation.response.done', 'usage': usage } ]
		data = ''.join( 'event: ' + event[ 'type' ] + '\ndata: ' + json.dumps( event ) + '\n\n'
			for event in events )
		replies.append( httpx2.Response( 200, text=data, headers={ 'content-type': 'text/event-stream' } ) )
	else:
		message = { 'type': 'message.output', 'object': 'entry', 'role': 'assistant', 'id': 'entry_1',
			'content': [ { 'type': 'text', 'text': 'answer' }, reference ] }
		replies.append( { 'object': 'conversation.response', 'conversation_id': '1',
			'usage': usage, 'outputs': [ message ] } )

	assert chat.generate_text( 'question', 'mistral-medium-latest', instruct='brief',
		tools=[ 'web_search', 'code_interpreter' ], history=[ { 'role': 'user', 'content': 'prior' } ],
		stream=stream ) == 'answer'
	assert chat.get_sources( )[ 0 ][ 'url' ] == reference[ 'url' ]
	assert chat.get_usage( )[ 'total_tokens' ] == 3
	assert chat.response[ 'usage' ][ 'total_tokens' ] == 3
	assert len( calls ) == 1
	assert calls[ 0 ].url.path.endswith( '/conversations' )
	request = json.loads( calls[ 0 ].content )
	assert request[ 'tools' ] == [ { 'type': 'web_search' }, { 'type': 'code_interpreter' } ]
	assert request[ 'instructions' ] == 'brief'
	assert request[ 'inputs' ][ 0 ][ 'content' ] == 'prior'
	assert request[ 'inputs' ][ 1 ][ 'content' ] == 'question'
	assert request[ 'completion_args' ][ 'max_tokens' ] == 4096


def test_library_management( transport: tuple, tmp_path: Path ) -> None:
	"""Exercise the library and indexed document lifecycle with real SDK routing."""
	_, client, calls, replies = transport
	wrapper = mistral.Libraries( )
	wrapper.client = client
	date = '2026-01-01T00:00:00Z'
	library = { 'id': 'lib', 'name': 'library', 'created_at': date, 'updated_at': date,
		'owner_id': None, 'owner_type': 'user', 'total_size': 0, 'nb_documents': 0, 'chunk_size': None }
	document = { 'id': 'doc', 'library_id': 'lib', 'hash': None, 'mime_type': None, 'extension': None,
		'size': 3, 'name': 'test.pdf', 'created_at': date, 'process_status': 'done', 'processing_status': 'done',
		'uploaded_by_id': None, 'uploaded_by_type': 'user', 'tokens_processing_total': 2 }
	page = { 'has_more': False, 'total_items': 1, 'total_pages': 1, 'current_page': 0, 'page_size': 100 }
	replies.extend( [ httpx2.Response( 201, json=library ), { 'data': [ library ] }, library, library, document,
		{ 'data': [ document ], 'pagination': page }, document, httpx2.Response( 204 ), httpx2.Response( 204 ) ] )
	assert wrapper.create( 'library' )[ 'id' ] == 'lib'
	assert wrapper.list( page_token='cursor' )[ 'data' ][ 0 ][ 'id' ] == 'lib'
	assert calls[ -1 ].url.params[ 'page_token' ] == 'cursor'
	assert wrapper.retrieve( 'lib' )[ 'name' ] == 'library'
	assert wrapper.update( 'lib', 'library', 'notes' )[ 'id' ] == 'lib'
	source = tmp_path / 'test.pdf'
	source.write_bytes( b'pdf' )
	assert wrapper.add_document( 'lib', str( source ) )[ 'id' ] == 'doc'
	assert wrapper.list_documents( 'lib' )[ 'data' ][ 0 ][ 'id' ] == 'doc'
	assert wrapper.retrieve_document( 'lib', 'doc' )[ 'process_status' ] == 'done'
	assert wrapper.delete_document( 'lib', 'doc' )
	assert wrapper.delete( 'lib' ) == { }
	assert calls[ -1 ].method == 'DELETE'

def test_voice_pagination( transport: tuple ) -> None:
	"""Check that voice discovery continues until the final page."""
	_, client, calls, replies = transport
	wrapper = mistral.TTS( )
	wrapper.client = client
	for index in range( 2 ):
		voice = { 'name': 'test', 'id': str( index ), 'created_at': '2026-01-01T00:00:00Z', 'user_id': None, 'type': 'custom' }
		replies.append( { 'data': [ voice ], 'next_page_token': 'next' if index == 0 else None } )
	with patch.object( wrapper, 'get_client', wraps=wrapper.get_client ) as get_client:
		assert wrapper.voice_options == [ ]
		assert wrapper.list_voices( ) == [ '0', '1' ]
		assert wrapper.voice_options == [ '0', '1' ]
		get_client.assert_called_once_with( )
	assert calls[ -1 ].url.params[ 'page_token' ] == 'next'

def test_file_cursor( transport: tuple ) -> None:
	"""Pass Claude's opaque cursor through unchanged and reject oversized pages."""
	client, _, calls, replies = transport
	files = claude.Files( )
	files.client = client
	replies.extend( [ { 'data': [ CLAUDE_FILE ], 'next_page': 'page_next' }, { 'data': [ ], 'next_page': None } ] )
	cursor = files.list( )[ 'next_page' ]
	assert files.list( page=cursor )[ 'data' ] == [ ]
	assert calls[ -1 ].url.params[ 'page' ] == cursor
	with pytest.raises( Error ):
		files.list( limit=1001 )
	assert len( calls ) == 2

def test_rejected_media_options( transport: tuple ) -> None:
	"""Check media option validation before state changes.

	Purpose:
		Prevent invalid embedding, speech and OCR options from replacing a prior selection.

	Args:
		transport (tuple): Offline clients and HTTP request history.

	Returns:
		None.
	"""
	_, client, calls, _ = transport
	embeddings = mistral.Embeddings( )
	embeddings.client = client
	embeddings.text = 'original'
	with pytest.raises( Error ):
		embeddings.create( 'new', dimensions=True )
	with pytest.raises( Error ):
		embeddings.create( 'new', dtype='invalid' )
	assert embeddings.text == 'original'

	speech = mistral.TTS( )
	speech.client = client
	speech.voice = 'original'
	with pytest.raises( Error ):
		speech.create_speech( 'hello', 'test', 'new', format='invalid' )
	assert speech.voice == 'original'

	ocr = mistral.OCR( )
	ocr.client = client
	ocr.file_id = 'original'
	with pytest.raises( Error ):
		ocr.process( 'new', table_format='invalid' )
	with pytest.raises( Error ):
		ocr.process( 'new', schema={ } )
	assert ocr.file_id == 'original'
	assert not calls

def test_chat_controls( transport: tuple ) -> None:
	"""Check chat controls and native server tool declarations.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	client, other, calls, replies = transport
	chat = claude.Chat( )
	chat.client = client
	replies.extend( [ CLAUDE_MESSAGE, CLAUDE_MESSAGE, MISTRAL_MESSAGE ] )
	tools = [ { 'type': 'web_fetch', 'max_uses': 2 }, { 'type': 'code_execution' },
		{ 'type': 'tool_search_tool_regex' }, { 'type': 'computer' }, { 'type': 'browser' },
		{ 'type': 'memory' }, { 'type': 'bash' }, { 'type': 'text_editor' } ]
	container = { 'skills': [ { 'type': 'custom', 'skill_id': 'skill_1', 'version': 'latest' } ] }
	chat.generate_text( 'hello', 'test', cache=True, cache_ttl='1h', reasoning='high',
		thinking_display='summarized', stop_sequences=[ 'end' ], tools=tools, container=container,
		tool_choice={ 'type': 'auto' } )
	body = json.loads( calls[ -1 ].content )
	assert body[ 'cache_control' ] == { 'type': 'ephemeral', 'ttl': '1h' }
	assert body[ 'thinking' ] == { 'type': 'adaptive', 'display': 'summarized' }
	assert body[ 'container' ] == container
	assert body[ 'stop_sequences' ] == [ 'end' ]
	assert body[ 'tool_choice' ] == { 'type': 'auto' }
	assert body[ 'tools' ][ 0 ][ 'max_uses' ] == 2
	assert [ tool[ 'type' ] for tool in body[ 'tools' ] ] == [ 'web_fetch_20250910',
		'code_execution_20260120', 'tool_search_tool_regex_20251119', 'computer_toolset_20260801',
		'browser_toolset_20260801', 'memory_20250818', 'bash_20250124', 'text_editor_20250728' ]
	assert body[ 'tools' ][ -1 ][ 'name' ] == 'str_replace_based_edit_tool'
	assert tools[ 0 ][ 'type' ] == 'web_fetch'
	chat.generate_text( 'next', 'test' )
	assert set( json.loads( calls[ -1 ].content ) ) == { 'model', 'messages', 'max_tokens' }
	chat = mistral.Chat( )
	chat.client = other
	chat.generate_text( 'hello', 'test', random_seed=0, parallel_tool_calls=False,
		tool_choice='none', stop_sequences=[ 'end' ] )
	body = json.loads( calls[ -1 ].content )
	assert body[ 'random_seed' ] == 0 and body[ 'parallel_tool_calls' ] is False
	assert body[ 'tool_choice' ] == 'none' and body[ 'stop' ] == [ 'end' ]

def test_claude_mcp( transport: tuple ) -> None:
	"""Check the beta connector request and return to standard messages.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	client, _, calls, replies = transport
	chat = claude.Chat( )
	chat.client = client
	servers = [ { 'type': 'url', 'name': 'docs', 'url': 'https://example.org/mcp' } ]
	tools = [ { 'type': 'mcp_toolset', 'mcp_server_name': 'docs' } ]
	replies.extend( [ CLAUDE_MESSAGE, CLAUDE_MESSAGE ] )
	assert chat.generate_text( 'search', 'test', tools=tools, mcp_servers=servers ) == 'answer'
	body = json.loads( calls[ 0 ].content )
	assert body[ 'mcp_servers' ] == servers and body[ 'tools' ] == tools
	assert 'mcp-client-2025-11-20' in calls[ 0 ].headers[ 'anthropic-beta' ]
	chat.generate_text( 'next', 'test' )
	assert 'mcp_servers' not in json.loads( calls[ 1 ].content )
	assert 'mcp-client' not in calls[ 1 ].headers.get( 'anthropic-beta', '' )


def test_claude_tool_result( transport: tuple ) -> None:
	"""Continue a tool call without appending an extra text turn.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	client, _, calls, replies = transport
	chat = claude.Chat( )
	chat.client = client
	tools = [ { 'name': 'lookup', 'input_schema': { 'type': 'object', 'properties': { } } } ]
	call = { 'type': 'tool_use', 'id': 'tool_1', 'name': 'lookup', 'input': { } }
	replies.extend( [ dict( CLAUDE_MESSAGE, content=[ call ] ), CLAUDE_MESSAGE ] )
	chat.generate_text( 'find', 'test', tools=tools )
	history = [ { 'role': 'user', 'content': 'find' }, { 'role': 'assistant', 'content': chat.response[ 'content' ] } ]
	result = [ { 'type': 'tool_result', 'tool_use_id': chat.get_tool_calls( )[ 0 ][ 'id' ], 'content': 'found' } ]
	assert chat.generate_text( result, 'test', history=history, tools=tools ) == 'answer'
	assert json.loads( calls[ -1 ].content )[ 'messages' ] == history + [ { 'role': 'user', 'content': result } ]
	assert len( history ) == 2

def test_rejected_settings( transport: tuple ) -> None:
	"""Reject invalid options and list members before sending or replacing state.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	client, other, calls, _ = transport
	chat = claude.Chat( )
	chat.client = client
	chat.configure_options( model='saved', cache=True, cache_ttl='5m' )
	with pytest.raises( Error, match='cache' ):
		chat.generate_text( 'new', 'other', cache_ttl='1h' )
	with pytest.raises( Error, match='forced' ):
		chat.generate_text( 'new', 'other', reasoning='high', tool_choice={ 'type': 'any' } )
	assert chat.model == 'saved' and chat.cache_ttl == '5m'
	chat = mistral.Chat( )
	chat.client = other
	chat.configure_options( model='saved', random_seed=0 )
	with pytest.raises( Error, match='random_seed' ):
		chat.generate_text( 'new', 'other', random_seed=True )
	with pytest.raises( Error, match='sequence' ):
		list( chat.generate_text_stream( 'new', 'other', stop_sequences=[ '' ] ) )
	assert chat.model == 'saved' and chat.random_seed == 0
	for module, sdk in ( (claude, client), (mistral, other) ):
		files = module.Files( )
		files.client = sdk
		with pytest.raises( Error, match='file_id' ):
			files.survey( [ 'valid', ' ' ], 'test', 'test' )
		images = module.Images( )
		images.client = sdk
		with pytest.raises( Error, match='image_path' ):
			images.analyze( 'test', [ ' ' ], 'test' )
	assert not calls

@pytest.mark.parametrize( 'module', [ claude, mistral ] )
def test_document_qna_and_model_options( transport: tuple, module: object ) -> None:
	"""Check the application's document and vision model interfaces."""
	anthropic, mistral_client, calls, replies = transport
	wrapper = module.Chat( )
	wrapper.client = anthropic if module is claude else mistral_client
	replies.append( CLAUDE_MESSAGE if module is claude else MISTRAL_MESSAGE )
	assert wrapper.generate_text( 'Document context: body. Question: what is the topic?', 'test' ) == 'answer'
	assert module.Files( ).model_options == wrapper.model_options
	images = module.Images( )
	if module is claude:
		assert images.analysis_model_options == images.model_options
	else:
		assert set( images.model_options ) < set( images.analysis_model_options )
		assert 'mistral-small-latest' in images.analysis_model_options
		assert 'mistral-small-latest' not in images.model_options
	assert len( calls ) == 1


def test_mistral_app_controls( transport: tuple, tmp_path: Path ) -> None:
	"""Check native text penalties, embedding format, speech export and OCR extraction."""
	_, client, calls, replies = transport
	chat = mistral.Chat( )
	chat.client = client
	replies.append( MISTRAL_MESSAGE )
	assert chat.generate_text( 'question', 'test', frequency=0.4, presence=-0.2 ) == 'answer'
	request = json.loads( calls[ -1 ].content )
	assert request[ 'frequency_penalty' ] == 0.4
	assert request[ 'presence_penalty' ] == -0.2
	embeddings = mistral.Embeddings( )
	embeddings.client = client
	replies.append( { 'id': '1', 'object': 'list', 'model': 'test', 'usage': { 'prompt_tokens': 2 },
		'data': [ { 'index': 1, 'object': 'embedding', 'embedding': [ 0.5 ] },
			{ 'index': 0, 'object': 'embedding', 'embedding': [ 0.25 ] } ] } )
	assert embeddings.create( [ 'first', 'second' ], format='float' ) == [ [ 0.25 ], [ 0.5 ] ]
	request = json.loads( calls[ -1 ].content )
	assert request[ 'output_dtype' ] == 'float'
	assert request[ 'encoding_format' ] == 'float'
	speech = mistral.TTS( )
	speech.client = client
	replies.append( { 'audio_data': 'YWJj' } )
	path = tmp_path / 'speech.mp3'
	assert speech.create_speech( 'hello', 'test', 'voice', file_path=str( path ) ) == b'abc'
	assert path.read_bytes( ) == b'abc'
	files = mistral.Files( )
	files.client = client
	replies.append( { 'model': 'test', 'pages': [ { 'index': 0, 'markdown': 'body',
		'images': [ ], 'dimensions': None } ], 'usage_info': { 'pages_processed': 1 } } )
	assert files.extract( 'file_1' ) == 'body'
	assert json.loads( calls[ -1 ].content )[ 'document' ][ 'file_id' ] == 'file_1'


def test_application_scope( ) -> None:
	"""Check that unrelated resource wrappers and unsupported native APIs are absent."""
	for module in ( claude, mistral ):
		assert not { 'Batches', 'Skills', 'Agents', 'Conversations', 'Classifiers', 'FIM', 'DocumentQnA' }.intersection( vars( module ) )
	assert not { 'Embeddings', 'TTS', 'Transcription', 'VectorStores' }.intersection( vars( claude ) )
	assert not { 'VectorStores', 'Translation' }.intersection( vars( mistral ) )


def test_provider_configuration( ) -> None:
	"""Keep configuration choices aligned with provider classes and staged UI activation."""
	import config as cfg
	assert cfg.CLAUDE_GENERATION == cfg.CLAUDE_EDITING == cfg.MISTRAL_EDITING == [ ]
	assert 'Audio' not in cfg.CLAUDE_MODES and 'Embeddings' not in cfg.CLAUDE_MODES
	assert 'Libraries' in cfg.MISTRAL_MODES
	for provider, module in ( ( 'Claude', claude ), ( 'Mistral', mistral ) ):
		for mode, names in cfg.PROVIDER_CLASS_MAP[ provider ].items( ):
			assert mode in cfg.CLASS_MODE_MAP[ provider ]
			for name in names if isinstance( names, list ) else [ names ]:
				assert name in vars( module )
		assert provider in cfg.PROVIDERS
	assert mistral.TTS( ).model_options == cfg.MISTRAL_TTS
	assert mistral.Transcription( ).model_options == cfg.MISTRAL_TRANSCRIPTION
	assert mistral.OCR( ).model_options == cfg.MISTRAL_OCR


def test_claude_file_content( transport: tuple, tmp_path: Path ) -> None:
	"""Route PDF, plain text and images using native Claude file blocks."""
	client, _, calls, replies = transport
	files = claude.Files( )
	files.client = client
	source = tmp_path / 'source.csv'
	source.write_text( 'a,b', encoding='utf-8' )
	text = dict( CLAUDE_FILE, mime_type='text/plain', filename='source.csv' )
	image = dict( CLAUDE_FILE, id='file_img', mime_type='image/png', filename='image.png' )
	replies.extend( [ text, text, image, CLAUDE_MESSAGE, text, CLAUDE_MESSAGE ] )
	assert files.upload( str( source ) )[ 'mime_type' ] == 'text/plain'
	assert b'Content-Type: text/plain' in calls[ 0 ].content
	assert files.survey( [ 'file_1', 'file_img' ], 'compare', 'test', max_tokens=0, instruct='Be concise' ) == 'answer'
	request = json.loads( calls[ -1 ].content )
	assert request[ 'max_tokens' ] == 4096 and request[ 'system' ] == 'Be concise'
	blocks = request[ 'messages' ][ 0 ][ 'content' ]
	assert blocks[ 0 ][ 'citations' ] == { 'enabled': True }
	assert blocks[ 1 ][ 'type' ] == 'image'
	assert files.extract( 'file_1', 'test' ) == 'answer'
	assert files.get_usage( )[ 'input_tokens' ] == 2
	replies.append( dict( CLAUDE_FILE, mime_type='application/zip' ) )
	with pytest.raises( Error, match='unsupported' ):
		files.search( 'file_1', 'test', 'test' )


def test_mistral_file_content( transport: tuple ) -> None:
	"""Select image, text and OCR inputs based on actual file metadata."""
	_, client, calls, replies = transport
	files = mistral.Files( )
	files.client = client
	ocr = { 'model': 'test', 'pages': [ { 'index': 0, 'markdown': 'office text',
		'images': [ ], 'dimensions': None } ], 'usage_info': { 'pages_processed': 1 } }
	replies.extend( [ dict( MISTRAL_FILE, filename='image.png' ), { 'url': 'https://example.org/image.png' },
		dict( MISTRAL_FILE, filename='source.txt' ), httpx2.Response( 200, content=b'plain text',
			headers={ 'content-type': 'application/octet-stream' } ),
		dict( MISTRAL_FILE, filename='source.docx' ), ocr, MISTRAL_MESSAGE ] )
	assert files.survey( [ 'image', 'text', 'office' ], 'compare', 'test', instruct='Explain' ) == 'answer'
	request = json.loads( calls[ -1 ].content )
	assert request[ 'messages' ][ 0 ] == { 'role': 'system', 'content': 'Explain' }
	blocks = request[ 'messages' ][ 1 ][ 'content' ]
	assert blocks[ 0 ][ 'type' ] == 'image_url'
	assert blocks[ 1 ][ 'text' ] == 'plain text'
	assert blocks[ 2 ][ 'text' ] == 'office text'
	assert files.get_usage( )[ 'total_tokens' ] == 3


def test_streamed_speech( transport: tuple, tmp_path: Path ) -> None:
	"""Retain separately encoded speech chunks and completion usage."""
	_, client, calls, replies = transport
	speech = mistral.TTS( )
	speech.client = client
	events = [ { 'type': 'speech.audio.delta', 'audio_data': 'YQ==' },
		{ 'type': 'speech.audio.delta', 'audio_data': 'YmM=' },
		{ 'type': 'speech.audio.done', 'usage': { 'total_tokens': 3 } } ]
	stream = ''.join( 'event: ' + item[ 'type' ] + '\ndata: ' + json.dumps( item ) + '\n\n' for item in events )
	replies.append( httpx2.Response( 200, text=stream, headers={ 'content-type': 'text/event-stream' } ) )
	chunks = [ ]
	path = tmp_path / 'speech.mp3'
	assert speech.create_speech( 'hello', 'test', 'voice', file_path=str( path ),
		stream=True, expressiveness=2, stream_handler=chunks.append ) == b'abc'
	assert chunks == [ b'a', b'bc' ] and path.read_bytes( ) == b'abc'
	assert speech.extract_audio( ) == b'abc'
	assert speech.response[ 'usage' ][ 'total_tokens' ] == 3
	assert json.loads( calls[ -1 ].content )[ 'expressiveness' ] == 2


def test_transcription_controls( transport: tuple, tmp_path: Path ) -> None:
	"""Omit automatic language hints and forward explicit temperature settings."""
	_, client, calls, replies = transport
	wrapper = mistral.Transcription( )
	wrapper.client = client
	path = tmp_path / 'test.wav'
	path.write_bytes( b'audio' )
	replies.append( { 'text': 'hello', 'model': 'test', 'language': 'en', 'usage': { } } )
	assert wrapper.transcribe( str( path ), 'test', language='auto', temperature=0.2 ) == 'hello'
	assert b'name="language"' not in calls[ -1 ].content
	assert b'name="temperature"' in calls[ -1 ].content
	assert wrapper.request[ 'temperature' ] == 0.2
	with pytest.raises( Error, match='temperature' ):
		wrapper.transcribe( str( path ), 'test', temperature=-0.1 )


def test_library_grounding( transport: tuple ) -> None:
	"""Preserve real conversation references, system instructions and usage."""
	_, client, calls, replies = transport
	wrapper = mistral.Libraries( )
	wrapper.client = client
	reference = { 'type': 'tool_reference', 'tool': 'document_library', 'title': 'source.pdf' }
	message = { 'type': 'message.output', 'object': 'entry', 'role': 'assistant', 'id': 'entry_1',
		'content': [ { 'type': 'text', 'text': 'answer' }, reference ] }
	replies.append( { 'object': 'conversation.response', 'conversation_id': '1',
		'usage': { 'total_tokens': 3 }, 'outputs': [ message ] } )
	assert wrapper.search( 'library', 'question', 'test', max_tokens=512, instruct='Cite sources' ) == 'answer'
	request = json.loads( calls[ -1 ].content )
	assert request[ 'completion_args' ][ 'max_tokens' ] == 512
	assert request[ 'instructions' ] == 'Cite sources'
	assert wrapper.get_sources( )[ 0 ][ 'title' ] == 'source.pdf'
	assert wrapper.get_usage( )[ 'total_tokens' ] == 3


@pytest.fixture
def ui( ) -> dict:
	"""Execute the actual UI request functions without starting Streamlit."""
	import ast
	import __future__
	from types import SimpleNamespace
	from unittest.mock import Mock
	import config as cfg

	names = { 'throw_if', 'get_provider_name', 'get_provider_module', 'provider_has_class',
		'get_mode_classes', 'provider_supports_mode', 'get_raw_provider_modes', 'normalize_mode_name',
		'normalize_mode_list', 'get_supported_provider_modes', 'switch_provider',
		'build_native_chat_kwargs', 'build_claude_text_kwargs', 'build_mistral_text_kwargs',
		'run_document_query', 'parse_docqna_list', 'get_provider_image_models',
		'get_selected_image_model', 'validate_image_request', 'run_image_generation',
		'run_image_analysis', 'audio_has_method', 'get_audio_task_options',
		'get_audio_task_instance', 'get_audio_options', 'get_audio_voice_options',
		'get_audio_format_options', 'run_audio_transcription', 'run_audio_tts',
		'normalize_audio_text_result', 'normalize_audio_bytes_result', 'update_audio_usage',
		'call_embeddings_create', 'normalize_embedding_vectors', 'extract_embedding_usage', 'load_embedding_file',
		'refresh_files_table', 'normalize_files_list', 'upload_provider_file', 'retrieve_provider_file',
		'extract_provider_file', 'ask_provider_file', 'delete_provider_file', 'list_provider_libraries',
		'list_library_documents', 'upload_library_document', 'query_provider_libraries' }
	path = Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py'
	tree = ast.parse( path.read_text( encoding='utf-8' ) )
	functions = [ node for node in ast.walk( tree )
		if isinstance( node, ast.FunctionDef ) and node.name in names ]
	assert { node.name for node in functions } == names
	assert len( functions ) == len( names )
	import tempfile
	session_state = { }
	namespace = { 'st': SimpleNamespace( session_state=session_state, empty=Mock( ) ), 'cfg': cfg,
		'state': session_state, 'Path': Path, 'tempfile': tempfile,
		'claude': claude, 'mistral': mistral, 'gpt': None, 'gemini': None, 'grok': None,
		'json': json, 'Error': Error, 'Logger': claude.Logger,
		'update_token_counters': Mock( ), 'build_document_user_input': Mock( return_value='Retrieved document: body' ) }
	exec( compile( ast.Module( body=functions, type_ignores=[ ] ), str( path ), 'exec',
		flags=__future__.annotations.compiler_flag ), namespace )
	return namespace


def test_ui_provider_modes_and_state( ui: dict ) -> None:
	"""Show only implemented modes and isolate provider-owned conversation state."""
	cfg = ui[ 'cfg' ]
	for provider in ( 'GPT', 'Gemini', 'Grok' ):
		assert ui[ 'get_supported_provider_modes' ]( provider ) == ui[ 'normalize_mode_list' ]( ui[ 'get_raw_provider_modes' ]( provider ) )
	for provider in ( 'Claude', 'Mistral' ):
		expected = cfg.CLASS_MODE_MAP[ provider ]
		assert ui[ 'get_supported_provider_modes' ]( provider ) == expected
	assert not cfg.PROVIDER_PENDING_MODES
	assert ui[ 'provider_supports_mode' ]( 'Claude', 'Files' )
	assert ui[ 'provider_supports_mode' ]( 'Mistral', 'Embeddings' )
	assert ui[ 'provider_supports_mode' ]( 'Mistral', 'Libraries' )
	assert not ui[ 'provider_supports_mode' ]( 'Claude', 'Audio' )
	assert ui[ 'provider_supports_mode' ]( 'Mistral', 'Audio' )
	state = ui[ 'st' ].session_state
	state.update( { 'provider': 'Claude', 'active_provider': 'GPT', 'provider_state': { },
		'text_messages': [ 'old' ], 'text_previous_response_id': 'gpt-id',
		'docqna_top_k': 60, 'docqna_active_docs': [ 'local' ], 'files_content': b'old', 'embedding_vectors': [ [ 1 ] ] } )
	ui[ 'switch_provider' ]( )
	assert 'text_messages' not in state and 'text_previous_response_id' not in state
	assert 'docqna_top_k' not in state and state[ 'docqna_active_docs' ] == [ 'local' ]
	assert 'files_content' not in state and 'embedding_vectors' not in state
	state[ 'text_messages' ] = [ 'claude' ]
	state[ 'provider' ] = 'GPT'
	ui[ 'switch_provider' ]( )
	assert state[ 'text_messages' ] == [ 'old' ] and state[ 'text_previous_response_id' ] == 'gpt-id'


@pytest.mark.parametrize( 'provider,module', [ ( 'Claude', claude ), ( 'Mistral', mistral ) ] )
def test_ui_text_and_document( ui: dict, transport: tuple, provider: str, module: object ) -> None:
	"""Send Text and locally grounded Document Q&A through real SDK serialization."""
	anthropic, client, calls, replies = transport
	wrapper = module.Chat( )
	wrapper.client = anthropic if provider == 'Claude' else client
	ui[ 'provider_name' ] = provider
	ui[ 'docqna' ] = wrapper
	state = ui[ 'st' ].session_state
	state.update( { 'text_model': 'test', 'text_max_tokens': 1024, 'text_system_instructions': 'brief',
		'docqna_model': 'test', 'docqna_top_k': 6, 'docqna_active_docs': [ 'local' ],
		'docqna_context': [ ], 'docqna_max_tokens': 1024 } )
	reply = CLAUDE_MESSAGE if provider == 'Claude' else MISTRAL_MESSAGE
	replies.extend( [ reply, reply ] )
	request = ui[ f'build_{provider.lower( )}_text_kwargs' ]( 'hello', [ ] )
	assert wrapper.generate_text( **request ) == 'answer'
	assert ui[ 'run_document_query' ]( 'question' ) == 'answer'
	assert 'Retrieved document: body' in calls[ -1 ].content.decode( )
	ui[ 'build_document_user_input' ].assert_called_once_with( 'question', k=6 )
	assert state[ 'docqna_answer' ] == 'answer'
	state.update( { 'text_response_format': 'json_schema', 'text_json_schema': '[ ]' } )
	with pytest.raises( ValueError ):
		ui[ f'build_{provider.lower( )}_text_kwargs' ]( 'hello', [ ] )


def test_ui_mistral_builtin_tool_request( ui: dict ) -> None:
	"""Do not send Chat-only parallel-tool flags to Conversations."""
	ui[ 'st' ].session_state.update( { 'text_model': 'test', 'text_tools': [ 'web_search' ],
		'text_parallel_tools': True } )
	request = ui[ 'build_mistral_text_kwargs' ]( 'search', [ ] )
	assert request[ 'tools' ] == [ 'web_search' ]
	assert 'parallel_tool_calls' not in request


@pytest.mark.parametrize( 'provider,module', [ ( 'Claude', claude ), ( 'Mistral', mistral ) ] )
def test_ui_images( ui: dict, transport: tuple, tmp_path: Path, provider: str, module: object ) -> None:
	"""Route supported image operations through native wrappers and reject editing."""
	anthropic, client, calls, replies = transport
	wrapper = module.Images( )
	wrapper.client = anthropic if provider == 'Claude' else client
	ui.update( { 'provider_name': provider, 'image': wrapper } )
	models = ui[ 'get_provider_image_models' ]( 'Analysis' )
	state = ui[ 'st' ].session_state
	state[ 'image_analysis_model' ] = models[ 0 ]
	path = tmp_path / 'input.png'
	path.write_bytes( b'png' )
	replies.append( CLAUDE_MESSAGE if provider == 'Claude' else MISTRAL_MESSAGE )
	assert ui[ 'run_image_analysis' ]( 'describe', str( path ) ) == 'answer'
	assert ui[ 'get_provider_image_models' ]( 'Editing' ) == [ ]
	with pytest.raises( ValueError ):
		ui[ 'validate_image_request' ]( 'Editing', 'edit', str( path ) )
	if provider == 'Claude':
		with pytest.raises( ValueError ):
			ui[ 'run_image_generation' ]( 'generate' )
	assert len( calls ) == 1


def test_ui_mistral_audio( ui: dict, transport: tuple, tmp_path: Path ) -> None:
	"""Exercise Mistral's supported tasks and streamed transcription in the UI."""
	_, client, calls, replies = transport
	speech, transcriber = mistral.TTS( ), mistral.Transcription( )
	speech.client = transcriber.client = client
	ui.update( { 'provider_name': 'Mistral', 'tts': speech, 'transcriber': transcriber, 'translator': None } )
	assert ui[ 'get_audio_task_options' ]( ) == [ 'Transcribe', 'Text-to-Speech' ]
	state = ui[ 'st' ].session_state
	state.update( { 'audio_model': 'test', 'audio_voice': 'voice', 'audio_response_format': 'mp3', 'audio_expressiveness': 2 } )
	replies.append( { 'audio_data': 'YWJj' } )
	assert ui[ 'run_audio_tts' ]( 'hello' ) == b'abc'
	assert json.loads( calls[ 0 ].content )[ 'expressiveness' ] == 2
	assert state[ 'audio_last_format' ] == 'mp3'
	state.update( { 'audio_stream': True, 'audio_language': 'auto', 'audio_temperature': 0.2 } )
	path = tmp_path / 'source.wav'
	path.write_bytes( b'audio' )
	result = { 'text': 'hello', 'model': 'test', 'language': 'en', 'usage': { } }
	events = [ { 'type': 'transcription.text.delta', 'text': 'hello' }, dict( result, type='transcription.done' ) ]
	stream = ''.join( 'event: ' + item[ 'type' ] + '\ndata: ' + json.dumps( item ) + '\n\n' for item in events )
	replies.append( httpx2.Response( 200, text=stream, headers={ 'content-type': 'text/event-stream' } ) )
	assert ui[ 'run_audio_transcription' ]( str( path ) ) == 'hello'
	assert state[ 'audio_last_result' ][ 'language' ] == 'en'
	ui[ 'st' ].empty.return_value.markdown.assert_called_with( 'hello' )


def test_ui_mistral_embeddings( ui: dict, transport: tuple ) -> None:
	"""Preserve ordered vectors and omit dimensions for fixed-width models."""
	_, client, calls, replies = transport
	wrapper = mistral.Embeddings( )
	wrapper.client = client
	ui.update( { 'provider_name': 'Mistral', 'embedding': wrapper } )
	state = ui[ 'st' ].session_state
	state.update( { 'embedding_model': 'codestral-embed', 'embedding_dimensions': 1, 'embedding_dtype': 'int8' } )
	item = { 'index': 0, 'object': 'embedding', 'embedding': [ 1 ] }
	result = { 'id': '1', 'object': 'list', 'model': 'test', 'usage': { 'prompt_tokens': 2 }, 'data': [ item ] }
	replies.extend( [ dict( result, data=[ dict( item, index=1 ), item ] ), result ] )
	vectors = ui[ 'call_embeddings_create' ]( [ 'one', 'two' ] )
	assert ui[ 'normalize_embedding_vectors' ]( vectors ) == [ [ 1.0 ], [ 1.0 ] ]
	assert ui[ 'extract_embedding_usage' ]( vectors )[ 'prompt_tokens' ] == 2
	request = json.loads( calls[ 0 ].content )
	assert request[ 'output_dtype' ] == 'int8' and request[ 'output_dimension' ] == 1
	state[ 'embedding_model' ] = 'mistral-embed'
	assert ui[ 'call_embeddings_create' ]( [ 'one' ] ) == [ 1 ]
	request = json.loads( calls[ 1 ].content )
	assert request[ 'output_dtype' ] == 'float' and 'output_dimension' not in request


@pytest.mark.parametrize( 'provider,module', [ ( 'Claude', claude ), ( 'Mistral', mistral ) ] )
def test_ui_native_files( ui: dict, transport: tuple, provider: str, module: object ) -> None:
	"""Use the provider's upload, cursor/page, retrieval, Q&A and deletion contracts."""
	from types import SimpleNamespace
	anthropic, client, calls, replies = transport
	wrapper = module.Files( )
	wrapper.client = anthropic if provider == 'Claude' else client
	ui.update( { 'provider_name': provider, 'files': wrapper } )
	state = ui[ 'st' ].session_state
	state.update( { 'files_model': 'test', 'files_max_tokens': 1024, 'files_limit': 8,
		'files_pagination_token': 'cursor', 'files_list_page': 2, 'files_system_instructions': 'brief' } )
	record = CLAUDE_FILE if provider == 'Claude' else MISTRAL_FILE
	page = { 'data': [ record ], 'object': 'list' }
	if provider == 'Claude':
		page.update( { 'has_more': True, 'last_id': 'file_1' } )
	replies.extend( [ record, page, record, record ] )
	if provider == 'Mistral':
		replies.append( { 'url': 'https://example.org/document.pdf' } )
	replies.append( CLAUDE_MESSAGE if provider == 'Claude' else MISTRAL_MESSAGE )
	replies.append( { 'id': 'file_1', 'type': 'file_deleted' } if provider == 'Claude' else
		{ 'id': 'file_1', 'object': 'file', 'deleted': True } )
	assert ui[ 'upload_provider_file' ]( SimpleNamespace( name='source.pdf', getvalue=lambda: b'pdf' ) )[ 'id' ] == 'file_1'
	assert b'source.pdf' in calls[ 0 ].content
	assert ui[ 'refresh_files_table' ]( )[ 0 ][ 'id' ] == 'file_1'
	if provider == 'Claude':
		assert calls[ 1 ].url.params[ 'page' ] == 'cursor'
		assert state[ 'files_next_page' ] == 'file_1'
	else:
		assert calls[ 1 ].url.params[ 'page' ] == '2'
	assert ui[ 'retrieve_provider_file' ]( 'file_1' )[ 'filename' ] == 'source.pdf'
	assert ui[ 'ask_provider_file' ]( 'file_1', 'question' ) == 'answer'
	assert ui[ 'delete_provider_file' ]( 'file_1' )[ 'id' ] == 'file_1'


def test_ui_library_routes( ui: dict, transport: tuple ) -> None:
	"""Route library paging, indexing and multi-library queries through the SDK."""
	from types import SimpleNamespace
	_, client, calls, replies = transport
	wrapper = mistral.Libraries( )
	wrapper.client = client
	ui[ 'libraries' ] = wrapper
	state = ui[ 'st' ].session_state
	state.update( { 'libraries_page_token': 'cursor', 'libraries_page_size': 10,
		'libraries_documents_page': 2, 'libraries_model': 'test', 'libraries_max_tokens': 512,
		'libraries_system_instructions': 'brief' } )
	date = '2026-01-01T00:00:00Z'
	library = { 'id': 'lib', 'name': 'library', 'created_at': date, 'updated_at': date,
		'owner_id': None, 'owner_type': 'user', 'total_size': 0, 'nb_documents': 0, 'chunk_size': None }
	document = { 'id': 'doc', 'library_id': 'lib', 'hash': None, 'mime_type': None, 'extension': None,
		'size': 3, 'name': 'test.pdf', 'created_at': date, 'process_status': 'done', 'processing_status': 'done',
		'uploaded_by_id': None, 'uploaded_by_type': 'user', 'tokens_processing_total': 2 }
	page = { 'has_more': False, 'total_items': 1, 'total_pages': 1, 'current_page': 2, 'page_size': 10 }
	message = { 'type': 'message.output', 'object': 'entry', 'role': 'assistant', 'id': 'entry_1',
		'content': [ { 'type': 'text', 'text': 'answer' }, { 'type': 'tool_reference', 'tool': 'document_library', 'title': 'source.pdf' } ] }
	replies.extend( [ { 'data': [ library ], 'next_page_token': 'next' }, document,
		{ 'data': [ document ], 'pagination': page }, { 'object': 'conversation.response',
		'conversation_id': '1', 'usage': { 'total_tokens': 3 }, 'outputs': [ message ] } ] )
	assert ui[ 'list_provider_libraries' ]( )[ 0 ][ 'id' ] == 'lib'
	assert state[ 'libraries_next_page' ] == 'next'
	assert ui[ 'upload_library_document' ]( 'lib', SimpleNamespace( name='test.pdf', getvalue=lambda: b'pdf' ) )[ 'id' ] == 'doc'
	assert b'test.pdf' in calls[ 1 ].content
	assert ui[ 'list_library_documents' ]( 'lib' )[ 0 ][ 'id' ] == 'doc'
	assert calls[ 2 ].url.params[ 'page' ] == '2'
	assert ui[ 'query_provider_libraries' ]( [ 'lib', 'lib2' ], 'question' ) == 'answer'
	assert 'lib2' in calls[ -1 ].content.decode( )
	assert state[ 'libraries_sources' ][ 0 ][ 'title' ] == 'source.pdf'
	assert state[ 'libraries_usage' ][ 'total_tokens' ] == 3


@pytest.mark.parametrize( 'provider,module', [ ( 'Claude', claude ), ( 'Mistral', mistral ) ] )
def test_ui_native_extraction( ui: dict, transport: tuple, provider: str, module: object ) -> None:
	"""Distinguish Claude transcription from Mistral OCR model selection."""
	anthropic, client, calls, replies = transport
	wrapper = module.Files( )
	wrapper.client = anthropic if provider == 'Claude' else client
	ui.update( { 'provider_name': provider, 'files': wrapper } )
	ui[ 'state' ].update( { 'files_model': 'test', 'files_max_tokens': 512, 'files_ocr_model': 'ocr-test' } )
	if provider == 'Claude':
		replies.extend( [ CLAUDE_FILE, CLAUDE_MESSAGE ] )
		assert ui[ 'extract_provider_file' ]( 'file_1' ) == 'answer'
		assert json.loads( calls[ -1 ].content )[ 'max_tokens' ] == 512
	else:
		page = { 'index': 0, 'markdown': 'body', 'images': [ ], 'dimensions': None }
		replies.append( { 'model': 'ocr-test', 'pages': [ page ], 'usage_info': { 'pages_processed': 1 } } )
		assert ui[ 'extract_provider_file' ]( 'file_1' ) == 'body'
		assert json.loads( calls[ -1 ].content )[ 'model' ] == 'ocr-test'
