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
		if module is mistral:
			replies.extend( [ { 'url': 'https://example.org/document.pdf' } ] * count )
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
	assert wrapper.create( [ 'one', 'two' ], dimensions=1 ) == [ [ 0.5 ], [ 0.5 ] ]
	assert wrapper.get_usage( )[ 'prompt_tokens' ] == 2
	with pytest.raises( Error ):
		wrapper.create( 'text', dimensions=0 )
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
	"""Retrieve a generated image and query one or more document libraries."""
	_, client, calls, replies = transport
	images = mistral.Images( )
	images.client = client
	message = { 'type': 'message.output', 'object': 'entry', 'role': 'assistant', 'id': 'entry_1',
		'content': [ { 'type': 'tool_file', 'file_id': 'image_1', 'tool': 'image_generation' } ] }
	record = { 'object': 'conversation.response', 'conversation_id': '1', 'usage': { }, 'outputs': [ message ] }
	answer = dict( record, outputs=[ dict( message, content='found' ) ] )
	replies.extend( [ record, httpx2.Response( 200, content=b'png', headers={ 'content-type': 'application/octet-stream' } ), answer, answer ] )
	assert images.generate( 'draw', 'test' ) == b'png'
	libraries = mistral.Libraries( )
	libraries.client = client
	assert libraries.search( 'first', 'question', 'test' ) == 'found'
	assert libraries.survey( [ 'first', 'second' ], 'question', 'test' ) == 'found'
	assert json.loads( calls[ -1 ].content )[ 'tools' ][ 0 ][ 'library_ids' ] == [ 'first', 'second' ]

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

def test_claude_batches( transport: tuple ) -> None:
	"""Exercise batch lifecycle and streamed JSONL results.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	client, _, calls, replies = transport
	batches = claude.Batches( )
	batches.client = client
	batch = { 'id': 'msgbatch_1', 'type': 'message_batch', 'processing_status': 'ended',
		'created_at': '2026-01-01T00:00:00Z', 'expires_at': '2026-01-10T00:00:00Z',
		'request_counts': { 'processing': 0, 'succeeded': 1, 'errored': 0, 'canceled': 0, 'expired': 0 },
		'results_url': 'https://api.anthropic.com/v1/messages/batches/msgbatch_1/results' }
	result = { 'custom_id': 'first', 'result': { 'type': 'succeeded', 'message': CLAUDE_MESSAGE } }
	replies.extend( [ batch, batch, { 'data': [ batch ], 'has_more': False }, batch, batch,
		httpx2.Response( 200, text=json.dumps( result ) + '\n', headers={ 'content-type': 'application/jsonl' } ),
		{ 'id': 'msgbatch_1', 'message_batch_id': 'msgbatch_1', 'type': 'message_batch_deleted' } ] )
	requests = [ { 'custom_id': 'first', 'params': { 'model': 'test', 'max_tokens': 10,
		'messages': [ { 'role': 'user', 'content': 'hello' } ] } } ]
	assert batches.create( requests )[ 'id' ] == 'msgbatch_1'
	assert json.loads( calls[ 0 ].content )[ 'requests' ] == requests
	assert batches.retrieve( 'msgbatch_1' )[ 'processing_status' ] == 'ended'
	assert batches.list( after_id='msgbatch_0' )[ 'data' ][ 0 ][ 'id' ] == 'msgbatch_1'
	assert calls[ -1 ].url.params[ 'after_id' ] == 'msgbatch_0'
	batches.cancel( 'msgbatch_1' )
	assert calls[ -1 ].url.path.endswith( '/cancel' )
	assert list( batches.results( 'msgbatch_1' ) )[ 0 ][ 'custom_id' ] == 'first'
	assert batches.delete( 'msgbatch_1' )[ 'id' ] == 'msgbatch_1'
	assert calls[ -1 ].method == 'DELETE'

def test_mistral_batches( transport: tuple ) -> None:
	"""Exercise inline and uploaded jobs and result retrieval.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	_, client, calls, replies = transport
	jobs = mistral.Batches( )
	jobs.client = client
	job = { 'id': 'job', 'object': 'batch', 'input_files': [ ], 'endpoint': '/v1/chat/completions',
		'errors': [ ], 'status': 'QUEUED', 'created_at': 1, 'total_requests': 1, 'completed_requests': 0,
		'succeeded_requests': 0, 'failed_requests': 0 }
	replies.extend( [ job, job, job, { 'total': 1, 'data': [ job ], 'object': 'list' }, job,
		{ 'id': 'job', 'object': 'batch', 'deleted': True } ] )
	requests = [ { 'custom_id': 'a', 'body': { 'messages': [ { 'role': 'user', 'content': 'test' } ] } } ]
	assert jobs.create( requests, 'test' )[ 'id' ] == 'job'
	assert json.loads( calls[ 0 ].content )[ 'requests' ] == requests
	jobs.create_from_files( [ 'f1' ], 'test' )
	assert json.loads( calls[ 1 ].content )[ 'input_files' ] == [ 'f1' ]
	assert jobs.retrieve( 'job', inline=True )[ 'status' ] == 'QUEUED'
	assert calls[ -1 ].url.params[ 'inline' ] == 'true'
	assert jobs.list( )[ 'total' ] == 1
	jobs.cancel( 'job' )
	assert calls[ -1 ].url.path.endswith( '/cancel' )
	assert jobs.delete( 'job' )[ 'deleted' ]

def test_claude_skills( transport: tuple ) -> None:
	"""Verify multipart packages and skill version routes.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	client, _, calls, replies = transport
	skills = claude.Skills( )
	skills.client = client
	files = [ ( 'demo/SKILL.md', b'---\nname: demo\ndescription: test\n---\nExample' ) ]
	skill = { 'id': 'skill_1', 'type': 'skill', 'display_name': 'demo', 'source': { 'type': 'custom' },
		'created_at': '2026-01-01T00:00:00Z', 'updated_at': '2026-01-01T00:00:00Z', 'latest_version_id': 'v1' }
	version = { 'id': 'v1', 'type': 'skill_version', 'skill_id': 'skill_1',
		'created_at': skill[ 'created_at' ], 'name': 'demo', 'description': 'test' }
	replies.extend( [ skill, skill, { 'data': [ skill ] }, version, version, { 'data': [ version ] },
		{ 'id': 'v1', 'skill_version_id': 'v1', 'type': 'skill_version_deleted' }, { 'id': 'skill_1', 'skill_id': 'skill_1', 'type': 'skill_deleted' } ] )
	assert skills.create( files )[ 'id' ] == 'skill_1'
	assert b'demo/SKILL.md' in calls[ 0 ].content
	assert skills.retrieve( 'skill_1' )[ 'display_name' ] == 'demo'
	assert skills.list( page='page_a' )[ 'data' ][ 0 ][ 'id' ] == 'skill_1'
	assert calls[ -1 ].url.params[ 'page' ] == 'page_a'
	assert skills.create_version( 'skill_1', files )[ 'id' ] == 'v1'
	assert skills.retrieve_version( 'skill_1', 'v1' )[ 'name' ] == 'demo'
	assert skills.list_versions( 'skill_1' )[ 'data' ][ 0 ][ 'id' ] == 'v1'
	skills.delete_version( 'skill_1', 'v1' )
	skills.delete( 'skill_1' )
	assert [ request.method for request in calls[ -2: ] ] == [ 'DELETE', 'DELETE' ]

def test_mistral_skills( transport: tuple ) -> None:
	"""Check skill definition and version requests through the Mistral SDK.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	_, client, calls, replies = transport
	skills = mistral.Skills( )
	skills.client = client
	definition = { 'description': 'test', 'body': 'demo' }
	skill = { 'id': 'skill', 'name': 'demo', 'version': 1, 'definition': definition }
	replies.extend( [ skill, skill, { 'data': [ skill ], 'nextPageToken': 'next' }, { 'version': 2 },
		{ 'data': [ { 'version': 1 } ] }, skill, { } ] )
	assert skills.create( 'demo', definition )[ 'id' ] == 'skill'
	assert json.loads( calls[ 0 ].content )[ 'definition' ] == definition
	assert skills.retrieve( 'skill' )[ 'name' ] == 'demo'
	assert skills.list( page_token='cursor' )[ 'data' ][ 0 ][ 'name' ] == 'demo'
	assert 'cursor' in calls[ -1 ].url.params.values( )
	assert skills.create_version( 'skill', definition )[ 'version' ] == 2
	assert skills.list_versions( 'skill' )[ 'data' ][ 0 ][ 'version' ] == 1
	assert skills.retrieve_version( 'skill', 1 )[ 'version' ] == 1
	skills.delete( 'skill' )
	assert calls[ -1 ].method == 'DELETE'

def test_classifiers( transport: tuple ) -> None:
	"""Distinguish moderation and classification payloads for chat and text.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	_, client, calls, replies = transport
	classifiers = mistral.Classifiers( )
	classifiers.client = client
	messages = [ { 'role': 'user', 'content': 'test' } ]
	replies.extend( [ { 'id': 'id', 'model': 'test', 'results': [ ] } ] * 4 )
	classifiers.moderate( 'text', 'test' )
	classifiers.moderate_chat( messages, 'test' )
	classifiers.classify( 'text', 'test' )
	classifiers.classify_chat( messages, 'test' )
	assert [ request.url.path for request in calls ] == [ '/v1/moderations', '/v1/chat/moderations',
		'/v1/classifications', '/v1/chat/classifications' ]
	assert [ json.loads( request.content )[ 'input' ] for request in calls ] == [
		'text', messages, 'text', { 'messages': messages } ]

def test_fim( transport: tuple ) -> None:
	"""Check synchronous and streamed fill-in-the-middle completions.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	_, client, calls, replies = transport
	fim = mistral.FIM( )
	fim.client = client
	event = { 'id': '1', 'model': 'test', 'created': 1, 'object': 'chat.completion.chunk',
		'choices': [ { 'index': 0, 'delta': { 'content': '42' }, 'finish_reason': 'stop' } ] }
	replies.extend( [ MISTRAL_MESSAGE, httpx2.Response( 200, text='data: ' + json.dumps( event ) + '\n\ndata: [DONE]\n\n',
		headers={ 'content-type': 'text/event-stream' } ) ] )
	assert fim.complete( 'print(', 'test', ')' )[ 'choices' ][ 0 ][ 'message' ][ 'content' ] == 'answer'
	assert list( fim.stream( 'print(', 'test', ')' ) )[ 0 ][ 'choices' ][ 0 ][ 'delta' ][ 'content' ] == '42'
	for request in calls:
		assert json.loads( request.content )[ 'suffix' ] == ')'
		assert request.url.path == '/v1/fim/completions'

def test_agents( transport: tuple ) -> None:
	"""Exercise agent setup, retrieval, versions, updates and deletion.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	_, client, calls, replies = transport
	agents = mistral.Agents( )
	agents.client = client
	agent = { 'id': 'a', 'name': 'demo', 'model': 'test', 'object': 'agent', 'version': 1,
		'versions': [ 1 ], 'source': 'api', 'deployment_chat': False,
		'created_at': '2026-01-01T00:00:00Z', 'updated_at': '2026-01-01T00:00:00Z' }
	replies.extend( [ agent, agent, agent, { 'object': 'list', 'data': [ agent ], 'next_page_token': 'more' }, [ agent ], httpx2.Response( 204 ) ] )
	assert agents.create( 'demo', 'test', tools=[ { 'type': 'web_search' } ] )[ 'id' ] == 'a'
	assert json.loads( calls[ 0 ].content )[ 'tools' ][ 0 ][ 'type' ] == 'web_search'
	assert agents.retrieve( 'a' )[ 'name' ] == 'demo'
	agents.update( 'a', 'Be brief.' )
	assert json.loads( calls[ -1 ].content )[ 'instructions' ] == 'Be brief.'
	assert agents.list( page_token='cursor' )[ 'next_page_token' ] == 'more'
	assert calls[ -1 ].url.params[ 'page_token' ] == 'cursor'
	assert agents.list_versions( 'a' )[ 0 ][ 'version' ] == 1
	agents.delete( 'a' )
	assert calls[ -1 ].method == 'DELETE'

def test_stored_conversations( transport: tuple ) -> None:
	"""Verify independent model and agent requests and conversation continuation.

	Purpose:
		Inspect serialized requests and wrapper state using offline provider clients.

	Args:
		transport (tuple): Anthropic and Mistral clients, recorded requests and queued responses.

	Returns:
		None.
	"""
	_, client, calls, replies = transport
	turns = mistral.Conversations( )
	turns.client = client
	turn = { 'conversation_id': 'c', 'object': 'conversation.response', 'outputs': [ ], 'usage': { } }
	record = { 'id': 'c', 'object': 'conversation', 'model': 'test', 'created_at': '2026-01-01T00:00:00Z',
		'updated_at': '2026-01-01T00:00:00Z' }
	replies.extend( [ turn, turn, turn, { 'conversation_id': 'c', 'entries': [ ], 'object': 'conversation.history' },
		{ 'conversation_id': 'c', 'messages': [ ], 'object': 'conversation.messages' }, record, [ record ], httpx2.Response( 204 ) ] )
	assert turns.start( 'test', 'test', tools=[ { 'type': 'code_interpreter' } ] )[ 'conversation_id' ] == 'c'
	assert json.loads( calls[ -1 ].content )[ 'store' ] is False
	turns.start_agent( 'test', 'a', store=True )
	body = json.loads( calls[ -1 ].content )
	assert body[ 'agent_id' ] == 'a' and 'model' not in body
	turns.append( 'c', 'continue' )
	assert json.loads( calls[ -1 ].content )[ 'inputs' ] == 'continue'
	assert turns.history( 'c' )[ 'entries' ] == [ ]
	assert turns.messages( 'c' )[ 'messages' ] == [ ]
	assert turns.retrieve( 'c' )[ 'model' ] == 'test'
	assert turns.list( )[ 0 ][ 'id' ] == 'c'
	turns.delete( 'c' )
	assert calls[ -1 ].method == 'DELETE'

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
