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
