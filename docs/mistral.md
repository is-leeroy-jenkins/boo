# Mistral

Boo reads `MISTRAL_API_KEY` from environment-backed configuration. Set the key before starting
Streamlit. Model choices are maintained in `config.py`; availability depends on the Mistral account.

## Boo modes

| Mode | Current Boo behavior |
| --- | --- |
| Text | Native Chat/Conversations text generation, optional streaming, reasoning and supported request settings. |
| Images | Image generation and image analysis. Image editing is not configured in Boo. |
| Audio | Text-to-speech and transcription, with task-specific controls. |
| Embeddings | Text chunking and vector generation, with source, vector and usage display. |
| Document Q&A | Boo-local extraction, chunking and retrieval followed by Mistral Chat. |
| Files | Upload, page-based listing, metadata retrieval, download, OCR text extraction, question, summary, survey and delete. |
| Libraries | Indexed document library lifecycle, document status, and grounded search across one or more libraries. |

## Embeddings

Boo offers `mistral-embed` and `codestral-embed`. Both use numeric float encoding for the normal
embedding workflow. Boo exposes custom dimensions up to 3072 and `float`, `int8`, or `uint8`
unpacked data types for Codestral Embed only. `mistral-embed` has fixed dimensions and uses float
output. When dimensions are zero, Boo omits the custom dimension and the provider uses its default.

Boo chunks input before sending it when a chunk size is selected and shows ordered vectors next to
their source chunks. This is embedding generation and display; it does not persist vectors into a
Mistral-hosted vector store.

## Audio

The task selector exposes Text-to-Speech and Transcribe. Synthesis uses Mistral's configured
speech model and available voices. Boo can request streamed speech, but collects the resulting
audio before making it available for playback or download. Transcription supports standard and
streaming requests; language selection can be left on automatic detection.

## Files and OCR

Files uses a zero-based page number and page size. Boo uploads document inputs with the `ocr`
purpose, lists provider file records, retrieves metadata, downloads files, and deletes files.
Extraction uses the configured Mistral OCR model and displays recognized Markdown text. This
extraction behavior is separate from the general OCR class's richer page/table/image methods.

Ask, Summarize and Survey call the corresponding file-aware provider class methods. Survey accepts
a list of file IDs. The provider response may contain usage metadata; source records are displayed
when the API returns them.

## Libraries

Libraries are a separate Mistral indexed-document service. Boo can create, list, retrieve, update,
and delete libraries. In the Documents tab it can add a file for indexing, list or retrieve document
records to inspect status, and delete a document. Indexing can be asynchronous.

The Ask tab searches the selected library or surveys the selected library IDs. Boo displays the
provider answer, returned grounding references, and usage. The Libraries mode does not provide
generic vector-store creation, embedding uploads, or similarity-score controls.

## Provider classes

::: mistral.Chat

::: mistral.Images

::: mistral.Embeddings

::: mistral.TTS

::: mistral.Transcription

::: mistral.Files

::: mistral.OCR

::: mistral.Libraries
