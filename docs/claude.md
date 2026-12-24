# Anthropic Claude

Boo reads `ANTHROPIC_API_KEY` from environment-backed configuration. Set the key before starting
Streamlit. Provider model choices are maintained in `config.py`; account access and current model
availability are controlled by Anthropic.

## Boo modes

| Mode | Current Boo behavior |
| --- | --- |
| Text | Text generation and streaming, model-specific reasoning controls, supported tool choices, response format/schema, stop sequences, context, sources, and usage. |
| Images | Analyze one or more uploaded images with a Claude model. |
| Document Q&A | Retrieve relevant excerpts locally in Boo, then send the question and retrieved context through the Claude Chat class. |
| Files | Upload, cursor-paginate, retrieve metadata, delete, search, summarize, survey multiple files, and request model-generated extraction. |

Claude image generation and editing are not available in Boo's current configuration. Document Q&A
uses Boo's local document pipeline; it is distinct from the Files mode.

## Files behavior and limits

Claude Files uses an opaque cursor for pagination. Upload, list, retrieve and delete operate on
provider file identifiers. Search, summary and survey use Claude to answer from uploaded file
references. The Extract action requests a model-generated transcription of visible file content, so
its output is generated text and is subject to the output token limit. It does not download original
uploaded bytes. Original downloads are limited to files marked downloadable by Anthropic; many
uploaded inputs are not downloadable.

## Provider classes

::: claude.Chat

::: claude.Images

::: claude.Files
