# Getting Started

## Requirements

- Python 3.11 or later
- Git
- A local Boo repository clone
- API credentials for the providers you intend to use

## Install and run Boo

From the repository root, create and activate a virtual environment, install the dependencies, and
start Streamlit:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints the local URL, normally `http://localhost:8501`.

## Configure provider credentials

Set each key required by your selected provider in the same PowerShell session before starting the
application:

```powershell
$env:ANTHROPIC_API_KEY = "your-anthropic-api-key"
$env:MISTRAL_API_KEY = "your-mistral-api-key"
```

Claude and Mistral can be used independently. Claude provides text, image analysis, provider Files,
and Boo's local Document Q&A. Mistral provides text, image generation and analysis, speech synthesis,
transcription, embeddings, Files/OCR, Libraries, and Boo's local Document Q&A. The UI displays
provider-supported modes; configuring a key does not add capabilities that the provider module or
application does not expose.

See [Configuration](configuration.md) for all provider key names and details about Files and
Libraries.

## Use Claude

1. Set `ANTHROPIC_API_KEY` and start the application.
2. Select Claude and a configured Claude model.
3. Choose Text, Images, Document Q&A, or Files.
4. Enter a prompt or provide the file/image input required by the selected workflow.
5. Review the response, source references, usage, or file result shown by the UI.

Claude Images is image analysis. Claude Files supports provider file operations and model-grounded
search, summary, survey, and generated text extraction. Generated extraction text is not the original
uploaded file; a file can be downloaded only when Anthropic reports it as downloadable.

## Use Mistral

1. Set `MISTRAL_API_KEY` and start the application.
2. Select Mistral and a model appropriate to the selected mode.
3. Choose Text, Images, Audio, Embeddings, Document Q&A, Files, or Libraries.
4. Provide the prompt, image, audio, text, or document input requested by the UI.
5. Review the response, transcript/audio, embedding data, OCR output, or library result.

Mistral Images supports generation and analysis; Boo does not expose image editing. Audio provides
speech synthesis and transcription. Embeddings supports the configured Mistral embedding models.
Files extraction uses OCR and returns Markdown. Libraries are provider-managed document indexes;
their indexing and queries are separate from generic vector-store operations.

## Build the documentation

The project declares documentation dependencies in `requirements.txt`. Install the project
requirements, then run:

```powershell
python -m mkdocs serve
python -m mkdocs build
```

The first command serves the site locally; the second writes the static site to `site/`.
