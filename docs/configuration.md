# Configuration

Boo reads provider credentials through environment variables exposed by `config.py`. Configure only
the providers you plan to use; provider credentials are not required to import the application.

## Provider credentials

| Provider | Environment variable | Boo workflows |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | GPT text, images, audio, embeddings, files, and vector stores |
| Google Gemini | `GEMINI_API_KEY` | Gemini text and the configured multimodal, file-search, and Google workflows |
| xAI Grok | `XAI_API_KEY` | Grok text, images, files, embeddings, and collections |
| Anthropic Claude | `ANTHROPIC_API_KEY` | Text, image analysis, local Document Q&A, and Anthropic Files |
| Mistral | `MISTRAL_API_KEY` | Text, image generation/analysis, audio, embeddings, Files/OCR, and Libraries |

Set keys in PowerShell before launching Streamlit:

```powershell
$env:OPENAI_API_KEY = "your-openai-api-key"
$env:GEMINI_API_KEY = "your-gemini-api-key"
$env:XAI_API_KEY = "your-xai-api-key"
$env:ANTHROPIC_API_KEY = "your-anthropic-api-key"
$env:MISTRAL_API_KEY = "your-mistral-api-key"
streamlit run app.py
```

Do not commit credentials or include them in logs, screenshots, prompts, or issue reports. For a
hosted deployment, configure the variables in that host's secret/environment settings.

## Provider modes

The provider-specific mode and model lists are maintained in `config.py` and consumed by `app.py`.
Claude exposes Text, Images (analysis), Document Q&A, and Files. Mistral exposes Text, Images
(generation and analysis), Audio (speech synthesis and transcription), Embeddings, Document Q&A,
Files, and Libraries. Image editing is not exposed for either provider. Boo's Document Q&A uses
local retrieval and the selected provider's chat capability; it is separate from provider Files and
Mistral Libraries.

For Claude Files, list pagination uses the provider's opaque next-page cursor. Model-grounded file
search, summary, survey, and text extraction are available; extraction generates text and is not a
download. Original download is available only when Anthropic marks the file downloadable.

For Mistral Files, pagination uses page and page-size controls. The Files extraction workflow uses
Mistral OCR and returns Markdown. Mistral Libraries manage provider-indexed documents and native
grounded queries; they are separate from the generic Vector Stores mode.

## Configuration files

| File | Purpose |
| --- | --- |
| `config.py` | Environment-derived keys, provider model/mode lists, and application constants |
| `requirements.txt` | Application and documentation dependencies currently declared by the project |
| `mkdocs.yml` | MkDocs theme, navigation, and API documentation configuration |

Do not add provider credentials to `config.py`; it reads them from the process environment. Model
IDs, capabilities, and controls should agree with both the provider modules and `app.py`.

## Documentation build

From the repository root, build the MkDocs site with:

```powershell
python -m mkdocs build
```

The API pages use `mkdocstrings` to render module and class documentation. The navigation entries
for Claude and Mistral point to `docs/claude.md` and `docs/mistral.md`.
