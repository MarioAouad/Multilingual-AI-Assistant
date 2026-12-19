# Windows setup, step by step

Run the commands in **PowerShell**. Skip any tools you already have installed.

## 1. Open the project

```powershell
git clone https://github.com/MarioAouad/Multilingual-AI-Assistant.git
Set-Location Multilingual-AI-Assistant
Get-ChildItem -LiteralPath .\data\pdfs -Filter '*.pdf'
```

If you already have the project folder, open PowerShell there and skip the clone and directory change. The last command should show the Clouds and OpenStax PDFs. Keep the command window open for the next steps. The app reads source PDFs from `data/pdfs/` and saves generated indexes and source snapshots under `.data/`.

## 2. Get Python 3.12

Python runs the PDF reader, search system, web server and tests. Run `python --version`. If the result is Python 3.12.x, including Anaconda's Python 3.12, continue to step 3. If you use Anaconda and PowerShell opens the Microsoft Store, open **Anaconda PowerShell Prompt** in the project folder instead.

If Python 3.12 is missing, get the **Python install manager** from [python.org](https://www.python.org/downloads/windows/). Reopen PowerShell in the project folder, then run these commands from the [Windows Python guide](https://docs.python.org/3/using/windows.html).

```powershell
py install 3.12
py -3.12 --version
```

If `py -3.12` works but `python` points to a different version, replace the first command in step 3 with `py -3.12 -m venv .venv`.

## 3. Create an isolated environment and install six packages

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe app.py check
```

The [virtual environment](https://docs.python.org/3/library/venv.html) keeps this project's packages separate. Calling its Python directly avoids PowerShell activation scripts.

| Package | What the project uses it for |
|---|---|
| [pdfplumber](https://pypi.org/project/pdfplumber/0.11.9/) | Text, column layout, captions and table cells |
| [pypdfium2](https://pypi.org/project/pypdfium2/5.14.0/) | Render original figures, including diagrams made of lines and text |
| [Pillow](https://pypi.org/project/pillow/13.0.0/) | Create diagrams and prepare image crops |
| [NumPy](https://pypi.org/project/numpy/2.3.5/) | Store embedding vectors and compute similarity |
| [openpyxl](https://pypi.org/project/openpyxl/3.1.5/) | Export benchmark results and read human scores from Excel |
| [python-dotenv](https://pypi.org/project/python-dotenv/1.2.1/) | Read the local OpenRouter key and model settings from `.env` |

Pip also installs their supporting libraries. You do not need Node, Docker, a vector database, a separate GPU toolkit or a paid key for the first test. The `check` command reads local settings, lists source PDFs, checks the active index and asks local Ollama which models are installed. It does not print your key or check your account with OpenRouter. Missing cloud credentials and an offline Ollama service are fine for step 4.

## 4. Optional offline test

For a quick check without any model download, run the following. Skip this step if you are going straight to full setup. Running `ingest --sparse` after a full build switches the active index back to keyword search.

```powershell
.\.venv\Scripts\python.exe app.py ingest --sparse
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe app.py serve
```

Open [the local app](http://127.0.0.1:8765). Choose the Figure 4.22 example and click **Search**. Expect the original image and a link to printed page 125. Two warnings about astronomy PDF pages 40 and 74 are expected. Those pages have no body text. Offline search returns English excerpts. Press **Ctrl+C** in PowerShell to stop the server before continuing.

## 5. Download one local embedding model

Start the **Ollama** app from the Windows Start menu. If it is missing, use [Ollama for Windows](https://docs.ollama.com/windows). Run these commands in PowerShell.

```powershell
ollama list
ollama pull qwen3-embedding:0.6b
ollama list
```

Skip the pull if the exact model is already listed. [Qwen3 Embedding](https://ollama.com/library/qwen3-embedding:0.6b) converts English questions and passages into vectors so the app can find related meaning across different wording. The app sends this work to [Ollama on localhost](https://docs.ollama.com/api/embed). You do not need a local chat or vision model.

If `ollama list` cannot connect, run `ollama serve` in a separate terminal and leave it open. If it reports that the port is occupied, use the running Ollama instance.

## 6. Build the full index

```powershell
.\.venv\Scripts\python.exe app.py ingest
```

Wait for the page count and all four chunk counts. This takes longer than the offline build because it embeds documents and detects semantic boundaries. The index is persistent. Rebuild after changing PDFs, extraction code or the embedding model. Restart the web server to load the new snapshot. A failed build leaves the last working pointer in place.

For the supplied files, expect 100 pages. After indexing you can run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` to check the offline test suite. Live OpenRouter calls are simulated in these tests.

## 7. Configure OpenRouter and start the multilingual assistant

Create a limited-budget key on [OpenRouter's Keys page](https://openrouter.ai/settings/keys). Check model availability and pricing for your account first. One key covers translation, answers, image analysis, verification and optional image generation. You can leave the model settings commented out.

```powershell
if (!(Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
notepad .env
```

In the local `.env` file beside `app.py`, paste your actual key immediately after `OPENROUTER_API_KEY=`. Save the file as `.env`, without a `.txt` extension. Keep the key out of `.env.example`, commits, chat and screenshots. The app reads `.env` on startup. Restart after edits. Existing PowerShell environment variables take precedence.

```powershell
.\.venv\Scripts\python.exe app.py check
.\.venv\Scripts\python.exe app.py serve --cloud
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The status should say **OpenRouter · HYBRID** with the default full index. Try *Quelle est la température effective du Soleil selon le tableau 15.1 ?* Check for **5800 K** and a citation to page 503. Expand the English draft to check the translation.

The server uses [OpenRouter authentication](https://openrouter.ai/docs/api/reference/authentication). The key stays in plain text in your private local `.env`, which Git ignores. To avoid storing the key on disk, leave the file blank and set the key in the PowerShell session instead. To use the file again after a shell override, run `Remove-Item Env:OPENROUTER_API_KEY` in that session.

**On subsequent launches**, start Ollama, open PowerShell in the project folder and run `.\.venv\Scripts\python.exe app.py serve --cloud`. No need to recreate the environment, pull models or reindex unchanged documents.

### Cloud model choices

| Setting | Default and purpose |
|---|---|
| `CHAT_MODEL` | [google/gemini-3.1-flash-lite](https://openrouter.ai/google/gemini-3.1-flash-lite) for translation, evidence checks and answers |
| `VISION_MODEL` | Same model by default, with source image input |
| `VERIFY_MODEL` | Same vision model in a separate request. You can choose a different vision-capable model for stronger independence |
| `IMAGE_MODEL` | `bytedance-seed/seedream-4.5` via [OpenRouter's Images API](https://openrouter.ai/docs/guides/overview/multimodal/image-generation), only for the paid AI image option |

To change a model, set its environment variable before starting the server, for example `$env:CHAT_MODEL = 'google/gemini-3.1-flash-lite'`. Use a model that accepts JSON output. Vision and verification also require image input.

For the first illustration test, keep **Local diagram** selected and ask *Show Figure 4.22 and draw a new diagram of a total solar eclipse.* The drawing runs locally. OpenRouter still handles the answer, figure inspection and verification. **AI image** enables an additional billed generation request with at most one repair attempt. A failed verification withholds the candidate.

## 8. Optional benchmark model

```powershell
ollama pull embeddinggemma:300m
.\.venv\Scripts\python.exe benchmark.py
```

[EmbeddingGemma](https://ollama.com/library/embeddinggemma) is model B for the controlled comparison. Skip this step to use the standard hybrid assistant. The retrieval benchmark uses local models only. See [evaluation instructions](EVALUATION.md) for the separate paid test and human scoring.

### Troubleshooting

- **HTTP 401, 402 or 429** — Check the OpenRouter key, available credit or rate limits. Confirm access to the selected models in the OpenRouter dashboard.
- **Port already in use** — Stop the previous server or add `--port 8766` after `serve` and open that port instead.
- **Only source excerpts appear** — Verify the server was started with `--cloud` and read the warning shown above the sources.
- **Embedding error** — Check `ollama list` and repeat step 6. Use `--sparse` in step 4 if you only need to inspect figures or search the PDF text.
- **Windows reports a long file path** — Copy the project with its two PDFs to a shorter path such as `C:\Orbit`, then recreate `.venv` there.
