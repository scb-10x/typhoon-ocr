## Typhoon OCR

Typhoon OCR is a model for extracting structured markdown from images or PDFs. It supports document layout analysis and table extraction, returning results in markdown or HTML. This package is a simple Gradio website to demonstrate the performance of Typhoon OCR.

### Features

- Upload a PDF or image (single page)
- Extracts and reconstructs document content as markdown
- Supports different prompt modes for layout or structure
- Language: English, Thai
- Uses a local or remote OpenAI-compatible API (e.g., vllm, opentyphoon.ai)
- See blog for more detail https://opentyphoon.ai/blog/en/typhoon-ocr-release

### Requirements

- Linux / Mac with python (window not supported at the moment)

### Install

```bash
pip install typhoon-ocr
```

or to run the gradio app.

```bash
pip install -r requirements.txt
# edit .env
# pip install vllm # optional for hosting a local server
```

### Mac specific

```
brew install poppler
# The following binaries are required and provided by poppler:
# - pdfinfo
# - pdftoppm
```

### Linux specific

```
sudo apt-get update
sudo apt-get install poppler-utils
# The following binaries are required and provided by poppler-utils:
# - pdfinfo
# - pdftoppm
```

### Start vllm

```bash
# Typhoon OCR 1.5 (2B): the model the package's default task_type="v1.5" is written for
vllm serve typhoon-ai/typhoon-ocr1.5-2b --served-model-name typhoon-ocr --port 8101
```

```python
from typhoon_ocr import ocr_document
text = ocr_document("doc.pdf", page_num=1, base_url="http://localhost:8101/v1", api_key="EMPTY")
```

The older v1 models are served the same way, e.g. `vllm serve typhoon-ai/typhoon-ocr-7b --served-model-name typhoon-ocr --dtype bfloat16 --port 8101`, with `task_type="default"` or `"structure"`.

### Faster local serving (measured on one 16 GB GPU)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmarks/img/ocr15_throughput_dark.png">
  <img alt="Pages per minute: 2.2 by default, 16.9 with the settings below (7.6x), same model and request" src="docs/benchmarks/img/ocr15_throughput_light.png">
</picture>

- **16.9 pages/min instead of 2.2 (7.6×)** with 16 pages in flight. One page at a time: **median 19.0 → 14.5 s per page**.
- Measured on an RTX 5060 Ti 16 GB with vLLM 0.34.0 and 80 Thai/English document pages. Accuracy stayed within the noise of re-running the default setup.
- Full results, method, a machine-readable summary and caveats: [docs/benchmarks/local-serving-rtx5060ti.md](docs/benchmarks/local-serving-rtx5060ti.md).

```bash
vllm serve typhoon-ai/typhoon-ocr1.5-2b --served-model-name typhoon-ocr --port 8101 \
  --max-model-len 20480 --max-num-seqs 16 \
  --limit-mm-per-prompt '{"image":{"count":1,"width":1800,"height":1800}}' \
  --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4,"prompt_lookup_min":2}'
```

Send 8–16 pages at once, for example with a `ThreadPoolExecutor` around `ocr_document()`. Stop a stream once its last ~2,000 characters are periodic: a few pages loop until `max_tokens`. Keep `width`/`height` at least as large as the images you send.

### Run Gradio demo

```bash
python app.py
```

### Dependencies

- openai
- python-dotenv
- ftfy
- pypdf
- gradio
- vllm (for hosting an inference server)
- pillow

### Debug

- If `Error processing document` occur. Make sure you have install `brew install poppler` or `apt-get install poppler-utils`.

### License

This project is licensed under the Apache 2.0 License. See individual datasets and checkpoints for their respective licenses.
