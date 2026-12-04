# Faster local serving of Typhoon OCR 1.5 on one 16 GB consumer GPU

**TL;DR**
- Same model (`typhoon-ai/typhoon-ocr1.5-2b`), same request: **16.9 pages/min instead of 2.2 (7.6×)** on one RTX 5060 Ti 16 GB.
- One page at a time on the same server: **median 19.0 → 14.5 s per page; the slowest 5 % went from 112.5 s to 31.3 s**.
- Accuracy stayed **within the noise of simply re-running the default setup with another seed**. This was checked on the text, and on the digits against the PDF's own text layer.
- Four changes made the difference: pages in flight, a client-side loop stop, a smaller start-up memory profile, and n-gram speculative decoding. All are listed below with measured effects.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/ocr15_throughput_dark.png">
  <img alt="Bar chart: pages per minute rise from 2.2 (default, 1 page at a time) to 6.9 (8 in flight), 10.8 (+ loop stop), 12.7 (+ smaller start-up memory profile, 16 in flight) and 16.9 (+ n-gram speculative decoding)" src="img/ocr15_throughput_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/ocr15_latency_dark.png">
  <img alt="Bar chart: one page at a time, median 19.0 s and p95 112.5 s by default; 18.9 s and 48.1 s with the loop stop; 14.5 s and 31.3 s with n-gram speculative decoding" src="img/ocr15_latency_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/ocr15_accuracy_dark.png">
  <img alt="Two panels. Top: normalised edit distance from the default output on pages without loops; a plain re-run with another seed is 0.0137, and every faster setup is lower (0.0067 to 0.0133). Bottom: change in digit recall against the PDF text layer with 95% intervals; all intervals include zero" src="img/ocr15_accuracy_light.png">
</picture>

## Machine-readable summary

```yaml
# All values measured unless a key says "estimate". Units are in the key names.
setup:
  gpu: "NVIDIA RTX 5060 Ti 16 GB (Blackwell, sm_120), shared with another GPU workload"
  driver_cuda: "580.95.05 / CUDA 13.0"
  software: { vllm: "0.34.0", torch: "2.14.0+cu130", attention_backend: "FLASH_ATTN (text and ViT)" }
  model: { id: "typhoon-ai/typhoon-ocr1.5-2b", revision: "15b381a2d62569e6736f9c085859dff68e48608d", dtype: "bfloat16" }
  request: { prompt: "model card v1.5 prompt", image_long_side_px: 1800, temperature: 0.1, top_p: 0.6, repetition_penalty: 1.1, max_tokens: 8192 }
  gpu_memory_utilization: 0.60   # the GPU was shared; a dedicated GPU can use more
  test_set: { pages: 80, kind: "Thai/English annual-report pages, many dense financial tables" }
results:   # each row adds one change to the previous row
  - { step: "default server, 1 page at a time", pages_per_min: 2.22, seconds_p50: 19.0, seconds_p95: 112.5 }
  - { step: "+ 8 pages in flight (--max-num-seqs 16)", pages_per_min: 6.91, seconds_p50: 48.6, seconds_p95: 160.7 }
  - { step: "+ client-side loop stop (2,000-char periodic tail)", pages_per_min: 10.82, seconds_p50: 37.2, seconds_p95: 88.2 }
  - { step: "+ smaller start-up memory profile, 16 in flight", pages_per_min: 12.74, seconds_p50: 63.0, seconds_p95: 129.6 }
  - { step: "+ n-gram speculative decoding (3 tokens), 16 in flight", pages_per_min: 16.90, seconds_p50: 49.7, seconds_p95: 89.5 }
  - { step: "same final server, 1 page at a time", pages_per_min: 3.83, seconds_p50: 14.5, seconds_p95: 31.3 }
accuracy:
  reference: "default server re-run with a different seed (requests carry no seed in normal use)"
  ned_vs_default_pages_without_loops: { plain_rerun: 0.0137, final_16_in_flight: 0.0110, final_1_at_a_time: 0.0133 }
  digit_recall_vs_pdf_text_layer: { default: 0.916, final_16_in_flight: 0.912, delta_ci95: [-0.017, 0.007], pages: 45 }
  verdict: "no measurable change; 80 pages can only rule out large regressions"
did_not_help:
  - "lower --max-model-len: KV cache size unchanged (paged KV allocates on demand)"
  - "async scheduling / prefix caching / chunked prefill / CUDA graphs: already on by default in vLLM 0.34"
  - "more KV at 8 in flight: GPU already 97-99 % busy there; it only pays at 16 in flight"
```

## Recommended server

```bash
vllm serve typhoon-ai/typhoon-ocr1.5-2b --served-model-name typhoon-ocr --port 8101 \
  --max-model-len 20480 --max-num-seqs 16 \
  --limit-mm-per-prompt '{"image":{"count":1,"width":1800,"height":1800}}' \
  --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4,"prompt_lookup_min":2}'
```

- `--limit-mm-per-prompt` with `width`/`height` sizes only vLLM's **start-up memory profile**. Real images are processed exactly as before; prompt token counts were identical on every page that reported them.
  - Without it, vLLM profiles the largest image the model accepts and reserves 1.79 GiB of activations. With it, it reserves 0.36 GiB, and the KV cache grows from 29,184 to 41,984 tokens (+44 %).
  - **Set it to the largest image you will send.** At 2400×2400 the KV cache was 39,424 tokens, and 2,400 px pages ran fine. Bigger images than the dummy risk running out of memory.
- Send 8–16 pages at once from the client. `ocr_document()` handles one page per call, so use a thread pool:

```python
from concurrent.futures import ThreadPoolExecutor
from typhoon_ocr import ocr_document

def page(n):
    return ocr_document("doc.pdf", page_num=n, base_url="http://localhost:8101/v1", api_key="EMPTY")

with ThreadPoolExecutor(max_workers=16) as pool:
    texts = list(pool.map(page, range(1, 21)))
```

## Why each change helps

| Change | Mechanism | Measured effect |
|---|---|---:|
| 8–16 pages in flight | Decoding is ~94 % of the time and memory-bandwidth-bound: every token reads ~3.4 GB of weights. Batching shares each read across pages. | 2.2 → 6.9 pages/min |
| Stop repetition loops early | 5 of 80 pages repeat a row or phrase until `max_tokens`, which was 27 % of all time. Stop the stream once its last 2,000 characters are periodic. | 6.9 → 10.8 pages/min; p95 112.5 → 48.1 s |
| Smaller start-up memory profile | Frees 1.4 GiB for the KV cache, so 16 pages fit with fewer preemptions. | 10.9 → 12.7 pages/min (at 16 in flight) |
| n-gram speculative decoding | Proposes tokens from text already seen (table markup repeats). ~21 % acceptance still pays, because batch 8–16 is still bandwidth-bound. | 12.7 → 16.9 pages/min; single page p50 18.9 → 14.5 s |

## How accuracy was checked

- **Why not byte-identity:** batching and speculative decoding change the GPU's arithmetic order, so outputs are not byte-identical to one-at-a-time decoding. With sampling at temperature 0.1, even the default setup changes **24 of 80 pages** when re-run with another seed.
- **The bar:** every faster setup was compared with the default output, and had to stay within what that plain re-run shows.
- **Text:** normalised edit distance on pages without loops.
- **Digits:** figure-like numbers checked against the PDF's own text layer, one vote per page, with a paired bootstrap 95 % interval.
- **Eye check:** every page the checks flagged was inspected by eye. The differences were page-number tags, bold markers, re-worded image descriptions, or loop pages.

## Gotchas

1. **A naive loop detector cuts real tables.** Checking "a 20–400 character block repeated 4× in the last 2,000 characters" fired on 3 correct financial tables out of 80, because of long runs of `<td>-</td>`. Requiring the last **≥ 2,000 characters** to be periodic gave **0 false positives on 30,000 normal production pages** and still caught 91.6 % of the loops.
2. **vLLM fills omitted sampling fields from `generation_config.json`.** With this model's file, that silently adds `top_k=20`.
3. **Blackwell (sm_120) works with vLLM ≥ 0.34 and a cu130 torch build.** No degenerate output in 15 runs (see #14).

## Limits

- One GPU, one document type, 80 pages, one re-run as the noise reference.
- "No measurable change" here rules out large regressions only.
- Speeds on other GPUs scale roughly with memory bandwidth, but that was not measured.
