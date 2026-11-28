# Text-only language models on the Cantonese G2P benchmark

The benchmark scores one marked character per row. Both adapters receive the complete, unmarked text and return one entry per input Unicode code point. Gold readings, query positions, part-of-speech tags, lexicons and blacklists are absent from the model inputs. All 2,128 targets were scored against the reference revision `4a1e3724b9a46c1e19f5ef6323bda9fbe18cf744`. Input coverage was 20,347 character positions in each run.

Each cell shows correct targets / total, accuracy and phoneme error rate (PER). Lower PER is better.

| Corpus | Codex (timed) | Codex (repeat) | CantoneseLLMChat 7B |
| --- | --- | --- | --- |
| all | 1856/2128 · 87.22% / 3.92% | 1856/2128 · 87.22% / 3.98% | 542/2128 · 25.47% / 47.38% |
| wordshk | 1294/1528 · 84.69% / 4.76% | 1294/1528 · 84.69% / 4.83% | 432/1528 · 28.27% / 41.21% |
| colloquial | 467/500 · 93.40% / 1.85% | 468/500 · 93.60% / 1.85% | 79/500 · 15.80% / 66.45% |
| classical | 95/100 · 95.00% / 1.50% | 94/100 · 94.00% / 1.75% | 31/100 · 31.00% / 46.25% |

The two Codex runs chose the same spelling on 2,037 of 2,128 target characters (95.72%). The timed run alone answered 38 targets correctly and the independent repeat alone answered 38 correctly. One complete run was designated as the timed result before its score was available. No outputs from the runs were combined. All three input sets are public, so training overlap is unknown.

## Systems and timing

- **Codex CLI** used `gpt-6.2-astra` at high reasoning effort with CLI 0.171.0. Each request contained up to 28 input texts or 320 code points, with one oversized text kept intact. It ran eight CLI subprocesses in parallel from empty temporary directories with user configuration ignored, tools disabled and structured JSON output. Each request had to return one token per code point. Only a failed alignment could trigger up to two fresh requests for the offending row. Unparseable syllables count as abstentions. This open-source adapter uses hosted inference and requires the named model to be available on the user's subscription. A hosted alias and decoding can change.
- **CantoneseLLMChat-v1.0-7B** used a public 4-bit MLX conversion (affine group size 64) of the benchmark organization's Cantonese chat model. Greedy decoding follows a token trie constructed from the Jyutping spelling inventory and six tones. The trie has no mapping between a Chinese character and a pronunciation. The model selects a syllable for every Unicode Han ideograph in text order. Other positions receive null. Closed-set spelling constraints guarantee the output format and still permit phonologically implausible guesses. The model card describes continued pretraining on Cantonese websites and news, followed by instruction tuning. [Original checkpoint](https://huggingface.co/hon9kon9ize/CantoneseLLMChat-v1.0-7B/tree/3f9e52bbe3be5c8e911bed4a6c627567d4beb30d) · [4-bit conversion](https://huggingface.co/hyperkit/CantoneseLLMChat-v1.0-7B-mlx/tree/25d535335959de41ac2f752725f1270dbba5614a) · [Linguistic Society of Hong Kong scheme](https://lshk.org/jyutping-scheme/)

The uninterrupted Codex run took **572.51 s** from calling the model to obtaining all aligned outputs, including subscription checks, 98 CLI requests, network waits and any alignment retries. The earlier independent collection spanned **665.54 s** from its first launch to the final accepted response, including process restarts and pauses. That interval is unsuitable for a throughput comparison.

The local MLX run took **647.08 s** for inference after **1.93 s** of initialization on an Apple M1 Max with 64 GB unified memory (macOS 26.6.2, Python 3.13.2, mlx 0.32.4, mlx-lm 0.32.2). Results were frozen before scoring. The timed runs overlapped on the same client machine. One uses a hosted model and the other the local GPU, so their wall times measure different execution paths.

## Run inference

The standard `python run.py` still selects its three original baselines. The two optional adapters import only their own dependencies.

```sh
python -m pip install matplotlib

# Requires an existing ChatGPT login in Codex CLI and access to this model.
YUE_G2P_CODEX_WORKERS=8 python run.py --model CodexJyutpingModel

# Apple Silicon. Point YUE_G2P_MLX_MODEL to the downloaded directory.
python -m pip install "mlx==0.32.4" "mlx-lm==0.32.2"
hf download hyperkit/CantoneseLLMChat-v1.0-7B-mlx --revision 25d535335959de41ac2f752725f1270dbba5614a --local-dir ./cantonese-7b-mlx
YUE_G2P_MLX_MODEL=./cantonese-7b-mlx HF_HUB_OFFLINE=1 python run.py --model MLXCantoneseJyutpingModel
```

## Replay the archived predictions

These commands require only Python and this checkout. The first line of each JSONL file records the model, a hash of the ordered unmarked inputs and hashes of the six scored source files. Each remaining line is an ordered array of readings or nulls for one corpus row. The replay script verifies those hashes and every output length, then calls the repository's own `calculate_accuracy` on each split and the pooled data.

```sh
python results/replay.py results/codex-timed.jsonl
python results/replay.py results/codex-repeat.jsonl
python results/replay.py results/cantonese-mlx.jsonl
```
