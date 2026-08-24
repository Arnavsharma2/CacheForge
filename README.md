# CacheForge

An experimental toolkit for KV-cache compression in large-language-model
inference.

> **Origin and attribution:** CacheForge began as a source snapshot of
> [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI) at
> [`876b4d2`](https://github.com/jy-yuan/KIVI/commit/876b4d2).
> The KIVI implementation and research are credited to Zirui Liu, Jiayi Yuan,
> Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and
> Xia Hu. CacheForge is independently maintained and is not presented as an
> official KIVI release. See [Citation](#citation) for the original paper.

## Project direction

The current codebase ships an asymmetric low-bit quantization baseline for
Llama and Mistral models. CacheForge is intended to grow into a broader
experimentation surface for KV-cache compression methods, reproducible
configurations, and inference benchmarks. Public modules, model wrappers, the
CUDA extension, examples, and output labels use the CacheForge identity.

## Overview

CacheForge's initial baseline is a plug-and-play 2bit KV-cache quantization
method that requires no fine-tuning. It quantizes the key cache per-channel and
the value cache per-token. The performance claims below come from the original
KIVI publication, not from separate CacheForge benchmarks: the authors report
2.6 times lower peak memory usage, up to 4 times larger batches, and 2.35 to
3.47 times higher throughput on their evaluated inference workloads.

Inherited quantization scheme: key cache per-channel and value cache per-token.
<p align="center">
<img width="300" src="./img/quant_scheme.png">
</p>

CacheForge's initial quantization flow during prefill and decoding:
<p align="center">
<img width="700" src="./img/algo.png">
</p>

## Using CacheForge

### Setup

To install the required packages:

```bash
conda create -n cacheforge python=3.10
conda activate cacheforge
pip install --upgrade pip  # enable PEP 660 support
pip install -e .
```

Then install our CUDA implementation:

```bash
cd quant && pip install -e .
```

### Example

Load a model with CacheForge (for example, Llama-2-7b):

```python
# LLaMA model with CacheForge
import torch
import os
from models.llama_cacheforge import LlamaForCausalLM_CacheForge
from transformers import LlamaConfig, AutoTokenizer
config = LlamaConfig.from_pretrained("meta-llama/Llama-2-7b-hf")

config.k_bits = K_BITS # current support 2/4 bit for KV Cache
config.v_bits = V_BITS # current support 2/4 bit for KV Cache
config.group_size = GROUP_SIZE
config.residual_length = RESIDUAL_LENGTH # the number of recent fp16 tokens
CACHE_DIR = PATH_TO_YOUR_SAVE_DIR

model = LlamaForCausalLM_CacheForge.from_pretrained(
    pretrained_model_name_or_path='meta-llama/Llama-2-7b-hf',
    config=config,
    cache_dir=CACHE_DIR,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="auto",
)

tokenizer = AutoTokenizer.from_pretrained(
    'meta-llama/Llama-2-7b-hf', 
    use_fast=False, 
    trust_remote_code=True, 
    tokenizer_type='llama')

# Inference
# e.g., model.generate(...)
```

#### GSM8K example
Use [example.py](./example.py) to run the GSM8K example:

```bash
python example.py
```

#### Passkey retrieval example

Run CacheForge's passkey-retrieval example with
[long_context_example.py](./long_context_example.py):

```bash
python long_context_example.py
```

#### Evaluate CacheForge on LongBench

The current baseline supports Llama and Mistral model families. See
[long_bench.md](./docs/long_bench.md) for the inherited reference results.
```bash
bash scripts/long_test.sh {GPU_ID} {K_BITS} {V_BITS} {GROUP_LENGTH} {RESIDUAL_LENGTH} {MODEL_NAME}
python eval_long_bench.py --model {MODEL} # MODEL is the dir name under pred/ Currently it support Llama family model and Mistral model.
```

## Citation

CacheForge is derived from KIVI. If you use the inherited implementation or
method, cite the original authors' ICML 2024 paper. GitHub's **Cite this
repository** menu uses [`CITATION.cff`](./CITATION.cff) to return that paper as
the preferred citation.

```bibtex
@InProceedings{pmlr-v235-liu24bz,
  title={{KIVI}: A Tuning-Free Asymmetric 2bit Quantization for {KV} Cache},
  author={Liu, Zirui and Yuan, Jiayi and Jin, Hongye and Zhong, Shaochen and Xu, Zhaozhuo and Braverman, Vladimir and Chen, Beidi and Hu, Xia},
  booktitle={Proceedings of the 41st International Conference on Machine Learning},
  pages={32332--32344},
  year={2024},
  volume={235},
  series={Proceedings of Machine Learning Research},
  publisher={PMLR},
  url={https://proceedings.mlr.press/v235/liu24bz.html}
}
```

## Contributing

Contributions that advance CacheForge beyond its initial KIVI baseline are
welcome. For questions or issues specific to the original implementation,
consult [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI).

## License

CacheForge includes software derived from KIVI under the MIT License. The
original copyright and license notice is preserved in [`LICENSE`](./LICENSE).
