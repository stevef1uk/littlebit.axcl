import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runtime/qwen05b_m32_m41_optimized.py"
SPEC = importlib.util.spec_from_file_location("m41_chain_source", SOURCE)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Unable to load {SOURCE}")
_source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(_source)

LAYERS = _source.LAYERS
HIDDEN = _source.HIDDEN
KV_DIM = _source.KV_DIM
KV_LEN = _source.KV_LEN
PREFILL = _source.PREFILL
VOCAB = _source.VOCAB
BF16 = _source.BF16
PROVIDERS = _source.PROVIDERS
MODEL = _source.MODEL
AutoTokenizer = _source.AutoTokenizer
_axclrt = _source._axclrt
system_metrics = _source.system_metrics


class Qwen7B(_source.Qwen7B):
    def __init__(self):
        super().__init__(chain_hidden=True, shared_io=False)
