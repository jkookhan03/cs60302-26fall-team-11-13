"""Pinned model identities and the shared W/KV experimental geometry."""

from dataclasses import asdict, dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    revision: str
    model_type: str
    n_layers: int
    hidden_size: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    weight_group_size: int = 128
    model_path: str | None = None
    local_files_only: bool = False

    @property
    def kv_group_size(self):
        return self.head_dim

    @property
    def source(self):
        return self.model_path or self.model_id

    def identity(self):
        values = asdict(self)
        # Download location is transport, not the scientific model identity.
        values.pop("model_path")
        values.pop("local_files_only")
        return {**values, "kv_group_size": self.kv_group_size}

    def profiling_ranges(self, single_gpu=False):
        if single_gpu:
            return {1: range(self.n_layers)}
        return {runner + 1: range(runner * self.n_layers // 4, (runner + 1) * self.n_layers // 4)
                for runner in range(4)}

    def validate_config(self, config):
        expected = {
            "model_type": self.model_type, "num_hidden_layers": self.n_layers,
            "hidden_size": self.hidden_size, "num_attention_heads": self.attention_heads,
            "num_key_value_heads": self.kv_heads, "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size, "tie_word_embeddings": self.tie_word_embeddings,
        }
        found = {key: getattr(config, key, None) for key in expected}
        found["head_dim"] = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        expected["head_dim"] = self.head_dim
        if found != expected:
            raise ValueError(f"Loaded model geometry differs: expected {expected}, found {found}")
        return expected


QWEN = ModelSpec(
    "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323",
    "qwen2", 28, 1536, 12, 2, 128, 8960, 151936, True,
)
# Read from the existing Hugging Face snapshot/refs/main on this server, not guessed.
LLAMA = ModelSpec(
    "meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08",
    "llama", 16, 2048, 32, 8, 64, 8192, 128256, True,
)
MODELS = {"qwen25-1.5b": QWEN, "llama32-1b": LLAMA}


def model_spec(name, revision=None, model_path=None, local_files_only=False):
    from dataclasses import replace

    spec = MODELS[name]
    revision = revision or spec.revision
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Model revision must be a real 40-character Hugging Face commit SHA.")
    if model_path:
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError("--model-path must be an existing model directory.")
        if path.parent.name == "snapshots" and path.name != revision:
            raise ValueError("Local snapshot and requested revision differ.")
        model_path = str(path)
    return replace(spec, revision=revision, model_path=model_path, local_files_only=local_files_only)
