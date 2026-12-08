from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

DATA_REV = "262d4cfa1ae05d578204583414c085c88ef2cfe7"
VJEPA_REV = "204698b45b3712590f06245fbfba32d3be539812"
QWEN_REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class Config:
    output_root: str = "/kaggle/working/waypoint_imitation"
    temp_root: str = "/kaggle/temp/waypoint_imitation"
    resume_root: str = ""
    cached_data_root: str = ""
    local_parquet_root: str = ""
    allow_download: bool = True
    vjepa_weights: str = ""  # optional attached exact official checkpoint; SHA256 is enforced
    dataset: str = "wangxiangyu0814/UAV-Flow"
    dataset_revision: str = DATA_REV
    vjepa_revision: str = VJEPA_REV
    qwen_model: str = "Qwen/Qwen2.5-0.5B"
    qwen_revision: str = QWEN_REV
    device: str = "cuda:0"
    precision: str = "auto"
    feature_devices: str = "auto"
    feature_batch_size: int = 512  # per GPU; automatic OOM fallback to 256/128/64/32/16/8/4
    feature_min_batch_size: int = 4
    decode_workers: int = 4
    resolution: int = 384
    vision_dim: int = 1024
    spatial_grid: int = 2
    history: int = 4
    horizon: int = 5
    window_stride: int = 5
    expected_hz: float = 5.0
    max_dt_error_seconds: float = 0.03
    max_observed_speed_mps: float = 30.0
    max_observed_yaw_rate_deg_s: float = 360.0
    split_seed: int = 20261111
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    split_group: str = "recording_day"  # conservative proxy; NOT a verified scene ID
    epochs: int = 20
    seed: int = 42
    variant: str = "full"
    batch_size: int = 256
    task_min_batch_size: int = 1
    train_workers: int = 2
    accumulation: int = 1
    lr: float = 0.0001
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    adapter_rank: int = 16
    adapter_alpha: int = 16
    max_text_tokens: int = 96
    world_width: int = 512
    jepa_weight: float = 1.0
    coarse_weight: float = 0.25
    gradient_clip: float = 1.0
    gradient_checkpointing: bool = True
    session_hours: float = 10.5
    checkpoint_steps: int = 100
    persist_features: bool = True
    keep_parquet: bool = True
    max_shards: int = 0  # 0 = all; positive values are explicitly labelled development subsets
    bootstrap_samples: int = 1000

    def validate(self):
        if self.dataset != "wangxiangyu0814/UAV-Flow":
            raise ValueError("This loader verifies the REAL UAV-Flow schema; Sim needs a separate unit adapter.")
        if self.split_group not in ("recording_day", "episode"):
            raise ValueError("split_group must be recording_day or episode")
        if self.variant not in ("full", "no_jepa", "no_language", "no_vision", "no_state", "forecast_only",
                                "aux_only", "context_only", "direct_bc"):
            raise ValueError("Unknown matched ablation")
        if min(self.history, self.horizon, self.window_stride, self.batch_size,
               self.accumulation, self.feature_batch_size, self.epochs) < 1:
            raise ValueError("Counts must be positive")
        if self.spatial_grid != 2 or self.vision_dim != 1024 or self.resolution != 384:
            raise ValueError("Canonical encoder/cache: V-JEPA2.1 ViT-L/384, 2x2 pooled spatial tokens")
        if not 0 < self.train_fraction < 1 or not 0 < self.val_fraction < 1-self.train_fraction:
            raise ValueError("Invalid split fractions")
        if self.precision not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError("Unknown precision")
        if self.feature_batch_size not in (512,256,128,64,32,16,8,4):
            raise ValueError("feature_batch_size must be 512, 256, 128, 64, 32, 16, 8 or 4")
        feature_levels = (512, 256, 128, 64, 32, 16, 8, 4)
        if self.feature_min_batch_size not in feature_levels or self.feature_min_batch_size > self.feature_batch_size:
            raise ValueError("Feature batch floor must be a supported size no larger than the initial batch")
        if not 1 <= self.task_min_batch_size <= self.batch_size:
            raise ValueError("Task batch floor must be between 1 and the initial batch")
        if self.session_hours <= 0 or self.checkpoint_steps < 1 or self.adapter_rank < 1:
            raise ValueError("Invalid session/adapter setting")
        if self.max_shards < 0 or self.decode_workers < 0 or self.train_workers < 0:
            raise ValueError("Negative subset/worker setting")
        if not self.persist_features:
            raise ValueError("Resumable Kaggle preparation requires persist_features=True")
        if self.jepa_weight <= 0 or self.coarse_weight < 0 or self.lr <= 0:
            raise ValueError("Invalid objective or learning rate")
        if self.bootstrap_samples<1: raise ValueError("bootstrap_samples must be positive")
        return self

    @property
    def uses_forecast(self):
        return self.variant not in ("no_jepa", "aux_only", "direct_bc")

    @property
    def uses_latent_loss(self):
        return self.variant not in ("no_jepa", "forecast_only", "direct_bc")

    @property
    def assets_root(self):
        return str(Path(self.temp_root)/"assets")

    @property
    def run_name(self):
        return f"{self.variant}/seed_{self.seed}"

    def cache_identity(self):
        return digest({k: getattr(self, k) for k in (
            "dataset", "dataset_revision", "vjepa_revision", "resolution", "vision_dim",
            "spatial_grid", "precision", "max_shards", "expected_hz", "max_dt_error_seconds",
            "max_observed_speed_mps", "max_observed_yaw_rate_deg_s")})

    def training_identity(self):
        excluded = {"output_root", "temp_root", "resume_root", "local_parquet_root", "allow_download", "vjepa_weights",
                    "device", "feature_devices", "feature_batch_size", "decode_workers", "session_hours",
                    "checkpoint_steps", "keep_parquet", "bootstrap_samples", "cached_data_root",
                    "feature_min_batch_size", "task_min_batch_size"}
        return digest({k: v for k, v in asdict(self).items() if k not in excluded})
