"""Central configuration for the extended AgentCoder benchmark runner."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    value = _env(name, str(default))
    try:
        return int(value)
    except ValueError:
        return default


def _first_non_empty(*names: str, default: str = "") -> str:
    for name in names:
        value = _env(name, "")
        if value:
            return value
    return default


def _default_provider() -> str:
    return _first_non_empty("LLM_PROVIDER", "MODEL_PROVIDER", default="kilo")


def _default_base_url() -> str:
    prov = _default_provider().lower()
    if prov == "groq":
        return _first_non_empty("GROQ_BASE_URL", "OPENAI_BASE_URL", default="https://api.groq.com/openai/v1")
    if prov == "gemini":
        return _first_non_empty("GEMINI_BASE_URL", "OPENAI_BASE_URL", default="https://generativelanguage.googleapis.com/v1beta/openai/")
    return _first_non_empty("OPENAI_BASE_URL", "KILO_BASE_URL", default="https://api.kilo.ai/api/gateway")


def _default_api_key() -> str:
    prov = _default_provider().lower()
    if prov == "groq":
        return _first_non_empty("GROQ_API_KEY", "OPENAI_API_KEY", "KILO_API_KEY", default="")
    if prov == "gemini":
        return _first_non_empty("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "KILO_API_KEY", default="")
    return _first_non_empty("OPENAI_API_KEY", "KILO_API_KEY", default="")


@dataclass(frozen=True)
class AppConfig:
    provider: str = _default_provider()
    kilo_base_url: str = _default_base_url()
    kilo_api_key: str = _default_api_key()
    kilo_model: str = _first_non_empty("GROQ_MODEL", "OPENAI_MODEL", "KILO_MODEL", default="liquid/lfm-2.5-2.6b:free") if _default_provider().lower() == "groq" else (_first_non_empty("GEMINI_MODEL", "OPENAI_MODEL", "KILO_MODEL", default="gemini-2.5-flash") if _default_provider().lower() == "gemini" else _first_non_empty("OPENAI_MODEL", "KILO_MODEL", default="liquid/lfm-2.5-2.6b:free"))

    model: str = _first_non_empty("MODEL", "GROQ_MODEL", "OPENAI_MODEL", "KILO_MODEL", default="liquid/lfm-2.5-2.6b:free") if _default_provider().lower() == "groq" else (_first_non_empty("MODEL", "GEMINI_MODEL", "OPENAI_MODEL", "KILO_MODEL", default="gemini-2.5-flash") if _default_provider().lower() == "gemini" else _first_non_empty("MODEL", "OPENAI_MODEL", "KILO_MODEL", default="liquid/lfm-2.5-2.6b:free"))
    code_generation_model: str = _env("CODE_GENERATION_MODEL", "")
    formal_spec_model: str = _env("FORMAL_SPEC_MODEL", "")
    unit_test_model: str = _env("UNIT_TEST_MODEL", "")
    property_test_model: str = _env("PROPERTY_TEST_MODEL", "")


    max_iterations: int = _env_int("MAX_ITERATIONS", 1)
    test_timeout_seconds: int = _env_int("TEST_TIMEOUT_SECONDS", 10)
    refinement_max_rounds: int = _env_int("REFINEMENT_MAX_ROUNDS", 3)
    refinement_best_of_n: int = _env_int("REFINEMENT_BEST_OF_N", 3)
    enable_negation_probing: bool = _env("ENABLE_NEGATION_PROBING", "true").lower() in {"1", "true", "yes"}
    enable_semantic_memory: bool = _env("ENABLE_SEMANTIC_MEMORY", "true").lower() in {"1", "true", "yes"}

    request_timeout_seconds: float = float(_env("OPENAI_REQUEST_TIMEOUT", "45.0"))
    output_dir: Path = Path(_env("OUTPUT_DIR", "runs"))

    dataset_name: str = _env("DATASET_NAME", "mbpp")
    dataset_split: str = _env("DATASET_SPLIT", "test")
    dataset_level: int = _env_int("DATASET_LEVEL", 1)
    dataset_lib: str = _env("DATASET_LIB", "")
    dataset_local_path: str = _env("DATASET_LOCAL_PATH", "")
    property_strategy: str = _env("PROPERTY_STRATEGY", "hypothesis")
    generation_retries: int = _env_int("GENERATION_RETRIES", 3)
    formal_spec_retries: int = _env_int("FORMAL_SPEC_RETRIES", 3)
    test_generation_retries: int = _env_int("TEST_GENERATION_RETRIES", 3)
    artifact_root_name: str = _env("ARTIFACT_ROOT_NAME", "mbpp")


    def resolve_model(self, stage: str) -> str:
        specific = {
            "code_generation": self.code_generation_model,
            "formal_spec": self.formal_spec_model,
            "unit_test": self.unit_test_model,
            "property_test": self.property_test_model,
        }.get(stage, "")
        if specific:
            return specific
        if self.model:
            return self.model
        if self.kilo_model:
            return self.kilo_model
        raise ValueError(
            "No model configured. Set KILO_MODEL or the stage-specific model env vars, e.g. CODE_GENERATION_MODEL."
        )


CONFIG = AppConfig()
