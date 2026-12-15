"""Default split names shared by the benchmark loaders and config layer."""

from types import MappingProxyType

BEIR_DEFAULT_SPLIT = "test"
MSMARCO_DEFAULT_SPLIT = "train"
DEFAULT_SPLIT_BY_FORMAT = MappingProxyType(
    {
        "beir": BEIR_DEFAULT_SPLIT,
        "msmarco": MSMARCO_DEFAULT_SPLIT,
    }
)
