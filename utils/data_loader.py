import os


def resolve_num_workers(
    configured: int,
    override: int | None = None,
    platform_name: str | None = None,
) -> int:
    workers = configured if override is None else override
    if workers < 0:
        raise ValueError("DataLoader worker count cannot be negative")
    current_platform = platform_name or os.name
    if override is None and current_platform == "nt" and workers > 0:
        return 0
    return workers
