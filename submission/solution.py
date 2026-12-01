from robust_core import predict


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    return [bool(p) for p in predict(model_id, reasoning_effort, problems)]
