def load_model_with_overrides[M, C](
    model_cls: type[M],
    config_cls: type[C],
    model_checkpoint: str,
    config_checkpoint: str,
    config_overrides: dict | None = None,
    **model_kwargs,
) -> tuple[M, C]:
    config = config_cls.from_pretrained(config_checkpoint, **model_kwargs)

    if config_overrides:
        for key, value in config_overrides.items():
            # Convert string booleans to actual booleans
            if isinstance(value, str):
                value = str(value).lower() in {"1", "true", "yes", "y", "on"}

            if not hasattr(config, key):
                raise AttributeError(f"Config has no attribute '{key}'")
            setattr(config, key, value)

    model = model_cls.from_pretrained(model_checkpoint, config=config, ignore_mismatched_sizes=True, **model_kwargs)

    return model, config
