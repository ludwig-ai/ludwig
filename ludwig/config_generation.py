"""LLM-driven config generation: describe your ML task in English, get a Ludwig config.

Uses the model's JSON Schema as context for an LLM to generate valid Ludwig configs.
The generated config is validated with strict Pydantic validation before returning.

Usage:
    from ludwig.config_generation import generate_config

    config = generate_config(
        "I have a CSV with columns: age (number), income (number), education (text), "
        "and I want to predict whether someone will default on a loan (binary)."
    )
    # Returns a valid Ludwig config dict
"""

import json
import logging

logger = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_OPENAI_MODEL = "gpt-6.2-sol"


def get_ludwig_schema_context() -> str:
    """Get a compact JSON Schema description of Ludwig's config for LLM context."""
    try:
        from ludwig.schema.model_types.ecd import ECDModelConfig

        ECDModelConfig.model_json_schema()  # Validate schema is available
        # Extract just the key parts to fit in context window
        return json.dumps(
            {
                "description": "Ludwig declarative ML config. "
                "Specify input_features, output_features, combiner, trainer.",
                "input_feature_types": [
                    "number",
                    "category",
                    "binary",
                    "text",
                    "image",
                    "audio",
                    "sequence",
                    "set",
                    "vector",
                    "timeseries",
                    "date",
                    "h3",
                    "bag",
                ],
                "output_feature_types": ["number", "category", "binary", "text", "sequence", "set", "vector"],
                "combiner_types": [
                    "concat",
                    "transformer",
                    "ft_transformer",
                    "cross_attention",
                    "perceiver",
                    "gated_fusion",
                    "tabnet",
                    "tabtransformer",
                    "comparator",
                    "project_aggregate",
                    "sequence",
                    "sequence_concat",
                ],
                "encoder_types_number": ["passthrough", "dense", "ple", "periodic"],
                "encoder_types_category": ["dense", "sparse", "onehot", "passthrough"],
                "encoder_types_text": [
                    "auto_transformer",
                    "bert",
                    "gpt2",
                    "parallel_cnn",
                    "stacked_cnn",
                    "stacked_parallel_cnn",
                    "rnn",
                    "cnnrnn",
                    "transformer",
                ],
                "loss_balancing": [
                    "none",
                    "log_transform",
                    "uncertainty",
                    "famo",
                    "gradnorm",
                    "nash_mtl",
                    "pareto_mtl",
                ],
                "trainer_type_ecd": "trainer (epochs, batch_size, "
                "learning_rate, optimizer, early_stop, loss_balancing)",
                "trainer_type_llm": "finetune, dpo, kto, orpo, grpo, none",
                "presets": ["medium_quality", "high_quality", "best_quality"],
                "example_config": {
                    "input_features": [
                        {"name": "text_col", "type": "text", "encoder": {"type": "auto_transformer"}},
                        {"name": "num_col", "type": "number"},
                    ],
                    "output_features": [{"name": "target", "type": "category"}],
                    "combiner": {"type": "concat"},
                    "trainer": {"epochs": 50, "batch_size": 128},
                },
            },
            indent=2,
        )
    except Exception as exc:
        logger.warning("Failed to build Ludwig schema context for config generation: %s", exc)
        return "{}"


def generate_config(
    task_description: str,
    model: str = DEFAULT_ANTHROPIC_MODEL,
    api_key: str | None = None,
    validate: bool = True,
) -> dict:
    """Generate a Ludwig config from a natural language task description.

    Uses an LLM to translate the description into a valid Ludwig YAML config.
    The generated config is validated against Ludwig's Pydantic schema.

    Args:
        task_description: Natural language description of the ML task.
            Example: "I have customer data with age, income, and purchase history.
            I want to predict churn (binary) and lifetime value (number)."
        model: LLM model to use for generation. GPT model IDs select OpenAI directly.
            If the Anthropic SDK is unavailable, use the default OpenAI model.
        api_key: API key for the LLM provider. If None, reads from environment.
        validate: If True, validate the generated config against Ludwig's schema.

    Returns:
        Dict with a valid Ludwig config.

    Raises:
        ValueError if the generated config is invalid and validate=True.
    """
    schema_context = get_ludwig_schema_context()

    prompt = f"""You are a Ludwig ML framework expert. Generate a valid Ludwig YAML config for this task.

Ludwig Config Schema Context:
{schema_context}

Task Description:
{task_description}

Generate ONLY a valid JSON config (no markdown, no explanation). The config must have:
- input_features: list of dicts with name, type, and optional encoder
- output_features: list of dicts with name and type
- combiner: dict with type and parameters
- trainer: dict with epochs, batch_size, learning_rate

Choose appropriate feature types, encoders, and combiner based on the task."""

    use_openai = "gpt" in model
    anthropic = None
    if not use_openai:
        try:
            import anthropic
        except ImportError:
            pass

    messages = [{"role": "user", "content": prompt}]
    if anthropic is not None:
        client = anthropic.Anthropic(api_key=api_key)
        # Sonnet 5.5 enables thinking by default. This request uses no tools.
        thinking = {"thinking": {"type": "between_tools"}} if model == DEFAULT_ANTHROPIC_MODEL else {}
        response = client.messages.create(
            model=model,
            max_tokens=2048,
            messages=messages,
            **thinking,
        )
        config_str = "".join(block.text for block in response.content if block.type == "text")
    else:
        try:
            from openai import OpenAI
        except ImportError as exc:
            if use_openai:
                raise ImportError(
                    "The 'openai' package is required for GPT models. Install with: pip install openai"
                ) from exc
            raise ImportError(
                "Either 'anthropic' or 'openai' package is required for config generation. "
                "Install with: pip install anthropic  OR  pip install openai"
            ) from exc

        client = OpenAI(api_key=api_key)
        openai_model = model if use_openai else DEFAULT_OPENAI_MODEL
        reasoning = {"reasoning_effort": "low"} if openai_model == DEFAULT_OPENAI_MODEL else {}
        response = client.chat.completions.create(
            model=openai_model,
            messages=messages,
            max_completion_tokens=4096,
            **reasoning,
        )
        config_str = response.choices[0].message.content or ""

    # Parse JSON from response (handle markdown code blocks)
    config_str = config_str.strip()
    if config_str.startswith("```"):
        lines = config_str.split("\n")
        config_str = "\n".join(lines[1:-1])

    try:
        config = json.loads(config_str)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM returned non-JSON response (JSONDecodeError: {exc}). Raw response:\n{config_str}"
        ) from exc

    if validate:
        try:
            from ludwig.schema.model_types.base import ModelConfig

            validated = ModelConfig.from_dict(config)
            logger.info("Generated config validated successfully")
            return validated.to_dict()
        except Exception as e:
            raise ValueError(f"Generated config failed validation: {e}") from e

    return config


def cli_generate_config(sys_argv):
    """CLI entry point for config generation."""
    import argparse

    import yaml

    parser = argparse.ArgumentParser(
        description="Generate a Ludwig config from a natural language task description",
        prog="ludwig generate_config",
    )
    parser.add_argument(
        "description",
        nargs="?",
        help="Natural language description of the ML task",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_ANTHROPIC_MODEL,
        help=f"LLM model to use (default: {DEFAULT_ANTHROPIC_MODEL}; OpenAI fallback: {DEFAULT_OPENAI_MODEL})",
    )
    parser.add_argument(
        "--api_key",
        default=None,
        help="API key for the LLM provider (default: reads from ANTHROPIC_API_KEY or OPENAI_API_KEY env)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output file path. Prints to stdout if not specified.",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip config validation",
    )

    args = parser.parse_args(sys_argv)

    if not args.description:
        # Read from stdin if no description provided
        import sys

        print("Enter your ML task description (Ctrl+D when done):", file=sys.stderr)
        args.description = sys.stdin.read().strip()

    if not args.description:
        parser.error("A task description is required")

    config = generate_config(
        task_description=args.description,
        model=args.model,
        api_key=args.api_key,
        validate=not args.no_validate,
    )

    output = yaml.dump(config, default_flow_style=False, sort_keys=False)

    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        print(f"Config saved to {args.output}")
    else:
        print(output)
