"""VLLM-backed LLM serving with OpenAI-compatible API.

Provides production-grade LLM inference with:
- PagedAttention for efficient KV cache management
- Continuous batching for high throughput
- OpenAI-compatible /v1/chat/completions and /v1/completions endpoints
- Quantized inference support (AWQ, GPTQ, FP8)

Usage:
    ludwig serve_llm --model_path path/to/model --port 8000

    # Then call with OpenAI-compatible client:
    curl http://localhost:8000/v1/chat/completions -d '{
        "model": "ludwig-llm",
        "messages": [{"role": "user", "content": "Hello!"}]
    }'

Requires: pip install vllm
"""

import asyncio
import logging
import os
from typing import Annotated

from ludwig.utils.serving_limits import LimitRequestSize, MAX_BATCH_ROWS, run_bounded, WorkersBusy

logger = logging.getLogger(__name__)

# Requests that wait for the engine, or run on it. Further ones get status 503.
MAX_PENDING_GENERATIONS = 32
GENERATION_TIMEOUT = 600.0
# The engine works on one request at a time, so a long generation keeps the other clients waiting. The first limit is for
# each prompt, the second for all prompts of a request.
MAX_GENERATED_TOKENS = 16_384
MAX_REQUEST_GENERATED_TOKENS = 65_536


def create_vllm_app(
    model_path: str,
    model_name: str = "ludwig-llm",
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.9,
    quantization: str | None = None,
    tensor_parallel_size: int = 1,
    generation_timeout: float = GENERATION_TIMEOUT,
):
    """Create a FastAPI app with OpenAI-compatible LLM serving backed by vLLM.

    Args:
        model_path: Path to the Ludwig LLM model or HuggingFace model ID.
        model_name: Name to use in the OpenAI API responses.
        max_model_len: Maximum sequence length. None for auto-detect.
        gpu_memory_utilization: Fraction of GPU memory to use (0.0-1.0).
        quantization: Quantization method (awq, gptq, fp8, None).
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        generation_timeout: Seconds to wait for a generation before returning HTTP 504.

    Returns:
        FastAPI application with OpenAI-compatible endpoints.
    """
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        raise ImportError(
            "vLLM is required for LLM serving. Install with: pip install vllm\n"
            "Note: vLLM requires a GPU and CUDA toolkit."
        )

    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel as PydanticBaseModel
    from pydantic import Field

    from ludwig.globals import LUDWIG_VERSION

    # Resolve the HuggingFace model path from Ludwig model directory
    # Ludwig stores the fine-tuned model in model/model_weights/
    hf_model_path = model_path
    ludwig_weights = os.path.join(model_path, "model", "model_weights")
    if os.path.isdir(ludwig_weights):
        hf_model_path = ludwig_weights
        logger.info(f"Using Ludwig model weights from {hf_model_path}")

    # Initialize vLLM engine
    engine_kwargs = {
        "model": hf_model_path,
        "gpu_memory_utilization": gpu_memory_utilization,
        "tensor_parallel_size": tensor_parallel_size,
    }
    if max_model_len is not None:
        engine_kwargs["max_model_len"] = max_model_len
    if quantization is not None:
        engine_kwargs["quantization"] = quantization

    logger.info(f"Initializing vLLM engine with {engine_kwargs}")
    llm = LLM(**engine_kwargs)

    # Each generated token is compared with all of them.
    StopStrings = Annotated[list[Annotated[str, Field(max_length=1000)]], Field(max_length=16)]

    # Pydantic models for OpenAI-compatible API
    class ChatMessage(PydanticBaseModel):
        role: str
        content: str

    class ChatCompletionRequest(PydanticBaseModel):
        model: str = model_name
        messages: list[ChatMessage] = Field(min_length=1)
        temperature: float = 1.0
        top_p: float = 1.0
        max_tokens: int = Field(default=256, ge=1, le=MAX_GENERATED_TOKENS)
        stop: StopStrings | None = None

    class CompletionRequest(PydanticBaseModel):
        model: str = model_name
        prompt: str | Annotated[list[str], Field(min_length=1, max_length=MAX_BATCH_ROWS)]
        temperature: float = 1.0
        top_p: float = 1.0
        max_tokens: int = Field(default=256, ge=1, le=MAX_GENERATED_TOKENS)
        stop: StopStrings | None = None

    app = FastAPI(title="Ludwig LLM Server (vLLM)", version=LUDWIG_VERSION)
    app.add_middleware(LimitRequestSize)

    pending = asyncio.Semaphore(MAX_PENDING_GENERATIONS)
    # `LLM.generate` cannot run in several threads at the same time.
    engine = asyncio.Lock()

    async def generate(prompts: list[str], request: ChatCompletionRequest | CompletionRequest) -> list:
        """Generates one output for each prompt, and translates failures to HTTP errors."""
        if len(prompts) * request.max_tokens > MAX_REQUEST_GENERATED_TOKENS:
            raise HTTPException(
                status_code=413,
                detail=f"The prompts can generate more than {MAX_REQUEST_GENERATED_TOKENS} tokens together. "
                "Send fewer prompts, or lower 'max_tokens'.",
            )
        sampling_params = SamplingParams(
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
            stop=request.stop,
        )

        async def work():
            async with engine:
                return await asyncio.to_thread(llm.generate, prompts, sampling_params)

        try:
            return await run_bounded(pending, work, generation_timeout)
        except WorkersBusy as exc:
            raise HTTPException(status_code=503, detail="The server is busy.") from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="Generation timed out.") from exc

    @app.get("/")
    def health():
        return {"status": "healthy", "backend": "vllm", "model": model_name}

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "ludwig"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        # Build prompt from messages
        prompt_parts = []
        for msg in request.messages:
            if msg.role == "system":
                prompt_parts.append(f"System: {msg.content}")
            elif msg.role == "user":
                prompt_parts.append(f"User: {msg.content}")
            elif msg.role == "assistant":
                prompt_parts.append(f"Assistant: {msg.content}")
        prompt = "\n".join(prompt_parts) + "\nAssistant:"

        outputs = await generate([prompt], request)
        generated_text = outputs[0].outputs[0].text

        return {
            "id": "chatcmpl-ludwig",
            "object": "chat.completion",
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": generated_text.strip()},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(outputs[0].prompt_token_ids),
                "completion_tokens": len(outputs[0].outputs[0].token_ids),
                "total_tokens": len(outputs[0].prompt_token_ids) + len(outputs[0].outputs[0].token_ids),
            },
        }

    @app.post("/v1/completions")
    async def completions(request: CompletionRequest):
        prompts = [request.prompt] if isinstance(request.prompt, str) else request.prompt

        outputs = await generate(prompts, request)
        choices = []
        for i, output in enumerate(outputs):
            choices.append(
                {
                    "index": i,
                    "text": output.outputs[0].text,
                    "finish_reason": "stop",
                }
            )

        return {
            "id": "cmpl-ludwig",
            "object": "text_completion",
            "model": model_name,
            "choices": choices,
        }

    return app


def run_vllm_server(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    model_name: str = "ludwig-llm",
    **kwargs,
):
    """Run the vLLM-backed LLM serving application."""
    import uvicorn

    app = create_vllm_app(model_path=model_path, model_name=model_name, **kwargs)
    uvicorn.run(app, host=host, port=port)
