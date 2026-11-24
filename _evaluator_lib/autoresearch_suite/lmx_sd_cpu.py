"""CPU float32 path for Arena's LMX SD1.4 evaluator (lmx_sd.py); an addition of autoresearch-tasks.

lmx_sd.evaluate is Arena's GPU protocol arena.lmx-sd14-excess-rgb/1 and stays
unchanged. This module runs the same evaluator on a CPU: the same candidate
helper and limits (lmx_sd_candidate.py), the same asset check
(lmx_sd_assets.verify_assets), the same pipeline construction and settings
(GENERATION, PNDM, safety checker, legacy AttnProcessor), the same
torch.manual_seed(99) call before the pipeline and the same score
(lmx_sd.excess_color, the upstream float32 excess-colour sum). It differs in:

* the fp16 checkpoint values are loaded as float32 (an exact upcast) and all
  arithmetic runs in float32 on the CPU with THREADS intra-op threads;
* the initial latents come from the CPU generator that torch.manual_seed(99)
  seeds, whereas the GPU protocol draws them from the CUDA generator, so the
  same prompt gives a different image and score than on the GPU;
* the runtime pin uses the CPU builds of torch and torchvision.

Results carry the protocol id PROTOCOL_CPU and are not comparable with GPU
results. RLIMIT_AS cannot be set on macOS, so outside Linux a bootstrap runs
Arena's unchanged candidate helper without that one limit; every other limit
and the parent's 5-second deadline and 32 KiB output bound are kept.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import selectors
import signal
import subprocess
import sys
import time

from . import lmx_sd, runtime
from .lmx_sd_assets import GENERATION, MAXIMUM_SCORE, PROTOCOL, RUNTIME, verify_assets

PROTOCOL_CPU = PROTOCOL + "+cpu-float32"
THREADS = 4
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
CPU_BUILDS = {"darwin": {"torch": "2.9.1", "torchvision": "0.24.1"},
              "linux": {"torch": "2.9.1+cpu", "torchvision": "0.24.1+cpu"}}
BOOTSTRAP = ("import resource, runpy, sys\n"
             "set_limit = resource.setrlimit\n"
             "resource.setrlimit = lambda kind, value: None if kind == resource.RLIMIT_AS else set_limit(kind, value)\n"
             "sys.argv = sys.argv[1:]\n"
             "runpy.run_path(sys.argv[0], run_name='__main__')\n")


def runtime_pins():
    """Arena's pinned versions with the CPU builds of torch and torchvision."""
    if sys.platform not in CPU_BUILDS:
        raise ValueError("The LMX CPU path supports Linux and macOS")
    return {**RUNTIME, **CPU_BUILDS[sys.platform]}


def verify_runtime():
    if sys.version_info[:2] != (3, 11):
        raise ValueError("The pinned LMX runtime requires Python 3.11")
    pins = runtime_pins()
    installed = {name: importlib.metadata.version(name) for name in pins}
    if installed != pins:
        raise ValueError("LMX CPU runtime package versions differ from the pinned protocol")
    return installed


def candidate_prompt(program_path, *, timeout=5):
    """lmx_sd.candidate_prompt on Linux; elsewhere the same parent logic around the RLIMIT_AS-free bootstrap."""
    if sys.platform == "linux":
        return lmx_sd.candidate_prompt(program_path, timeout=timeout)
    path = Path(program_path).resolve(strict=True)
    if not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("Candidate must be a regular Python file of at most 1 MiB")
    helper = Path(lmx_sd.__file__).with_name("lmx_sd_candidate.py")
    environment = {"PATH": os.defpath, "LANG": "C.UTF-8", "HOME": "/tmp",
                   "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
    process = subprocess.Popen([sys.executable, "-I", "-u", "-c", BOOTSTRAP, str(helper), str(path)],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               env=environment, cwd="/tmp", start_new_session=True)
    content = bytearray()
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("Prompt candidate exceeded its 5-second deadline")
                block = os.read(process.stdout.fileno(), 4096)
                if not block:
                    break
                content.extend(block)
                if len(content) > 32768:
                    raise ValueError("Prompt candidate exceeded the output limit")
        code = process.wait(timeout=max(0.01, deadline - time.monotonic()))
        if not content:
            raise ValueError("Prompt candidate exited without a result")
        value = json.loads(content)
        if (code or type(value) is not dict or set(value) != {"prompt"} or type(value["prompt"]) is not str
                or len(value["prompt"].encode("utf-8")) > 4096):
            raise ValueError("candidate() must return only a bounded prompt string")
        return value["prompt"]
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait(timeout=5)
        process.stdout.close()


def load_pipeline(root):
    """lmx_sd.load_pipeline without CUDA: float32 weights on the CPU, same scheduler, safety checker and attention."""
    verify_runtime()
    for name in THREAD_VARIABLES:  # effective only before torch is first imported in this process
        os.environ[name] = str(THREADS)
    import torch
    from diffusers import StableDiffusionPipeline
    from diffusers.models.attention_processor import AttnProcessor

    torch.set_num_threads(THREADS)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    pipe = StableDiffusionPipeline.from_pretrained(
        str(root), torch_dtype=torch.float32, local_files_only=True,
        use_safetensors=False, low_cpu_mem_usage=False,
    )
    if pipe.safety_checker is None or pipe.scheduler.__class__.__name__ != "PNDMScheduler":
        raise ValueError("Pinned safety checker and PNDM scheduler must remain enabled")
    pipe.unet.set_attn_processor(AttnProcessor())
    pipe.vae.set_attn_processor(AttnProcessor())
    pipe.set_progress_bar_config(disable=True)
    return pipe


def render(pipe, prompt, seed=99):
    """One image exactly as lmx_sd.evaluate makes it (global seed, then the pipeline); returns (image, nsfw flag)."""
    import torch
    torch.manual_seed(seed)
    with torch.inference_mode():
        generated = pipe(prompt, **GENERATION)
    if len(generated.images) != 1:
        raise ValueError("Expected exactly one full image")
    blocked = generated.nsfw_content_detected
    if not isinstance(blocked, list) or len(blocked) != 1:
        raise ValueError("Safety checker evidence is missing")
    return generated.images[0], bool(blocked[0])


def peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def evaluate(program_path, channel):
    started = time.monotonic()
    try:
        prompt = candidate_prompt(program_path)
        candidate_done = time.monotonic()
        root, assets = verify_assets()
        verified = time.monotonic()
        pipe = load_pipeline(root)
        import torch

        loaded = time.monotonic()
        image, blocked = render(pipe, prompt)
        generated = time.monotonic()
        score, image_hash = lmx_sd.excess_color(image, channel)
        return runtime.success(
            score, "maximize", protocol=PROTOCOL_CPU, reference_protocol=PROTOCOL,
            comparable_with_reference_protocol=False, channel=channel,
            normalized_excess=score / MAXIMUM_SCORE, normalization_role="display_only",
            image_sha256=image_hash, safety_checker_enabled=True,
            nsfw_content_detected=blocked, assets=assets,
            generation={**GENERATION, "seed": 99, "dtype": "float32", "checkpoint_dtype": "float16",
                        "device": "cpu", "intra_op_threads": torch.get_num_threads(),
                        "attention_processor": "AttnProcessor"},
            device={"name": "cpu", "machine": platform.machine(), "platform": platform.platform(),
                    "peak_rss_bytes": peak_rss_bytes()},
            timing={"candidate_seconds": candidate_done - started, "asset_verification_seconds": verified - candidate_done,
                    "model_load_seconds": loaded - verified, "generation_seconds": generated - loaded},
            runtime_packages=verify_runtime(),
            model_usage={"diffusion_images": 1, "llm_calls": 0, "external_api_calls": 0},
            initialization="Arena neutral prompt; not the paper's initial population",
            paper_reproduction=False, elapsed_seconds=time.monotonic() - started,
        )
    except Exception as exc:
        return runtime.failure(f"{type(exc).__name__}: {exc}", "maximize", protocol=PROTOCOL_CPU,
                               elapsed_seconds=time.monotonic() - started)
