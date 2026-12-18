import comfy.options
comfy.options.enable_args_parsing()

from comfy.cli_args import args
from comfy.cli_args import get_console_log_level, get_file_log_outputs

if args.list_feature_flags:
    import json
    from comfy_api.feature_flags import CLI_FEATURE_FLAG_REGISTRY
    print(json.dumps(CLI_FEATURE_FLAG_REGISTRY, indent=2))  # noqa: T201
    raise SystemExit(0)

import os
import importlib.util
import shutil
import importlib.metadata
import folder_paths
import time
from comfy.cli_args import enables_dynamic_vram
from app import governance
from app import product_tips
from app.logger import setup_logger
console_log_level = get_console_log_level(args.verbose)
file_log_outputs = get_file_log_outputs(args.verbose)
setup_logger(log_level=console_log_level, file_outputs=file_log_outputs, use_stdout=args.log_stdout)

from app.database.db import dependencies_available, get_database_url, get_db_path, init_db, lock_holder_db_path, missing_dependencies
from app.assets.event_log import error_kind
from utils.install_util import get_missing_requirements_message
from app.assets.lifecycle import cleanup_temp_filesystem
import ipaddress
import itertools
import utils.extra_config
from utils.mime_types import init_mime_types
import faulthandler
import logging
import signal
import sys
from comfy_execution.progress import get_progress_state
from comfy_execution.utils import get_executing_context
from comfy_api import feature_flags
import app.agent_host

if __name__ == "__main__":
    #NOTE: These do not do anything on core ComfyUI, they are for custom nodes.
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['DO_NOT_TRACK'] = '1'

    import cuda_malloc

    if (
        os.name == "nt"
        and args.cuda_device is None
        and args.default_device is None
        and os.environ.get("CUDA_VISIBLE_DEVICES") is None
    ):
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        logging.warning("On windows we are currently forcing single GPU mode in ComfyUI due to a Nvidia related issue, if you want to disable this use: --cuda-device all")

    if args.enable_asset_hashing and args.disable_assets:
        logging.warning("--enable-asset-hashing is ignored because the assets system is off. Start ComfyUI with --enable-assets, and without --disable-assets, to use it.")

    if args.disable_api_nodes:
        logging.warning("--disable-api-nodes is deprecated and will be removed in a future version. It currently behaves like --offline. Use --offline to keep the frontend offline, or --disable-partner-nodes to only disable partner nodes.")

faulthandler.enable(file=sys.stderr, all_threads=args.debug_hang)
if __name__ == "__main__" and args.debug_hang:
    dumping_traceback = False

    def dump_traceback_on_sigint(signum, frame):
        global dumping_traceback
        if dumping_traceback:
            raise KeyboardInterrupt
        dumping_traceback = True
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, dump_traceback_on_sigint)

import comfy_aimdo.control

if enables_dynamic_vram():
    simple_vram_headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3)
    comfy_aimdo.control.init(simple_vram_headroom=simple_vram_headroom, nvml_pressure=not args.disable_nvml_pressure)

if os.name == "nt":
    os.environ['MIMALLOC_PURGE_DELAY'] = '0'

if __name__ == "__main__":
    os.environ['TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'] = '1'
    if args.default_device is not None and args.cuda_device != "all":
        default_dev = args.default_device
        devices = list(range(32))
        devices.remove(default_dev)
        devices.insert(0, default_dev)
        devices = ','.join(map(str, devices))
        os.environ['CUDA_VISIBLE_DEVICES'] = str(devices)
        os.environ['HIP_VISIBLE_DEVICES'] = str(devices)

    if args.cuda_device == "all":
        logging.info("Set cuda devices to all")
    elif args.cuda_device is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda_device)
        os.environ['HIP_VISIBLE_DEVICES'] = str(args.cuda_device)
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.cuda_device)
        logging.info("Set cuda device to: {}".format(args.cuda_device))

    if args.oneapi_device_selector is not None:
        os.environ['ONEAPI_DEVICE_SELECTOR'] = args.oneapi_device_selector
        logging.info("Set oneapi device selector to: {}".format(args.oneapi_device_selector))

    if args.deterministic:
        if 'CUBLAS_WORKSPACE_CONFIG' not in os.environ:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ":4096:8"

    if "rocm" in cuda_malloc.get_torch_version_noimport():
        os.environ['OCL_SET_SVM_SIZE'] = '4194304'  # 4TB. Much larger than the ROCM 64GB/256GB defaults for Aimdos liberal VA use


def handle_comfyui_manager_unavailable():
    manager_req_path = os.path.join(os.path.dirname(os.path.abspath(folder_paths.__file__)), "manager_requirements.txt")
    uv_available = shutil.which("uv") is not None

    pip_cmd = f"{sys.executable} -m pip install -r {manager_req_path}"
    msg = f"\n\nTo use the `--enable-manager` feature, the `comfyui-manager` package must be installed first.\ncommand:\n\t{pip_cmd}"
    if uv_available:
        msg += f"\nor using uv:\n\tuv pip install -r {manager_req_path}"
    msg += "\n"
    logging.warning(msg)
    args.enable_manager = False


if args.enable_agent:
    logging.info("[agent-event] flag_enabled")
    app.agent_host.load()  # a failure stays reported: the agent's paths answer 503 with the reason


def apply_custom_paths():
    # extra model paths
    extra_model_paths_config_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "extra_model_paths.yaml")
    if os.path.isfile(extra_model_paths_config_path):
        utils.extra_config.load_extra_path_config(extra_model_paths_config_path)

    if args.extra_model_paths_config:
        for config_path in itertools.chain(*args.extra_model_paths_config):
            utils.extra_config.load_extra_path_config(config_path)

    # --base-directory
    if args.base_directory:
        logging.info(f"Setting base directory to: {folder_paths.base_path}")

    # --models-directory
    if args.models_directory:
        logging.info(f"Setting models directory to: {folder_paths.models_dir}")

    # --output-directory, --input-directory, --user-directory
    if args.output_directory:
        output_dir = os.path.abspath(args.output_directory)
        logging.info(f"Setting output directory to: {output_dir}")
        folder_paths.set_output_directory(output_dir)

    # These are the default folders that checkpoints, clip and vae models will be saved to when using CheckpointSave, etc.. nodes
    folder_paths.add_model_folder_path("checkpoints", os.path.join(folder_paths.get_output_directory(), "checkpoints"))
    folder_paths.add_model_folder_path("clip", os.path.join(folder_paths.get_output_directory(), "clip"))
    folder_paths.add_model_folder_path("vae", os.path.join(folder_paths.get_output_directory(), "vae"))
    folder_paths.add_model_folder_path("diffusion_models",
                                       os.path.join(folder_paths.get_output_directory(), "diffusion_models"))
    folder_paths.add_model_folder_path("loras", os.path.join(folder_paths.get_output_directory(), "loras"))

    if args.input_directory:
        input_dir = os.path.abspath(args.input_directory)
        logging.info(f"Setting input directory to: {input_dir}")
        folder_paths.set_input_directory(input_dir)

    if args.previews_directory:
        previews_dir = os.path.abspath(args.previews_directory)
        logging.info(f"Setting previews directory to: {previews_dir}")
        folder_paths.set_previews_directory(previews_dir)

    if args.user_directory:
        user_dir = os.path.abspath(args.user_directory)
        logging.info(f"Setting user directory to: {user_dir}")
        folder_paths.set_user_directory(user_dir)


def execute_prestartup_script():
    if args.disable_all_custom_nodes and len(args.whitelist_custom_nodes) == 0:
        return

    def execute_script(script_path):
        module_name = os.path.splitext(script_path)[0]
        try:
            spec = governance.pack_module_spec(module_name, script_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return True
        except Exception as e:
            logging.error(f"Failed to execute startup-script: {script_path} / {e}")
        return False

    node_paths = folder_paths.get_folder_paths("custom_nodes")
    node_prestartup_times = []
    for custom_node_path in node_paths:
        try:
            possible_modules = os.listdir(custom_node_path)
        except FileNotFoundError:
            continue

        for possible_module in possible_modules:
            module_path = os.path.join(custom_node_path, possible_module)

            if args.enable_manager:
                if comfyui_manager.should_be_disabled(module_path):
                    continue

            if os.path.isfile(module_path) or module_path.endswith(".disabled") or module_path == "__pycache__":
                continue

            refusal = governance.pack_refusal(module_path)
            if refusal is not None:
                logging.warning(refusal)
                continue

            script_path = os.path.join(module_path, "prestartup_script.py")
            if os.path.exists(script_path):
                if args.disable_all_custom_nodes and possible_module not in args.whitelist_custom_nodes:
                    logging.info(f"Prestartup Skipping {possible_module} due to disable_all_custom_nodes and whitelist_custom_nodes")
                    continue
                time_before = time.perf_counter()
                success = execute_script(script_path)
                node_prestartup_times.append((time.perf_counter() - time_before, module_path, success))
    if len(node_prestartup_times) > 0:
        logging.info("\nPrestartup times for custom nodes:")
        for n in sorted(node_prestartup_times):
            if n[2]:
                import_message = ""
            else:
                import_message = " (PRESTARTUP FAILED)"
            logging.info("{:6.1f} seconds{}: {}".format(n[0], import_message, n[1]))
        logging.info("")

governance.initialize()
apply_custom_paths()
init_mime_types()

if args.enable_manager:
    if importlib.util.find_spec("comfyui_manager"):
        import comfyui_manager

        if not comfyui_manager.__file__ or not comfyui_manager.__file__.endswith('__init__.py'):
            handle_comfyui_manager_unavailable()
    else:
        handle_comfyui_manager_unavailable()

if args.enable_manager:
    comfyui_manager.prestartup()

execute_prestartup_script()


# Main code
import asyncio
import threading
import gc

if 'torch' in sys.modules:
    logging.warning("WARNING: Potential Error in code: Torch already imported, torch should never be imported before this point.")


import comfy.utils

import execution
import server
from app.assets.manager import AssetManager, default_asset_manager  # imports torch, so not before the check above
from protocol import BinaryEventTypes
import nodes
import comfy.model_management
import torch
import comfyui_version
import app.logger
import hook_breaker_ac10a0

import comfy.memory_management
import comfy.model_patcher


def dynamic_vram_supported():
    if comfy.model_management.is_nvidia():
        return True
    if comfy.model_management.is_amd():
        if comfy.model_management.rocm_version >= (7, 14):
            return True
    return False


if args.enable_dynamic_vram or (enables_dynamic_vram() and dynamic_vram_supported()):
    if (not args.enable_dynamic_vram) and (comfy.model_management.torch_version_numeric < (2, 8)):
        logging.warning("Unsupported Pytorch detected. DynamicVRAM support requires Pytorch version 2.8 or later (2.12+ is recommended). Falling back to legacy ModelPatcher. VRAM estimates may be unreliable especially on Windows")
    else:
        try:
            aimdo_initialized = comfy_aimdo.control.init_devices((d.index, int(args.vram_headroom * 1024 ** 3)) for d in comfy.model_management.get_all_torch_devices())
        except TypeError:
            # comfy-aimdo 0.4.9 protocol.
            aimdo_initialized = comfy_aimdo.control.init_devices(d.index for d in comfy.model_management.get_all_torch_devices())

        if aimdo_initialized:
            if console_log_level == 'DEBUG':
                comfy_aimdo.control.set_log_debug()
            elif console_log_level == 'DETAIL':
                try:
                    comfy_aimdo.control.set_log_detail()
                except AttributeError:
                    comfy_aimdo.control.set_log_info()
            elif console_log_level == 'CRITICAL':
                comfy_aimdo.control.set_log_critical()
            elif console_log_level == 'ERROR':
                comfy_aimdo.control.set_log_error()
            elif console_log_level == 'WARNING':
                comfy_aimdo.control.set_log_warning()
            else: #INFO
                comfy_aimdo.control.set_log_info()

            comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
            comfy.memory_management.aimdo_enabled = True
            logging.info("DynamicVRAM support detected and enabled")
        else:
            logging.warning("No working comfy-aimdo install detected. DynamicVRAM support disabled. Falling back to legacy ModelPatcher. VRAM estimates may be unreliable especially on Windows")


def cuda_malloc_warning():
    device = comfy.model_management.get_torch_device()
    device_name = comfy.model_management.get_torch_device_name(device)
    cuda_malloc_warning = False
    if "cudaMallocAsync" in device_name:
        for b in cuda_malloc.blacklist:
            if b in device_name:
                cuda_malloc_warning = True
        if cuda_malloc_warning:
            logging.warning("\nWARNING: this card most likely does not support cuda-malloc, if you get \"CUDA error\" please run ComfyUI with: --disable-cuda-malloc\n")


def prompt_worker(q, server_instance, asset_manager):
    cache_ram = 0
    cache_ram_inactive = 0
    if not args.cache_classic and not args.cache_none and args.cache_lru <= 0:
        cache_ram = min(10.0, max(2.0, comfy.model_management.total_ram * 0.10 / 1024.0))
        cache_ram_inactive = min(128.0, comfy.model_management.total_ram / 1024.0)
        if len(args.cache_ram) > 0:
            cache_ram = args.cache_ram[0]
        if len(args.cache_ram) > 1:
            cache_ram_inactive = args.cache_ram[1]

    cache_type = execution.CacheType.RAM_PRESSURE
    if args.cache_classic:
        cache_type = execution.CacheType.CLASSIC
    elif args.cache_lru > 0:
        cache_type = execution.CacheType.LRU
    elif args.cache_none:
        cache_type = execution.CacheType.NONE

    e = execution.PromptExecutor(server_instance, cache_type=cache_type, cache_args={ "lru" : args.cache_lru, "ram" : cache_ram, "ram_inactive" : cache_ram_inactive }, asset_manager=asset_manager )
    q.interrupt_prompt = e.interrupt
    with torch.inference_mode():
        asyncio.run(prompt_worker_loop(q, server_instance, asset_manager, e))


async def prompt_worker_loop(q, server_instance, asset_manager, e):
    """Runs queued prompts as tasks on this loop. A prompt starts only while every in-flight
    prompt is blocked on async nodes; the executor arbitrates node execution between them."""
    current_time: float = 0.0
    last_gc_collect = 0
    need_gc = False
    gc_collect_interval = 10.0
    background_scan_paused = False
    running = set()
    changed = asyncio.Event()
    loop = asyncio.get_running_loop()
    q.on_change = lambda: loop.call_soon_threadsafe(changed.set)

    async def run_prompt(item, item_id):
        execution_start_time = time.perf_counter()
        prompt_id = item[1]
        server_instance.workflow_metadata[prompt_id] = item[3].get("workflow_metadata", {})

        sensitive = item[5]
        extra_data = item[3].copy()
        for k in sensitive:
            extra_data[k] = sensitive[k]

        try:
            run = await e.execute_async(item[2], prompt_id, extra_data, item[4])

            remove_sensitive = lambda prompt: prompt[:5] + prompt[6:]
            q.task_done(item_id,
                        run.history_result,
                        status=execution.PromptQueue.ExecutionStatus(
                            status_str='success' if run.success else 'error',
                            completed=run.success,
                            messages=run.status_messages), process_item=remove_sensitive)
            if q.get_tasks_remaining() == 0:
                # Nothing else is queued, so let the background scan run now rather than on the next GC tick.
                asset_manager.resume_background_scan()
            if run.client_id is not None:
                server_instance.send_sync("executing", {"node": None, "prompt_id": prompt_id}, run.client_id)
        finally:
            server_instance.workflow_metadata.pop(prompt_id)

        execution_time = time.perf_counter() - execution_start_time

        # Log Time in a more readable way after 10 minutes
        if execution_time > 600:
            execution_time = time.strftime("%H:%M:%S", time.gmtime(execution_time))
            logging.info(f"Prompt executed in {execution_time}", extra={'color': 'green'})
        else:
            logging.info("Prompt executed in {:.2f} seconds".format(execution_time), extra={'color': 'green'})

        job_hint = product_tips.get_relevant_job_hint(args, os.environ, run.success, extra_data)
        if job_hint is not None:
            logging.info(job_hint)

    while True:
        try:
            for task in [t for t in running if t.done()]:
                running.remove(task)
                need_gc = True
                task.result()

            queue_item = None
            if len(running) < args.max_concurrent_workflows:
                await e.wait_for_start()
                queue_item = q.get(timeout=0)
            if queue_item is not None:
                item, item_id = queue_item
                asset_manager.pause_background_scan()
                background_scan_paused = True
                task = asyncio.create_task(run_prompt(item, item_id))
                task.add_done_callback(lambda t: changed.set())
                running.add(task)
                # Let the run register with the executor before asking whether another may start.
                await asyncio.sleep(0)
                continue

            if running:
                # Flags, cache resets and GC touch state the in-flight prompts are using.
                await changed.wait()
                changed.clear()
                continue

            flags = q.get_flags()
            free_memory = flags.get("free_memory", False)

            if flags.get("unload_models", free_memory):
                comfy.model_management.unload_all_models()
                need_gc = True
                last_gc_collect = 0

            if free_memory:
                e.reset()
                need_gc = True
                last_gc_collect = 0

            if need_gc:
                current_time = time.perf_counter()
                if (current_time - last_gc_collect) > gc_collect_interval:
                    gc.collect()
                    comfy.model_management.soft_empty_cache()
                    last_gc_collect = current_time
                    need_gc = False
                    hook_breaker_ac10a0.restore_functions()

                    asset_manager.queue_output_scan()
                    asset_manager.resume_background_scan()
                    background_scan_paused = False

            timeout = 1000.0
            if need_gc:
                timeout = max(gc_collect_interval - (current_time - last_gc_collect), 0.0)
            try:
                await asyncio.wait_for(changed.wait(), timeout)
            except asyncio.TimeoutError:
                pass
            changed.clear()
        # BaseException is deliberate. This runs on the worker thread, so Ctrl-C lands in
        # the main thread instead, and resume only flips the seeder's pause state.
        except BaseException:
            if background_scan_paused:
                try:
                    asset_manager.resume_background_scan()
                except Exception:
                    logging.exception("Failed to resume background asset scanning after prompt worker failure")
            raise


async def run(server_instance, address='', port=8188, verbose=True, call_on_start=None):
    addresses = []
    for addr in address.split(","):
        addresses.append((addr, port))
    await asyncio.gather(
        server_instance.start_multi_address(addresses, call_on_start, verbose), server_instance.publish_loop()
    )

def hijack_progress(server_instance):
    def hook(value, total, preview_image, prompt_id=None, node_id=None):
        executing_context = get_executing_context()
        if prompt_id is None and executing_context is not None:
            prompt_id = executing_context.prompt_id
        if node_id is None and executing_context is not None:
            node_id = executing_context.node_id
        comfy.model_management.throw_exception_if_processing_interrupted()
        if prompt_id is None:
            prompt_id = server_instance.last_prompt_id
        if node_id is None:
            node_id = server_instance.last_node_id
        progress = {"value": value, "max": total, "prompt_id": prompt_id, "node": node_id}
        registry = get_progress_state()
        registry.update_progress(node_id, value, total, preview_image)

        server_instance.send_sync("progress", progress, registry.client_id)
        if preview_image is not None:
            # Only send old method if client doesn't support preview metadata
            if not feature_flags.supports_feature(
                server_instance.sockets_metadata,
                registry.client_id,
                "supports_preview_metadata",
            ):
                server_instance.send_sync(
                    BinaryEventTypes.UNENCODED_PREVIEW_IMAGE,
                    preview_image,
                    registry.client_id,
                )

    comfy.utils.set_progress_bar_global_hook(hook)


def setup_database(asset_manager):
    if not dependencies_available():
        return

    if not asset_manager.enabled:
        # Only the asset system uses the database, so leave it, and its lock, to a process that has assets on.
        warn_if_database_in_use()
        asset_manager.startup()
        return

    try:
        init_db()
        asset_manager.startup()
    except Exception as e:
        failure, message = database_failure_message(e, get_database_url())
        if failure != "unsupported_url":  # that error repeats the URL, which can carry a password
            logging.debug("Asset database startup failed", exc_info=True)
        stop_startup(failure, message)


WITHOUT_ASSETS = "Or start ComfyUI without the assets system: --disable-assets"


def stop_startup(kind, message):
    """Exit after a line a launcher can match, then the message for the user."""
    logging.error(f"ASSETS_STARTUP_FAILED: {kind}\n{message}")
    sys.exit(1)


def database_failure_message(error, db_url):
    """The kind of failure that stopped the asset database from opening, and how to fix it."""
    if not (db_url.startswith("sqlite:///") or db_url == "sqlite://"):
        return "unsupported_url", ("--database-url must start with sqlite:///, like sqlite:///path/to/comfyui.db, "
                                   f"or be left out to use the default database.\n{WITHOUT_ASSETS}")
    location = get_db_path() if db_url.startswith("sqlite:///") else db_url
    kind = error_kind(error)
    detail = getattr(error, "orig", None) or error
    if "Could not acquire lock on database" in str(error):
        failure = "in_use"
        what = f"Another ComfyUI is already using this database: '{location}'."
        fix = "Close the other ComfyUI and start this one again."
    elif kind in ("database_locked", "file_locked"):
        failure = "locked"
        what = f"The asset database '{location}' is locked by another program ({detail})."
        fix = "Close any program that has it open, such as another ComfyUI or a database viewer, and start again."
    elif "Can't locate revision" in str(error):
        failure = "newer_revision"
        what = f"The asset database '{location}' was last used by a newer version of ComfyUI ({detail})."
        fix = "Update ComfyUI, or move that file aside and start again to create a new database."
    elif isinstance(error, (FileExistsError, NotADirectoryError)):
        failure = "path_blocked"
        what = f"A file is in the way of the folder for the asset database '{location}' ({detail})."
        fix = "Move that file, or choose another folder."
    elif kind in ("read_only", "unable_to_open") or isinstance(error, OSError):
        failure = "not_writable"
        what = f"ComfyUI can't create, open or write the asset database '{location}' ({detail})."
        fix = ("Make sure its folder is a writable directory, the database path is a writable file (or doesn't exist yet), "
               "and no other program has it open.")
    elif kind == "database_corrupt":
        failure = "corrupt"
        what = f"The asset database '{location}' is corrupt ({detail})."
        fix = ("Move that file aside, or delete it, and start again: ComfyUI creates a new database "
               "and rebuilds the asset catalog by rescanning your files.")
    else:
        failure = "other"
        what = f"Could not open or upgrade the asset database '{location}': {detail}"
        fix = ("If the database is damaged, move that file aside and start again: ComfyUI creates a new "
               "database and rebuilds the asset catalog by rescanning your files. Run with --verbose DEBUG for the full error.")
    lines = [what, fix]
    if failure in ("in_use", "locked") and args.database_url is None:
        lines.append("Or give this ComfyUI its own database: --database-url sqlite:///path/to/another.db")
    return failure, "\n".join(lines + [WITHOUT_ASSETS])


def warn_if_database_in_use():
    db_path = lock_holder_db_path()
    if db_path is None:
        return
    app.logger.log_startup_warning(
        f"""
________________________________________________________________________
WARNING WARNING WARNING WARNING WARNING

Another ComfyUI is already using this install's asset database:
  {db_path}
This ComfyUI doesn't have the assets system on, so it doesn't use that database and will start anyway.
________________________________________________________________________
""".strip()
    )


def legacy_manager_pack_will_load():
    """Check whether a legacy ComfyUI-Manager pack will load as a custom node."""
    # comfyui_manager.should_be_disabled() only blocks the legacy pack when its
    # folder name contains "comfyui-manager". The same pack under another name
    # still loads and registers the manager's unauthenticated routes.
    for node_path in folder_paths.get_folder_paths("custom_nodes"):
        for name in os.listdir(node_path):
            if "comfyui-manager" in name.lower() or name.endswith(".disabled"):
                continue
            if args.disable_all_custom_nodes and name not in args.whitelist_custom_nodes:
                continue
            if os.path.isfile(os.path.join(node_path, name, "glob", "manager_server.py")):
                return True
    return False


def warn_if_manager_exposed():
    """Warn when the unauthenticated manager API is reachable from other machines."""
    if not args.enable_manager:
        return
    if args.disable_manager_ui and not legacy_manager_pack_will_load():
        return
    for address in args.listen.split(","):
        address = address.strip()
        if address.lower() == "localhost":
            continue
        try:
            if ipaddress.ip_address(address).is_loopback:
                continue
        except ValueError:
            pass
        app.logger.log_startup_warning(
            f"""
________________________________________________________________________
WARNING WARNING WARNING WARNING WARNING

ComfyUI-Manager is enabled while listening on {args.listen}, which is not a loopback address.
The manager has no authentication: anyone who can reach this address can install custom nodes, change manager settings and restart ComfyUI.
Only expose it on a network you trust, or restart with --listen 127.0.0.1.
________________________________________________________________________
""".strip()
        )
        return


def start_comfyui(asyncio_loop=None):
    """
    Starts the ComfyUI server using the provided asyncio event loop or creates a new one.
    Returns the event loop, server instance, and a function to start the server asynchronously.
    """
    if args.temp_directory:
        temp_dir = os.path.join(os.path.abspath(args.temp_directory), "temp")
        logging.info(f"Setting temp directory to: {temp_dir}")
        folder_paths.set_temp_directory(temp_dir)

    if not args.disable_assets and not dependencies_available():
        missing = ", ".join(missing_dependencies()) or "run with --verbose DEBUG to see the import error"
        stop_startup("missing_packages", f"The assets system needs packages that could not be imported: {missing}.\n"
                                         f"{get_missing_requirements_message()}\n{WITHOUT_ASSETS}")
    asset_manager: AssetManager = default_asset_manager()
    feature_flags.set_server_feature("assets", asset_manager.enabled)
    if not asset_manager.enabled:
        cleanup_temp_filesystem()

    if not asyncio_loop:
        asyncio_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(asyncio_loop)
    prompt_server = server.PromptServer(asyncio_loop, asset_manager)

    if args.enable_manager:
        warn_if_manager_exposed()
        if not args.disable_manager_ui:
            comfyui_manager.start()

    hook_breaker_ac10a0.save_functions()
    asyncio_loop.run_until_complete(nodes.init_extra_nodes(
        init_custom_nodes=(not args.disable_all_custom_nodes) or len(args.whitelist_custom_nodes) > 0,
        init_api_nodes=not args.disable_partner_nodes
    ))
    disabled_nodes = governance.load_disabled_nodes(args.disabled_nodes_config) if args.disabled_nodes_config else set()
    governance.apply_disabled_nodes(disabled_nodes)

    # Re-apply Comfy's cuDNN benchmark policy after custom-node imports. Benchmark
    # mode can request near-card-sized autotune workspaces, and some custom nodes set it at import time.
    comfy.model_management.set_cudnn_benchmark()

    hook_breaker_ac10a0.restore_functions()

    cuda_malloc_warning()
    setup_database(asset_manager)

    prompt_server.add_routes()
    hijack_progress(prompt_server)

    threading.Thread(target=prompt_worker, daemon=True, args=(prompt_server.prompt_queue, prompt_server, asset_manager)).start()

    if args.quick_test_for_ci:
        exit(0)

    os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
    call_on_start = None
    if args.auto_launch:
        def startup_server(scheme, address, port):
            import webbrowser
            if os.name == 'nt' and address == '0.0.0.0':
                address = '127.0.0.1'
            if ':' in address:
                address = "[{}]".format(address)
            webbrowser.open(f"{scheme}://{address}:{port}")
        call_on_start = startup_server

    if args.enable_agent:
        open_browser = call_on_start

        def start_agent(scheme, address, port):
            if open_browser is not None:
                open_browser(scheme, address, port)
            app.agent_host.start(prompt_server, scheme, address, port)
        call_on_start = start_agent

    async def start_all():
        await prompt_server.setup()
        await run(prompt_server, address=args.listen, port=args.port, verbose=not args.dont_print_server, call_on_start=call_on_start)

    # Returning these so that other code can integrate with the ComfyUI loop and server
    return asyncio_loop, prompt_server, start_all


if __name__ == "__main__":
    # Running directly, just start ComfyUI.
    logging.info("Python version: {}".format(sys.version))
    logging.info("ComfyUI version: {}".format(comfyui_version.__version__))
    for package in ("comfy-aimdo", "comfy-kitchen"):
        try:
            logging.info("{} version: {}".format(package, importlib.metadata.version(package)))
        except:
            pass

    if sys.version_info.major == 3 and sys.version_info.minor < 10:
        logging.warning("WARNING: You are using a python version older than 3.10, please upgrade to a newer one. 3.12 and above is recommended.")
    if sys.version_info.major == 3 and sys.version_info.minor == 10:
        logging.warning("WARNING: Python 3.10 will be EOL on October 31 2026, please consider upgrading to a newer version.")

    if args.disable_dynamic_vram:
        logging.warning(
            "Dynamic vram disabled with argument. If you have any issues with "
            "dynamic vram enabled please give us a detailed reports as this "
            "argument will be removed soon. If you use gguf we recommend keeping "
            "dynamic vram enabled and using native ComfyUI model formats instead. "
            "ComfyUI native formats like fp8, int8 and w4a8 will be faster even if they are larger than your memory."
        )
    event_loop, prompt_server, start_all_func = start_comfyui()
    try:
        x = start_all_func()
        if product_tips.tips_enabled(args, os.environ):
            logging.info(product_tips.COMFY_API_STARTUP_TIP)
        comfy.model_management.cuda_version_warning()
        app.logger.print_startup_warnings()
        event_loop.run_until_complete(x)
    except KeyboardInterrupt:
        logging.info("\nStopped server")
    finally:
        app.agent_host.stop()
        prompt_server.asset_manager.shutdown()
