"""Command line interface. Inspection and planning read saved data without starting PyTorch."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

from ._version import __version__
from .artifacts import FORMATS, inspect_model_file, list_formats, select_metadata
from .file_viewer import capture_report_html, report_html, viewer_server, workspace_docs, write_html
from .store import default_store, header, import_capture_file, import_report, inspect_capture, list_captures, load_capture, save_capture


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="model-plan", description="Inspect model files and measured captures.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--store", type=Path, default=default_store(), help="Capture directory (default: MODEL_PLAN_STORE or .model-plan/captures)")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="Explicitly run one CPU forward pass and capture loss gradients")
    capture.add_argument("--seed", type=int, default=7)
    capture.add_argument("--checkpoint", help="Compatible U-Net state_dict file; otherwise use seeded random initialization")
    capture.add_argument("--inputs", help="Saved input tensor; supply together with --targets")
    capture.add_argument("--targets", help="Saved segmentation target tensor")
    commands.add_parser("list", help="List saved captures without importing PyTorch")
    restore = commands.add_parser("import-report", help="Register the saved evidence in a portable HTML report, without executing it")
    source = restore.add_mutually_exclusive_group(required=True)
    source.add_argument("report", nargs="?", type=Path)
    source.add_argument("--bundled", action="store_true", help="Register the installed U-Net example")
    restore.add_argument("--with-replay", action="store_true", help="Include the saved paired ablation with --bundled")
    raw = commands.add_parser("import-capture", help="Register a runtime capture JSON from an instrumented framework")
    raw.add_argument("file", type=Path)
    inspect = commands.add_parser("inspect", help="Read the graph or one layer")
    inspect.add_argument("digest")
    inspect.add_argument("--layer")
    inspect.add_argument("--loss")
    compare = commands.add_parser("compare-inputs", help="Compare activation and per-input gradient RMS at a saved merge")
    plan = commands.add_parser("plan-ablation", help="Prepare a matched CPU replay without executing the model")
    for command in (compare, plan):
        command.add_argument("digest")
        command.add_argument("--layer", required=True)
        command.add_argument("--loss", required=True)
    plan.add_argument("--effort", choices=("quick", "standard", "deep"), default="standard")
    plan.add_argument("--max-forwards", type=int, default=3, help="Aggregate forward-pass budget for this plan")
    plan.add_argument("--gpu-hours", type=float, help="Aggregate GPU-hour budget (Deep defaults to one)")
    plan.add_argument("--also-layer", help="Deep only: also test the other decoder merge within the same budget")
    plan.add_argument("--checkpoint", help="Original compatible U-Net checkpoint for file-backed captures")
    plan.add_argument("--inputs", help="Original input tensor file")
    plan.add_argument("--targets", help="Original target tensor file")
    run = commands.add_parser("run-ablation", help="Execute a previously requested matched replay")
    run.add_argument("plan_id")
    run.add_argument("--confirm", action="store_true", help="Explicitly authorize this plan's execution")
    evidence = commands.add_parser("evidence", help="Resolve an exact measured capture or investigation URI")
    evidence.add_argument("uri")
    commands.add_parser("mcp", help="Serve Model Plan over MCP stdio")
    view = commands.add_parser("view", help="Export the saved capture as a portable interactive HTML inspector")
    view.add_argument("digest")
    view.add_argument("--output", type=Path, help="Output HTML path (default: <store>/views/<digest>.html)")
    commands.add_parser("formats", help="List native model file readers")
    model = commands.add_parser("open-model", help="Inspect a native model file without executing it")
    model.add_argument("path", type=Path)
    model.add_argument("--format", choices=FORMATS, help="Override file format detection")
    result = model.add_mutually_exclusive_group()
    result.add_argument("--node", help="Read one graph node, its inputs, outputs and consumers")
    result.add_argument("--tensor", help="Read one tensor's metadata")
    result.add_argument("--summary", action="store_true", help="Omit individual nodes and tensors")
    result.add_argument("--output", type=Path, help="Export an interactive .html graph or tensor inventory")
    browse = commands.add_parser("browse", help="Open native files in a local read-only inspection UI")
    browse.add_argument("path", type=Path, nargs="?", help="Optional model file or SavedModel directory to open first")
    browse.add_argument("--format", choices=FORMATS)
    browse.add_argument("--port", type=int, default=0, help="Loopback port (default: select a free port)")
    return parser


def export_view(store: Path, digest: str, capture: dict, output: Path | None) -> dict:
    html = capture_report_html(store, digest)
    path = output or store / "views" / f"{digest}.html"
    return {**header(digest, capture), "path": str(write_html(path, html))}


def main(argv: list[str] | None = None) -> int:
    parser = arguments()
    args = parser.parse_args(argv)
    store = args.store.expanduser()
    try:
        from . import investigation

        if args.command == "mcp":
            from .mcp_launcher import serve
            return serve(store)
        if args.command == "compare-inputs":
            result = investigation.compare_inputs(store, args.digest, args.layer, args.loss)
        elif args.command == "evidence":
            result = investigation.read_evidence(store, args.uri)
        elif args.command == "plan-ablation":
            result = investigation.plan_ablation(
                store, args.digest, args.layer, args.loss, effort=args.effort,
                max_forwards=args.max_forwards, gpu_hours=args.gpu_hours,
                checkpoint=args.checkpoint, inputs=args.inputs, targets=args.targets, also_layer=args.also_layer,
            )
        elif args.command == "run-ablation":
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            result = investigation.run_ablation(store, args.plan_id, confirm=args.confirm)
        elif args.command == "capture":
            if bool(args.inputs) != bool(args.targets):
                raise ValueError("Supply both --inputs and --targets")
            if not 0 <= args.seed < 2**31:
                raise ValueError("Seed must be an integer between 0 and 2147483647")
            # Small CPU tensors spend more time synchronizing than computing in a large thread pool.
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            from .capture import capture_unet

            capture = capture_unet(seed=args.seed, checkpoint=args.checkpoint, inputs=args.inputs, targets=args.targets)
            digest = save_capture(store, capture)
            result = {**header(digest, capture), "path": str((store / f"{digest}.json").resolve())}
        elif args.command == "formats":
            result = {"formats": list_formats()}
        elif args.command == "open-model":
            artifact = inspect_model_file(args.path, args.format)
            if args.output is not None:
                if args.path.expanduser().resolve() == args.output.expanduser().resolve():
                    raise ValueError("Choose a report path different from the model file")
                saved = write_html(args.output, report_html(artifact))
                result = {**select_metadata(artifact, summary=True), "path": str(saved)}
            else:
                result = select_metadata(artifact, args.node, args.tensor, args.summary)
        elif args.command == "browse":
            if not 0 <= args.port <= 65535 or (args.format and not args.path):
                raise ValueError("Choose a port from 0 to 65535 and supply a model path when overriding its format")
            initial = inspect_model_file(args.path, args.format) if args.path else None
            with viewer_server(args.port, initial, store=store) as server:
                print(f"Open http://127.0.0.1:{server.server_port}/ to inspect model files.", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
            return 0
        elif args.command == "import-report":
            if args.with_replay and not args.bundled:
                raise ValueError("--with-replay applies only to the bundled U-Net example")
            report = workspace_docs() / "examples/pytorch-unet.html" if args.bundled else args.report
            result = import_report(store, report)
            if args.with_replay:
                result["investigation"] = investigation.import_bundled_replay(
                    store, result["digest"], workspace_docs() / "examples/unet-skip-replay.json",
                )
        elif args.command == "import-capture":
            result = import_capture_file(store, args.file)
        elif args.command == "list":
            result = list_captures(store)
        else:
            capture = load_capture(store, args.digest)
            if args.command == "inspect":
                result = inspect_capture(args.digest, capture, args.layer, args.loss)
            else:
                result = export_view(store, args.digest, capture, args.output)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, EOFError, pickle.UnpicklingError) as error:
        print(f"model-plan: {error}", file=sys.stderr)
        return 1
