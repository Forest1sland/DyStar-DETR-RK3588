"""Command-line interface of the DyStar-DETR deployment toolkit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx

from .build.decoder import DISABLE_RULES, OP_TARGET, compile_decoder
from .build.prefix import compile_prefix
from .evaluate.coco import evaluate_predictions
from .graph.attention import repack_attention
from .graph.decoder import DECODER_MODES, cut_decoder
from .graph.neck import RECIPROCAL_MODES, cut_prefix
from .graph.spec import VISDRONE


def _spec(arguments: argparse.Namespace):
    spec = VISDRONE
    if arguments.queries != spec.queries or arguments.layers != spec.decoder_layers:
        from dataclasses import replace

        spec = replace(spec, queries=arguments.queries, decoder_layers=arguments.layers)
    return spec


def _blocks_path(prefix_onnx: Path) -> Path:
    return prefix_onnx.with_suffix(prefix_onnx.suffix + ".fp16.json")


def _cmd_prefix(arguments: argparse.Namespace) -> None:
    spec = _spec(arguments)
    model, blocks = cut_prefix(
        onnx.load(str(arguments.source)),
        spec,
        reciprocal=arguments.reciprocal,
        split_p2=arguments.split_p2,
    )
    onnx.save(model, str(arguments.output))
    _blocks_path(arguments.output).write_text(json.dumps(blocks, indent=2), encoding="utf-8")
    print(
        f"Model A: {arguments.output}  nodes={len(model.graph.node)}  "
        f"fp16_islands={len(blocks)}  outputs={[o.name for o in model.graph.output]}"
    )


def _cmd_decoder(arguments: argparse.Namespace) -> None:
    spec = _spec(arguments)
    model = cut_decoder(
        onnx.load(str(arguments.source)),
        spec,
        mode=arguments.mode,
        fold_box_logit=arguments.fold_box_logit,
    )
    onnx.save(model, str(arguments.output))
    print(
        f"Model B: {arguments.output}  mode={arguments.mode}  "
        f"nodes={len(model.graph.node)}  output={model.graph.output[0].name}"
    )


def _cmd_attention(arguments: argparse.Namespace) -> None:
    spec = _spec(arguments)
    model, changes = repack_attention(
        onnx.load(str(arguments.source)),
        spec,
        per_scale_sum=not arguments.keep_sample_stack,
    )
    onnx.save(model, str(arguments.output))
    print(f"Attention re-packed: {arguments.output}  changes={changes}")


def _cmd_compile_prefix(arguments: argparse.Namespace) -> None:
    blocks = Path(arguments.fp16_blocks or _blocks_path(arguments.source))
    if not blocks.is_file():
        raise SystemExit(f"missing FP16 block list {blocks}; run `dystar prefix` first")
    compile_prefix(
        arguments.source,
        arguments.output,
        arguments.work,
        json.loads(blocks.read_text(encoding="utf-8")),
        calibration_images=arguments.calibration_images,
        calibration_count=arguments.calibration_count,
        build_id=arguments.build_id,
    )
    print(f"Model A: {arguments.output}  {arguments.output.stat().st_size/1e6:.1f} MB")


def _cmd_compile_decoder(arguments: argparse.Namespace) -> None:
    compile_decoder(
        arguments.source,
        arguments.output,
        optimization_level=arguments.optimization_level,
        build_id=arguments.build_id,
    )
    print(
        f"Model B: {arguments.output}  {arguments.output.stat().st_size/1e6:.1f} MB  "
        f"op_target={OP_TARGET}  disable_rules={DISABLE_RULES}"
    )


def _cmd_eval(arguments: argparse.Namespace) -> None:
    metrics = evaluate_predictions(
        arguments.predictions,
        arguments.images,
        arguments.images_dir,
        arguments.labels_dir,
        queries=arguments.queries,
        num_classes=arguments.classes,
    )
    print(
        f"AP={metrics.AP:.2f}  AP50={metrics.AP50:.2f}  AP75={metrics.AP75:.2f}  "
        f"APs={metrics.APs:.2f}  APm={metrics.APm:.2f}  APl={metrics.APl:.2f}  "
        f"AR500={metrics.AR500:.2f}  images={metrics.images}"
    )
    if arguments.json:
        Path(arguments.json).write_text(json.dumps(metrics.as_dict(), indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dystar", description="DyStar-DETR RK3588 deployment toolkit"
    )
    parser.add_argument("--queries", type=int, default=VISDRONE.queries)
    parser.add_argument("--layers", type=int, default=VISDRONE.decoder_layers)

    subparsers = parser.add_subparsers(dest="command", required=True)

    prefix = subparsers.add_parser("prefix", help="rewrite the neck and cut Model A")
    prefix.add_argument("source", type=Path)
    prefix.add_argument("--output", type=Path, required=True)
    prefix.add_argument("--reciprocal", choices=RECIPROCAL_MODES, default="channel")
    prefix.add_argument("--split-p2", action="store_true")
    prefix.set_defaults(handler=_cmd_prefix)

    decoder = subparsers.add_parser("decoder", help="cut Model B and rewrite its value path")
    decoder.add_argument("source", type=Path)
    decoder.add_argument("--output", type=Path, required=True)
    decoder.add_argument("--mode", choices=DECODER_MODES, default="reference")
    decoder.add_argument("--fold-box-logit", action="store_true")
    decoder.set_defaults(handler=_cmd_decoder)

    attention = subparsers.add_parser("attention", help="re-pack decoder cross-attention")
    attention.add_argument("source", type=Path)
    attention.add_argument("--output", type=Path, required=True)
    attention.add_argument("--keep-sample-stack", action="store_true")
    attention.set_defaults(handler=_cmd_attention)

    compile_prefix_parser = subparsers.add_parser("compile-prefix", help="compile Model A")
    compile_prefix_parser.add_argument("source", type=Path)
    compile_prefix_parser.add_argument("--output", type=Path, required=True)
    compile_prefix_parser.add_argument("--work", type=Path, required=True)
    compile_prefix_parser.add_argument("--calibration-images", type=Path, required=True)
    compile_prefix_parser.add_argument("--calibration-count", type=int, default=32)
    compile_prefix_parser.add_argument("--fp16-blocks", type=Path)
    compile_prefix_parser.add_argument("--build-id", default="dystar-v1")
    compile_prefix_parser.set_defaults(handler=_cmd_compile_prefix)

    compile_decoder_parser = subparsers.add_parser("compile-decoder", help="compile Model B")
    compile_decoder_parser.add_argument("source", type=Path)
    compile_decoder_parser.add_argument("--output", type=Path, required=True)
    compile_decoder_parser.add_argument("--optimization-level", type=int, choices=range(4), default=0)
    compile_decoder_parser.add_argument("--build-id", default="dystar-v1")
    compile_decoder_parser.set_defaults(handler=_cmd_compile_decoder)

    evaluate = subparsers.add_parser("eval", help="COCO evaluation of predictions.raw")
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--images", type=Path, required=True, help="image list, one per line")
    evaluate.add_argument("--images-dir", type=Path, required=True)
    evaluate.add_argument("--labels-dir", type=Path, required=True)
    evaluate.add_argument("--classes", type=int, default=VISDRONE.num_classes)
    evaluate.add_argument("--json", type=Path)
    evaluate.set_defaults(handler=_cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> None:
    arguments = build_parser().parse_args(argv)
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
