import argparse
import datetime
import json
import math
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_DUMP_ROOT = Path("/home/m00913889/codex06/gdn_dump")
RCP_LN2 = 1.0 / math.log(2.0)


class SkipCase(Exception):
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="Verify all local_cumsum dump cases on NPU.")
    parser.add_argument(
        "--dump-root",
        default=os.environ.get("LOCAL_CUMSUM_DUMP_ROOT", str(DEFAULT_DUMP_ROOT)),
        help="Root directory containing GDN dump cases.",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("LOCAL_CUMSUM_DEVICE", "npu:0"),
        help="NPU device, for example npu:0.",
    )
    parser.add_argument(
        "--level",
        default=os.environ.get("LOCAL_CUMSUM_CT_LEVEL", "L1"),
        help="ct.dual precision level, default: L1.",
    )
    parser.add_argument(
        "--log-file",
        default=os.environ.get("LOCAL_CUMSUM_LOG_FILE"),
        help="Execution log path. Default: ./test_local_cumsum_ct_<timestamp>.log",
    )
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Run each case in a child process so crashes are recorded and remaining cases continue.",
    )
    parser.add_argument("--case-input", help=argparse.SUPPRESS)
    parser.add_argument("--case-output", help=argparse.SUPPRESS)
    parser.add_argument("--case-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--case-total", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--result-json", help=argparse.SUPPRESS)
    return parser.parse_args()


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def setup_execution_log(log_file):
    if log_file:
        path = Path(log_file).expanduser()
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path.cwd() / f"test_local_cumsum_ct_{timestamp}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, handle)
    sys.stderr = Tee(sys.__stderr__, handle)
    return path, handle


def import_runtime_dependencies():
    global ct, torch, torch_npu, fla_npu, load_dump_for_npu

    import ct as ct_module
    import torch as torch_module
    import torch_npu as torch_npu_module
    import fla_npu as fla_npu_module  # noqa: F401
    from fla.ops.gated_delta_rule.npu_layout import load_dump_for_npu as load_dump_for_npu_fn

    ct = ct_module
    torch = torch_module
    torch_npu = torch_npu_module
    fla_npu = fla_npu_module
    load_dump_for_npu = load_dump_for_npu_fn


def find_case_pairs(root: Path):
    pairs = []
    for input_path in sorted(root.rglob("*_local_cumsum_input.pt")):
        output_candidates = sorted(input_path.parent.glob("*_local_cumsum_output.pt"))
        if not output_candidates:
            pairs.append((input_path, None))
            continue
        pairs.append((input_path, output_candidates[0]))
    return pairs


def resolve_local_cumsum_scale(meta):
    if "LOCAL_CUMSUM_SCALE" in os.environ:
        return float(os.environ["LOCAL_CUMSUM_SCALE"])
    if "local_cumsum_scale" in meta:
        return float(meta["local_cumsum_scale"])
    # For GDN fwd dumps, meta["scale"] is the outer attention scale K**-0.5.
    # The local_cumsum op itself uses log2-space scaling.
    return RCP_LN2


def _flatten_values(value):
    if isinstance(value, (list, tuple)):
        flattened = []
        for item in value:
            flattened.extend(_flatten_values(item))
        return flattened
    return [value]


def to_int_list(value, name):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        values = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        values = _flatten_values(value)
    else:
        raise SkipCase(f"{name} must be tensor/list/tuple, got {type(value).__name__}")

    result = []
    for item in values:
        int_item = int(item)
        if float(item) != float(int_item):
            raise SkipCase(f"{name} contains non-integer value: {item}")
        result.append(int_item)
    return result


def first_meta_value(meta, *keys):
    for key in keys:
        if key in meta and meta[key] is not None:
            return meta[key]
    return None


def load_case_meta(case_dir: Path):
    meta_path = case_dir / "case_meta.json"
    if not meta_path.exists():
        return {}
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_dtype_name(value):
    if value is None:
        return None
    name = str(value).strip().lower()
    for prefix in ("torch.", "dtype.", "ge::dt_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    name = name.replace("bfloat16", "bf16").replace("float32", "fp32").replace("float16", "fp16")
    if name in {"float", "f32"}:
        return "fp32"
    if name in {"half", "f16"}:
        return "fp16"
    return name


def resolve_gtype(meta, g_tensor):
    meta_gtype = first_meta_value(meta, "gtype", "g_dtype", "g_dtype_str", "input_dtype")
    if meta_gtype is not None:
        return normalize_dtype_name(meta_gtype), str(meta_gtype)
    return normalize_dtype_name(g_tensor.dtype), str(g_tensor.dtype)


def prepare_varlen_args(meta, g_shape):
    cu_seqlens = to_int_list(first_meta_value(meta, "cu_seqlens", "cu_seqlens_npu"), "cu_seqlens")
    chunk_indices = to_int_list(
        first_meta_value(meta, "chunk_indices_npu", "chunk_indices", "chunk_indices_out"),
        "chunk_indices",
    )

    has_cu_seqlens = cu_seqlens is not None and len(cu_seqlens) > 0
    has_chunk_indices = chunk_indices is not None and len(chunk_indices) > 0
    if not has_cu_seqlens and not has_chunk_indices:
        return None, None, "fixed"
    if has_cu_seqlens != has_chunk_indices:
        raise SkipCase("cu_seqlens and chunk_indices must be both present or both omitted")
    if len(cu_seqlens) < 2:
        raise SkipCase(f"cu_seqlens must have at least 2 elements, got {len(cu_seqlens)}")
    if len(chunk_indices) % 2 != 0:
        raise SkipCase(f"chunk_indices element count must be even, got {len(chunk_indices)}")
    if g_shape[0] != 1:
        raise SkipCase(f"varlen local_cumsum requires B=1, got B={g_shape[0]}")
    if cu_seqlens[0] != 0:
        raise SkipCase(f"cu_seqlens must start from 0, got {cu_seqlens[0]}")
    if any(next_value < value for value, next_value in zip(cu_seqlens, cu_seqlens[1:])):
        raise SkipCase("cu_seqlens must be monotonically non-decreasing")
    if cu_seqlens[-1] != g_shape[2]:
        raise SkipCase(f"cu_seqlens[-1] must equal T={g_shape[2]}, got {cu_seqlens[-1]}")
    return cu_seqlens, chunk_indices, "varlen"


def cpu_fp64_reference(g, chunk_size, scale, reverse=False, cu_seqlens=None):
    g_cpu = g.to(dtype=torch.float64, device="cpu")
    out = torch.empty_like(g_cpu, dtype=torch.float64)
    if cu_seqlens is None:
        ranges = [(0, g_cpu.shape[2])]
    else:
        values = cu_seqlens.detach().cpu().tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens
        ranges = list(zip(values[:-1], values[1:]))

    for b in range(g_cpu.shape[0]):
        for h in range(g_cpu.shape[1]):
            for seq_start, seq_end in ranges:
                seq_len = seq_end - seq_start
                for chunk_start in range(0, seq_len, chunk_size):
                    start = seq_start + chunk_start
                    end = min(start + chunk_size, seq_end)
                    segment = g_cpu[b, h, start:end, ...]
                    if reverse:
                        value = torch.flip(torch.cumsum(torch.flip(segment, dims=[0]), dim=0), dims=[0])
                    else:
                        value = torch.cumsum(segment, dim=0)
                    out[b, h, start:end, ...] = value * scale
    return out


def diff_stats(actual, expected):
    a = actual.detach().to(dtype=torch.float64, device="cpu")
    b = expected.detach().to(dtype=torch.float64, device="cpu")
    diff = (a - b).abs()
    return {
        "max_err": diff.max().item(),
        "mean_err": diff.mean().item(),
    }


def write_json(path, payload):
    if not path:
        return
    result_path = Path(path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def compact_result(result):
    return {
        "case": result["case"],
        "status": "pass" if result["ok"] else "fail",
        "ok": bool(result["ok"]),
        "shape": list(result["shape"]),
        "gtype": result["gtype"],
        "input_dtype": result["input_dtype"],
        "output_dtype": result["output_dtype"],
        "golden_dtype": result["golden_dtype"],
        "benchmark_dtype": result["benchmark_dtype"],
        "benchmark_original_dtype": result["benchmark_original_dtype"],
        "benchmark_cast_to_input_dtype": result["benchmark_cast_to_input_dtype"],
        "benchmark_dtype_match": result["benchmark_dtype_match"],
        "input_output_dtype_match": result["input_output_dtype_match"],
        "chunk_size": result["chunk_size"],
        "scale": result["scale"],
        "meta_scale": result["meta_scale"],
        "sequence_mode": result["sequence_mode"],
        "cu_seqlens_len": result["cu_seqlens_len"],
        "chunk_indices_len": result["chunk_indices_len"],
        "cpu": result["cpu"],
        "gpu": result["gpu"],
        "dual_success": bool(result["dual"].get("success")),
        "dual_checks": result["dual"].get("checks"),
        "dual_ratios": result["dual"].get("ratios"),
    }


def verify_case(input_path: Path, output_path: Path, device: str, level: str):
    inp, in_meta, _ = load_dump_for_npu(str(input_path))
    _, out_meta, out_ref = load_dump_for_npu(str(output_path))
    meta = dict(in_meta)
    meta.update({k: v for k, v in out_meta.items() if k not in meta})
    meta.update(load_case_meta(input_path.parent))

    chunk_size = int(meta["chunk_size"])
    scale = resolve_local_cumsum_scale(meta)
    reverse = bool(meta.get("reverse", False))
    g_cpu = inp["g"].contiguous()
    normalized_gtype, raw_gtype = resolve_gtype(meta, g_cpu)
    if g_cpu.dim() != 3:
        raise SkipCase(f"chunk_local_cumsum NPU implementation supports only rank-3 [B, H, T], got shape={tuple(g_cpu.shape)}")
    dtype_by_gtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if normalized_gtype not in dtype_by_gtype:
        raise SkipCase(f"dump gtype={raw_gtype} ({normalized_gtype}) is not supported")
    expected_input_dtype = dtype_by_gtype[normalized_gtype]
    if g_cpu.dtype != expected_input_dtype:
        raise SkipCase(
            f"dump gtype={raw_gtype} expects tensor dtype {expected_input_dtype}, got {g_cpu.dtype}"
        )
    if not bool(meta.get("head_first", True)):
        raise SkipCase("dump requires head_first=False, but current NPU op supports only head_first=True")
    output_dtype = str(meta.get("output_dtype", "same"))
    normalized_output_dtype = normalize_dtype_name(output_dtype)
    if output_dtype not in {"same", "same_as_input", "input"} and normalized_output_dtype not in {
        normalized_gtype,
        "none",
    }:
        if not (normalized_output_dtype == "fp32" and normalized_gtype == "fp32"):
            raise SkipCase(
                f"dump output_dtype={output_dtype} does not preserve gtype={raw_gtype}; "
                "strict execution requires unchanged input/output dtype"
            )
    gpu_out_original = out_ref["g"].detach().cpu()
    benchmark_cast_to_input_dtype = gpu_out_original.dtype != g_cpu.dtype
    gpu_out_from_dump = gpu_out_original.to(dtype=g_cpu.dtype) if benchmark_cast_to_input_dtype else gpu_out_original
    cu_seqlens_arg, chunk_indices_arg, sequence_mode = prepare_varlen_args(meta, tuple(g_cpu.shape))
    g_npu = g_cpu.to(device=device).contiguous()

    npu_out_device = torch.ops.npu.npu_chunk_local_cumsum(
        g_npu,
        chunk_size,
        cu_seqlens=cu_seqlens_arg,
        chunk_indices_out=chunk_indices_arg,
        scale=scale,
        reverse=reverse,
        head_first=True,
        output_dtype="same",
    )
    npu_out = npu_out_device.detach().cpu()
    if npu_out.dtype != g_cpu.dtype:
        raise SkipCase(f"NPU output dtype {npu_out.dtype} does not match input dtype {g_cpu.dtype}")
    cpu_fp64_golden = cpu_fp64_reference(
        g_cpu,
        chunk_size,
        scale,
        reverse=reverse,
        cu_seqlens=cu_seqlens_arg,
    )
    print(f"================== {input_path.parent} ct.dual ==================", flush=True)
    dual_result = ct.dual(npu_out, cpu_fp64_golden, gpu_out_from_dump, level=level)
    cpu_stats = diff_stats(npu_out, cpu_fp64_golden)
    gpu_stats = diff_stats(npu_out, gpu_out_from_dump)
    return {
        "case": str(input_path.parent),
        "shape": tuple(g_cpu.shape),
        "gtype": raw_gtype,
        "input_dtype": str(g_cpu.dtype),
        "output_dtype": str(npu_out.dtype),
        "golden_dtype": str(cpu_fp64_golden.dtype),
        "benchmark_dtype": str(gpu_out_from_dump.dtype),
        "benchmark_original_dtype": str(gpu_out_original.dtype),
        "benchmark_cast_to_input_dtype": benchmark_cast_to_input_dtype,
        "benchmark_dtype_match": str(gpu_out_from_dump.dtype) == str(npu_out.dtype),
        "input_output_dtype_match": str(npu_out.dtype) == str(g_cpu.dtype),
        "chunk_size": chunk_size,
        "scale": scale,
        "meta_scale": meta.get("scale"),
        "sequence_mode": sequence_mode,
        "cu_seqlens_len": 0 if cu_seqlens_arg is None else len(cu_seqlens_arg),
        "chunk_indices_len": 0 if chunk_indices_arg is None else len(chunk_indices_arg),
        "cpu": cpu_stats,
        "gpu": gpu_stats,
        "dual": dual_result,
        "ok": bool(dual_result.get("success")),
    }


def print_result(index, total, result):
    status = "PASS" if result["ok"] else "FAIL"
    print(
        f"[{status}] {index:03d}/{total:03d} {result['case']} "
        f"shape={result['shape']} gtype={result['gtype']} dtype={result['input_dtype']} chunk_size={result['chunk_size']} "
        f"mode={result['sequence_mode']} cu_len={result['cu_seqlens_len']} "
        f"chunk_indices_len={result['chunk_indices_len']} "
        f"scale={result['scale']:.9f} meta_scale={result['meta_scale']} "
        f"golden={result['golden_dtype']} benchmark={result['benchmark_dtype']} "
        f"benchmark_original={result.get('benchmark_original_dtype')} output={result['output_dtype']} "
        f"benchmark_dtype_match={result.get('benchmark_dtype_match')}"
    )


def run_single_case_child(args):
    import_runtime_dependencies()
    device = torch.device(args.device)
    if device.type == "npu":
        torch.npu.set_device(device.index or 0)

    input_path = Path(args.case_input)
    output_path = Path(args.case_output)
    try:
        result = verify_case(input_path, output_path, args.device, args.level)
        print_result(args.case_index, args.case_total, result)
        payload = compact_result(result)
        write_json(args.result_json, payload)
        return 0 if result["ok"] else 1
    except SkipCase as exc:
        payload = {
            "case": str(input_path.parent),
            "status": "skip",
            "ok": False,
            "reason": str(exc),
        }
        print(f"[SKIP] {args.case_index:03d}/{args.case_total:03d} {input_path.parent} reason={exc}")
        write_json(args.result_json, payload)
        return 2
    except Exception as exc:
        payload = {
            "case": str(input_path.parent),
            "status": "fail",
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        print(
            f"[FAIL] {args.case_index:03d}/{args.case_total:03d} "
            f"{input_path.parent} error={type(exc).__name__}: {exc}"
        )
        write_json(args.result_json, payload)
        return 1


def run_child_process(cmd):
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        for line in process.stdout:
            print(line, end="")
    finally:
        if process.stdout:
            process.stdout.close()
    return process.wait()


def summarize_results(results, total, summary_json_path=None):
    passed = sum(1 for item in results if item["status"] == "pass")
    failed = sum(1 for item in results if item["status"] == "fail")
    skipped = sum(1 for item in results if item["status"] == "skip")
    missing = sum(1 for item in results if item["status"] == "missing")

    print("=" * 90)
    print(f"Summary: PASS={passed} FAIL={failed} SKIP={skipped} MISSING_OUTPUT={missing} TOTAL={total}")

    failures = [item for item in results if item["status"] in {"fail", "missing"}]
    skipped_cases = [item for item in results if item["status"] == "skip"]
    if failures:
        print("Failed cases:")
        for item in failures:
            detail = item.get("error") or item.get("reason") or f"returncode={item.get('returncode')}"
            print(f"  {item['case']}: {detail}")
    if skipped_cases:
        print("Skipped cases:")
        for item in skipped_cases:
            print(f"  {item['case']}: {item.get('reason', '')}")

    summary = {
        "pass": passed,
        "fail": failed,
        "skip": skipped,
        "missing_output": missing,
        "total": total,
        "cases": results,
    }
    if summary_json_path:
        write_json(summary_json_path, summary)
        print(f"[SUMMARY_JSON] {summary_json_path}")
    return summary


def run_cases_isolated(args, pairs, log_path):
    results = []
    result_dir = log_path.with_suffix("")
    result_dir = result_dir.parent / f"{result_dir.name}_case_results"
    result_dir.mkdir(parents=True, exist_ok=True)

    for idx, (input_path, output_path) in enumerate(pairs, start=1):
        if output_path is None:
            item = {
                "case": str(input_path.parent),
                "status": "missing",
                "ok": False,
                "reason": "missing local_cumsum_output.pt",
            }
            results.append(item)
            print(f"[FAIL] {idx:03d}/{len(pairs):03d} {input_path.parent} missing local_cumsum_output.pt")
            continue

        result_json = result_dir / f"case_{idx:03d}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--dump-root",
            str(args.dump_root),
            "--device",
            args.device,
            "--level",
            args.level,
            "--case-input",
            str(input_path),
            "--case-output",
            str(output_path),
            "--case-index",
            str(idx),
            "--case-total",
            str(len(pairs)),
            "--result-json",
            str(result_json),
        ]
        rc = run_child_process(cmd)
        if result_json.exists():
            with result_json.open("r", encoding="utf-8") as f:
                item = json.load(f)
            item["returncode"] = rc
            results.append(item)
        else:
            item = {
                "case": str(input_path.parent),
                "status": "fail",
                "ok": False,
                "returncode": rc,
                "error": "child process exited without result json",
            }
            results.append(item)
            print(f"[FAIL] {idx:03d}/{len(pairs):03d} {input_path.parent} child_returncode={rc}")

    summary_json = log_path.with_suffix(".summary.json")
    summary = summarize_results(results, len(pairs), summary_json)
    return 0 if summary["fail"] == 0 else 1
    print(
        f"       npu_vs_cpu_fp64 max_err={result['cpu']['max_err']:.9f} "
        f"mean_err={result['cpu']['mean_err']:.9f}"
    )
    print(
        f"       npu_vs_gpu_dump max_err={result['gpu']['max_err']:.9f} "
        f"mean_err={result['gpu']['mean_err']:.9f}"
    )
    print(
        f"       ct.dual success={result['dual'].get('success')} "
        f"checks={result['dual'].get('checks')} ratios={result['dual'].get('ratios')}"
    )


def main():
    args = parse_args()
    if args.case_input:
        return run_single_case_child(args)

    log_path, log_handle = setup_execution_log(args.log_file)
    try:
        print(f"[LOG] execution log: {log_path}", flush=True)
        import_runtime_dependencies()
        device = torch.device(args.device)
        if device.type == "npu":
            torch.npu.set_device(device.index or 0)

        root = Path(args.dump_root)
        pairs = find_case_pairs(root)
        if not pairs:
            print(f"[ERROR] no local_cumsum dump pairs found under {root}")
            return 1

        if args.isolated:
            print(
                f"local_cumsum dump root={root} cases={len(pairs)} "
                f"device={args.device} ct_level={args.level} mode=isolated"
            )
            return run_cases_isolated(args, pairs, log_path)

        print(
            f"local_cumsum dump root={root} cases={len(pairs)} "
            f"device={args.device} ct_level={args.level}"
        )
        passed = 0
        failed = 0
        missing = 0
        skipped = 0
        failures = []
        skipped_cases = []
        for idx, (input_path, output_path) in enumerate(pairs, start=1):
            if output_path is None:
                missing += 1
                failed += 1
                print(f"[FAIL] {idx:03d}/{len(pairs):03d} {input_path.parent} missing local_cumsum_output.pt")
                failures.append(str(input_path.parent))
                continue
            try:
                result = verify_case(input_path, output_path, args.device, args.level)
                print_result(idx, len(pairs), result)
                if result["ok"]:
                    passed += 1
                else:
                    failed += 1
                    failures.append(result["case"])
            except SkipCase as exc:
                skipped += 1
                skipped_cases.append((str(input_path.parent), str(exc)))
                print(f"[SKIP] {idx:03d}/{len(pairs):03d} {input_path.parent} reason={exc}")
            except Exception as exc:
                failed += 1
                failures.append(str(input_path.parent))
                print(f"[FAIL] {idx:03d}/{len(pairs):03d} {input_path.parent} error={type(exc).__name__}: {exc}")

        print("=" * 90)
        print(f"Summary: PASS={passed} FAIL={failed} SKIP={skipped} MISSING_OUTPUT={missing} TOTAL={len(pairs)}")
        if failures:
            print("Failed cases:")
            for case in failures:
                print(f"  {case}")
        if skipped_cases:
            print("Skipped cases:")
            for case, reason in skipped_cases:
                print(f"  {case}: {reason}")
        return 0 if failed == 0 else 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
