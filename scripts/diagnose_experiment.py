"""Profile a verified EMA checkpoint on fixed internal-dev latents."""

try:
    from . import _bootstrap
except ImportError:
    import _bootstrap

import argparse
import json

from src.experiment_diagnostics import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_COUNT,
    DIAGNOSTIC_SEED,
    diagnose_checkpoint,
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("The checkpoint must be a verified 58k/2k internal-dev run. "
                "Diagnostics use EMA weights and write a unique JSON record under artifacts/dev/.")
    )
    parser.add_argument("--checkpoint", required=True, help="Trusted training or EMA inference checkpoint")
    parser.add_argument("--cache-dir", help="Override the cache location; its fingerprint must match the checkpoint")
    parser.add_argument("--device", help="Evaluation device (defaults to the checkpoint config; cuda resolves to cuda:0)")
    parser.add_argument("--seed", type=int, default=DIAGNOSTIC_SEED,
                        help=f"Fixed ID/time/noise seed (default: {DIAGNOSTIC_SEED})")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT,
                        help=f"Held-out validation IDs to profile (default: {DEFAULT_COUNT})")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help=f"Maximum examples per model call (default: {DEFAULT_CHUNK_SIZE})")
    parser.add_argument("--out", help="Unique output JSON path under artifacts/dev/; defaults to a checkpoint-hash path")
    args = parser.parse_args(argv)

    record, output = diagnose_checkpoint(
        args.checkpoint,
        cache_dir=args.cache_dir,
        device=args.device,
        seed=args.seed,
        count=args.count,
        chunk_size=args.chunk_size,
        out=args.out,
    )
    print(json.dumps({"status": record["status"], "model": record["model"],
                      "checkpoint_sha256": record["checkpoint_sha256"], "output": str(output)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
