#!/usr/bin/env python3
"""Prepare sharded little-endian uint32 token `.bin` files for Zeller's Rust loader.

Matches `zeller/loaders/rust/src/lib.rs`:
  - Raw contiguous little-endian `u32` token IDs (`byte_len % 4 == 0`)
  - Organized under `<out-dir>/train/shard_00000.bin`, `<out-dir>/val/shard_00000.bin`, ...
  - Every shard guaranteed to contain at least `seq_len + 1` tokens
  - Writes `<out-dir>/manifest.json` with token counts, vocab size, tokenizer ID,
    byte sizes, and SHA-256 checksums per shard

Optional dependencies (`datasets`, `tokenizers`, `transformers`, `pyarrow`) are imported
lazily so `--source synthetic` / `--synthetic` and `--self-test` run with only stdlib + NumPy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SHARD_TOKENS = 4_194_304  # 16 MiB per .bin shard (4 bytes/token)
DEFAULT_SYNTHETIC_MAX_TOKENS = 65_536
DEFAULT_VAL_RATIO = 0.02
DEFAULT_SEQ_LEN = 1024
DEFAULT_TEXT_FIELD = "text"
_FALLBACK_TEXT_FIELDS = ("text", "content", "code", "document")
_FALLBACK_TEXT_PAIRS = (
    ("prompt", "completion"),
    ("prompt", "response"),
    ("question", "answer"),
    ("problem", "solution"),
    ("input", "output"),
)
_COMMON_EOS_TOKENS = ("<|endoftext|>", "<|end_of_text|>", "</s>", "<eos>", "<|im_end|>")
_TXT_CHUNK_BYTES = 64 * 1024


@dataclass
class ShardRecord:
    rel_path: str
    abs_path: Path
    tokens: int
    byte_len: int
    sha256: str

    def to_manifest(self) -> dict[str, Any]:
        return {
            "path": self.rel_path,
            "tokens": self.tokens,
            "bytes": self.byte_len,
            "sha256": self.sha256,
        }


class TokenizerAdapter:
    """Thin wrapper over byte-level, `tokenizers`, or `transformers` tokenizers."""

    def __init__(
        self,
        name: str,
        vocab_size: int,
        encode_fn: Callable[[str], list[int]],
        eos_id: int | None,
    ) -> None:
        self.name = name
        self.vocab_size = vocab_size
        self._encode_fn = encode_fn
        self.eos_id = eos_id

    def encode(self, text: str) -> np.ndarray:
        raw_ids = self._encode_fn(text)
        arr = np.asarray(raw_ids, dtype=np.int64)
        if arr.size == 0:
            return np.empty(0, dtype=np.dtype("<u4"))
        if int(arr.min()) < 0 or int(arr.max()) >= self.vocab_size:
            raise ValueError(
                f"Tokenizer {self.name!r} emitted out-of-range token ID "
                f"(min={int(arr.min())}, max={int(arr.max())}, vocab_size={self.vocab_size})"
            )
        if int(arr.max()) > 0xFFFF_FFFF:
            raise ValueError(
                f"Token ID {int(arr.max())} exceeds uint32 range for Zeller .bin shards"
            )
        return arr.astype(np.dtype("<u4"), copy=False)


def load_tokenizer(spec: str, eos_override: int | None) -> TokenizerAdapter:
    if spec == "byte":
        vocab_size = 256
        if eos_override is not None and not (0 <= eos_override < vocab_size):
            raise ValueError(f"--eos-id {eos_override} out of range for byte vocab [0, 256)")

        def _encode_bytes(text: str) -> list[int]:
            return list(text.encode("utf-8", errors="replace"))

        return TokenizerAdapter(
            name="byte",
            vocab_size=vocab_size,
            encode_fn=_encode_bytes,
            eos_id=eos_override,
        )

    spec_path = Path(spec)
    # Fast path for a local tokenizers.json file without requiring transformers.
    if spec_path.is_file() and spec_path.suffix == ".json":
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        tok = Tokenizer.from_file(str(spec_path))
        vocab_size = int(tok.get_vocab_size(with_added_tokens=True))
        eos_id = eos_override
        if eos_id is None:
            for candidate in _COMMON_EOS_TOKENS:
                resolved = tok.token_to_id(candidate)
                if resolved is not None:
                    eos_id = int(resolved)
                    break
        if eos_id is not None and not (0 <= eos_id < vocab_size):
            raise ValueError(f"--eos-id {eos_id} out of range for vocab_size={vocab_size}")
        return TokenizerAdapter(
            name=spec,
            vocab_size=vocab_size,
            encode_fn=lambda text: tok.encode(text, add_special_tokens=False).ids,
            eos_id=eos_id,
        )

    # Prefer transformers.AutoTokenizer for HF repos / local tokenizer dirs.
    auto_tokenizer_cls: Any = None
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        auto_tokenizer_cls = AutoTokenizer
    except ImportError:
        pass

    if auto_tokenizer_cls is None:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        tok = Tokenizer.from_pretrained(spec)
        vocab_size = int(tok.get_vocab_size(with_added_tokens=True))
        eos_id = eos_override
        if eos_id is None:
            for candidate in _COMMON_EOS_TOKENS:
                resolved = tok.token_to_id(candidate)
                if resolved is not None:
                    eos_id = int(resolved)
                    break
        if eos_id is not None and not (0 <= eos_id < vocab_size):
            raise ValueError(f"--eos-id {eos_id} out of range for vocab_size={vocab_size}")
        return TokenizerAdapter(
            name=spec,
            vocab_size=vocab_size,
            encode_fn=lambda text: tok.encode(text, add_special_tokens=False).ids,
            eos_id=eos_id,
        )

    hf_tok = auto_tokenizer_cls.from_pretrained(spec, use_fast=True)
    vocab_size = max(int(getattr(hf_tok, "vocab_size", 0)), len(hf_tok))
    eos_id = eos_override
    if eos_id is None and getattr(hf_tok, "eos_token_id", None) is not None:
        eos_id = int(hf_tok.eos_token_id)
    if eos_id is not None and not (0 <= eos_id < vocab_size):
        raise ValueError(f"--eos-id {eos_id} out of range for vocab_size={vocab_size}")
    return TokenizerAdapter(
        name=spec,
        vocab_size=vocab_size,
        encode_fn=lambda text: hf_tok.encode(text, add_special_tokens=False),
        eos_id=eos_id,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RollingShardWriter:
    """Streams little-endian `u32` tokens into fixed-size `.bin` shards."""

    def __init__(
        self,
        out_dir: Path,
        split_name: str,
        shard_tokens: int,
        min_shard_tokens: int,
    ) -> None:
        self.out_dir = out_dir
        self.split_name = split_name
        self.split_dir = out_dir / split_name
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = shard_tokens
        self.min_shard_tokens = min_shard_tokens

        self.shards: list[ShardRecord] = []
        self.total_tokens = 0
        self._shard_idx = 0
        self._file: Any = None
        self._hasher: Any = None
        self._cur_path: Path | None = None
        self._cur_tokens = 0

    def _open_next(self) -> None:
        name = f"shard_{self._shard_idx:05d}.bin"
        self._cur_path = self.split_dir / name
        self._file = self._cur_path.open("wb")
        self._hasher = hashlib.sha256()
        self._cur_tokens = 0

    def _close_current(self) -> None:
        if self._file is None or self._cur_path is None:
            return
        self._file.close()
        byte_len = self._cur_tokens * 4
        rel = f"{self.split_name}/{self._cur_path.name}"
        self.shards.append(
            ShardRecord(
                rel_path=rel,
                abs_path=self._cur_path,
                tokens=self._cur_tokens,
                byte_len=byte_len,
                sha256=self._hasher.hexdigest(),
            )
        )
        self._shard_idx += 1
        self._file = None
        self._hasher = None
        self._cur_path = None
        self._cur_tokens = 0

    def write(self, tokens: np.ndarray) -> None:
        if tokens.size == 0:
            return
        arr = np.ascontiguousarray(tokens, dtype=np.dtype("<u4"))
        pos = 0
        total = int(arr.size)
        while pos < total:
            if self._file is None:
                self._open_next()
            space = self.shard_tokens - self._cur_tokens
            take = min(space, total - pos)
            raw = arr[pos : pos + take].tobytes()
            self._file.write(raw)
            self._hasher.update(raw)
            self._cur_tokens += take
            self.total_tokens += take
            pos += take
            if self._cur_tokens == self.shard_tokens:
                self._close_current()

    def pop_tail_tokens(self, count: int) -> np.ndarray:
        """Remove and return the last `count` tokens across finalized/open shards."""
        if count <= 0:
            return np.empty(0, dtype=np.dtype("<u4"))
        if count > self.total_tokens:
            raise ValueError(f"Cannot pop {count} tokens from {self.split_name} ({self.total_tokens})")
        self._close_current()

        chunks: list[np.ndarray] = []
        remaining = count
        while remaining > 0:
            last = self.shards[-1]
            take = min(remaining, last.tokens)
            keep = last.tokens - take
            with last.abs_path.open("r+b") as f:
                f.seek(keep * 4)
                raw = f.read(take * 4)
                if take == last.tokens:
                    pass
                else:
                    f.truncate(keep * 4)
            chunks.append(np.frombuffer(raw, dtype=np.dtype("<u4")).copy())
            remaining -= take
            self.total_tokens -= take
            if keep == 0:
                last.abs_path.unlink()
                self.shards.pop()
                self._shard_idx -= 1
            else:
                last.tokens = keep
                last.byte_len = keep * 4
                last.sha256 = _sha256_file(last.abs_path)

        chunks.reverse()
        return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

    def finalize(self) -> list[ShardRecord]:
        self._close_current()
        # Merge a tiny final shard into the previous shard so every `.bin` satisfies `seq_len + 1`.
        if len(self.shards) >= 2 and self.shards[-1].tokens < self.min_shard_tokens:
            tail = self.shards.pop()
            prev = self.shards[-1]
            with prev.abs_path.open("ab") as dst, tail.abs_path.open("rb") as src:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    dst.write(chunk)
            tail.abs_path.unlink()
            prev.tokens += tail.tokens
            prev.byte_len += tail.byte_len
            prev.sha256 = _sha256_file(prev.abs_path)
        return list(self.shards)


def _extract_text(row: Any, text_field: str | None) -> str:
    if isinstance(row, str):
        return row
    if not isinstance(row, dict):
        raise TypeError(f"Unsupported record type {type(row).__name__}; expected dict or str")
    if text_field is not None:
        if text_field not in row:
            raise KeyError(
                f"Requested --text-field {text_field!r} not found in keys {sorted(row.keys())}"
            )
        val = row[text_field]
        return "" if val is None else str(val)

    for key in _FALLBACK_TEXT_FIELDS:
        if key in row and row[key] is not None:
            return str(row[key])
    for left, right in _FALLBACK_TEXT_PAIRS:
        if left in row and right in row and row[left] is not None and row[right] is not None:
            return f"{row[left]}\n\n{row[right]}"
    raise KeyError(
        f"Could not infer text column from keys {sorted(row.keys())}; pass --text-field explicitly"
    )


def _iter_synthetic_docs(seed: int) -> Iterator[str]:
    rng = random.Random(seed)
    idx = 0
    while True:
        kind = idx % 3
        if kind == 0:
            a = rng.randint(2, 999)
            b = rng.randint(2, 999)
            yield (
                f"Problem {idx}: Compute {a} * {b} + {a - b}.\n"
                f"Step 1: {a} * {b} = {a * b}.\n"
                f"Step 2: {a * b} + ({a - b}) = {a * b + (a - b)}.\n"
                f"Final Answer: {a * b + (a - b)}\n"
            )
        elif kind == 1:
            n = rng.randint(3, 64)
            yield (
                f"def fib_{idx % 17}(n: int) -> int:\n"
                f"    a, b = 0, 1\n"
                f"    for _ in range(n):\n"
                f"        a, b = b, a + b\n"
                f"    return a  # eval n={n}\n"
            )
        else:
            x = rng.randint(10, 500)
            y = rng.randint(1, 50)
            yield (
                f"Document {idx}: Zeller streams little-endian uint32 token shards "
                f"with ratio {x}/{y} ({x / y:.4f}) for reproducible M_FLOP ablations.\n"
            )
        idx += 1


def _iter_local_file(path: Path, text_field: str | None) -> Iterator[str]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        with path.open("r", encoding="utf-8", errors="replace") as f:
            buf: list[str] = []
            buf_bytes = 0
            for line in f:
                buf.append(line)
                buf_bytes += len(line)
                if (
                    (buf_bytes >= _TXT_CHUNK_BYTES and line == "\n")
                    or buf_bytes >= _TXT_CHUNK_BYTES * 2
                ):
                    yield "".join(buf)
                    buf.clear()
                    buf_bytes = 0
            if buf:
                yield "".join(buf)
        return

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
                yield _extract_text(obj, text_field)
        return

    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                yield _extract_text(item, text_field)
        else:
            yield _extract_text(data, text_field)
        return

    if suffix == ".parquet":
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        pf = pq.ParquetFile(str(path))
        columns: list[str] | None = [text_field] if text_field is not None else None
        for batch in pf.iter_batches(batch_size=1024, columns=columns):
            for row in batch.to_pylist():
                yield _extract_text(row, text_field)
        return

    raise ValueError(f"Unsupported local file extension {suffix!r}: {path}")


def _iter_source_docs(
    source: str,
    *,
    config: str | None,
    split: str,
    text_field: str | None,
    streaming: bool,
    seed: int,
) -> Iterator[str]:
    if source == "synthetic":
        yield from _iter_synthetic_docs(seed)
        return

    if source.startswith("local:"):
        target = Path(source[len("local:") :])
        if not target.exists():
            raise FileNotFoundError(f"Local source path does not exist: {target}")
        if target.is_file():
            yield from _iter_local_file(target, text_field)
            return
        files = sorted(
            p
            for p in target.rglob("*")
            if p.is_file() and p.suffix.lower() in {".txt", ".jsonl", ".json", ".parquet"}
        )
        if not files:
            raise FileNotFoundError(
                f"No supported (.txt/.jsonl/.json/.parquet) files found under {target}"
            )
        for path in files:
            yield from _iter_local_file(path, text_field)
        return

    if source.startswith("hf:"):
        repo_id = source[len("hf:") :]
        if not repo_id:
            raise ValueError("Empty HuggingFace repository ID after 'hf:'")
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset(repo_id, name=config, split=split, streaming=streaming)
        for row in ds:
            yield _extract_text(row, text_field)
        return

    raise ValueError(
        f"Invalid --source {source!r}; expected 'hf:<repo_id>', 'local:<path>', or 'synthetic'"
    )


def prepare_shards(
    *,
    source: str,
    tokenizer_spec: str,
    out_dir: Path,
    config: str | None = None,
    split: str = "train",
    text_field: str | None = None,
    streaming: bool = False,
    max_tokens: int | None = None,
    val_ratio: float = DEFAULT_VAL_RATIO,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    seq_len: int = DEFAULT_SEQ_LEN,
    eos_id: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"--val-ratio must be strictly between 0 and 1, got {val_ratio}")
    if shard_tokens <= 0:
        raise ValueError(f"--shard-tokens must be positive, got {shard_tokens}")
    if seq_len <= 0:
        raise ValueError(f"--seq-len must be positive, got {seq_len}")
    min_split_tokens = seq_len + 1
    if source == "synthetic" and max_tokens is None:
        max_tokens = max(DEFAULT_SYNTHETIC_MAX_TOKENS, 4 * min_split_tokens)
        print(
            f"[prepare_shards] --source synthetic without --max-tokens; "
            f"defaulting to finite limit max_tokens={max_tokens}",
            file=sys.stderr,
        )
    if max_tokens is not None and max_tokens < 2 * min_split_tokens:
        raise ValueError(
            f"--max-tokens ({max_tokens}) must be >= 2 * (seq_len + 1) = {2 * min_split_tokens} "
            "so both train and val contain at least one window"
        )
    if shard_tokens < min_split_tokens:
        raise ValueError(
            f"--shard-tokens ({shard_tokens}) must be >= seq_len + 1 ({min_split_tokens})"
        )

    tokenizer = load_tokenizer(tokenizer_spec, eos_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Write into a fresh staging directory and swap into place so stale shard_*.bin files
    # from earlier generations can never contaminate train/ or val/.
    staging_dir = Path(tempfile.mkdtemp(prefix=".zeller_staging_", dir=out_dir))
    old_dirs: list[Path] = []
    try:
        train_writer = RollingShardWriter(staging_dir, "train", shard_tokens, min_split_tokens)
        val_writer = RollingShardWriter(staging_dir, "val", shard_tokens, min_split_tokens)

        target_val: int | None = None
        target_train: int | None = None
        if max_tokens is not None:
            raw_val = round(max_tokens * val_ratio)
            target_val = min(max(raw_val, min_split_tokens), max_tokens - min_split_tokens)
            target_train = max_tokens - target_val

        eos_arr = (
            np.array([tokenizer.eos_id], dtype=np.dtype("<u4"))
            if tokenizer.eos_id is not None
            else None
        )

        docs_processed = 0
        total_written = 0
        for text in _iter_source_docs(
            source,
            config=config,
            split=split,
            text_field=text_field,
            streaming=streaming,
            seed=seed,
        ):
            if max_tokens is not None and total_written >= max_tokens:
                break
            if not text:
                continue
            toks = tokenizer.encode(text)
            if eos_arr is not None:
                toks = np.concatenate([toks, eos_arr])
            if toks.size == 0:
                continue
            if max_tokens is not None:
                remaining = max_tokens - total_written
                if int(toks.size) > remaining:
                    toks = toks[:remaining]

            docs_processed += 1
            if target_val is not None and target_train is not None:
                pos = 0
                n = int(toks.size)
                while pos < n:
                    need_val = target_val - val_writer.total_tokens
                    need_train = target_train - train_writer.total_tokens
                    if need_val <= 0:
                        take = min(need_train, n - pos)
                        train_writer.write(toks[pos : pos + take])
                        total_written += take
                        pos += take
                    elif need_train <= 0:
                        take = min(need_val, n - pos)
                        val_writer.write(toks[pos : pos + take])
                        total_written += take
                        pos += take
                    else:
                        # Interleave proportionally while respecting exact train/val targets.
                        cur_val_frac = (
                            val_writer.total_tokens / total_written if total_written > 0 else 1.0
                        )
                        if cur_val_frac < val_ratio and train_writer.total_tokens >= min_split_tokens:
                            take = min(need_val, n - pos)
                            val_writer.write(toks[pos : pos + take])
                        else:
                            take = min(need_train, n - pos)
                            train_writer.write(toks[pos : pos + take])
                        total_written += take
                        pos += take
            else:
                cur_val_frac = val_writer.total_tokens / total_written if total_written > 0 else 1.0
                if cur_val_frac < val_ratio and train_writer.total_tokens >= min_split_tokens:
                    val_writer.write(toks)
                else:
                    train_writer.write(toks)
                total_written += int(toks.size)

        if total_written < 2 * min_split_tokens:
            raise ValueError(
                f"Source produced only {total_written} tokens; need at least {2 * min_split_tokens} "
                f"for seq_len={seq_len} (train + val)"
            )

        # Guarantee minimum `seq_len + 1` tokens in val even on tiny or single-document sources.
        if val_writer.total_tokens < min_split_tokens:
            needed = min_split_tokens - val_writer.total_tokens
            if train_writer.total_tokens - needed < min_split_tokens:
                raise ValueError("Insufficient train tokens to rebalance validation split")
            moved = train_writer.pop_tail_tokens(needed)
            val_writer.write(moved)

        if train_writer.total_tokens < min_split_tokens:
            needed = min_split_tokens - train_writer.total_tokens
            if val_writer.total_tokens - needed < min_split_tokens:
                raise ValueError("Insufficient val tokens to rebalance train split")
            moved = val_writer.pop_tail_tokens(needed)
            train_writer.write(moved)

        train_shards = train_writer.finalize()
        val_shards = val_writer.finalize()

        manifest: dict[str, Any] = {
            "version": 1,
            "source": source,
            "config": config,
            "split": split,
            "text_field": text_field if text_field is not None else DEFAULT_TEXT_FIELD,
            "tokenizer": tokenizer.name,
            "vocab_size": tokenizer.vocab_size,
            "eos_id": tokenizer.eos_id,
            "dtype": "uint32_le",
            "seq_len": seq_len,
            "shard_tokens": shard_tokens,
            "val_ratio": val_ratio,
            "total_tokens": train_writer.total_tokens + val_writer.total_tokens,
            "train_tokens": train_writer.total_tokens,
            "val_tokens": val_writer.total_tokens,
            "documents_processed": docs_processed,
            "seed": seed,
            "train": [s.to_manifest() for s in train_shards],
            "val": [s.to_manifest() for s in val_shards],
        }

        # Atomically replace train/ and val/ directories, removing any stale shards.
        for split_name in ("train", "val"):
            src_split = staging_dir / split_name
            dst_split = out_dir / split_name
            if dst_split.exists():
                backup = out_dir / f".zeller_old_{split_name}_{os.getpid()}_{random.randint(0, 1_000_000)}"
                os.rename(dst_split, backup)
                old_dirs.append(backup)
            os.rename(src_split, dst_split)

        manifest_path = out_dir / "manifest.json"
        tmp_manifest = out_dir / "manifest.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
    finally:
        for old_dir in old_dirs:
            shutil.rmtree(old_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)

    _verify_output(out_dir, manifest)
    return manifest


def _verify_output(out_dir: Path, manifest: dict[str, Any]) -> None:
    loaded = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert loaded == manifest, "manifest.json roundtrip mismatch"
    vocab_size = int(loaded["vocab_size"])
    min_tokens = int(loaded["seq_len"]) + 1

    root_extras = sorted(p.name for p in out_dir.glob("shard_*.bin"))
    assert not root_extras, f"unexpected unmanifested root shards in {out_dir}: {root_extras}"

    for split_name in ("train", "val"):
        entries = loaded[split_name]
        assert entries, f"{split_name} produced no shards"
        expected_names = {Path(entry["path"]).name for entry in entries}
        actual_names = {p.name for p in (out_dir / split_name).glob("shard_*.bin")}
        extras = sorted(actual_names - expected_names)
        assert not extras, f"stale unmanifested {split_name} shards on disk: {extras}"
        missing = sorted(expected_names - actual_names)
        assert not missing, f"missing manifested {split_name} shards on disk: {missing}"
        split_tokens = 0
        for entry in entries:
            shard_path = out_dir / entry["path"]
            assert shard_path.is_file(), f"missing shard {shard_path}"
            raw = shard_path.read_bytes()
            assert len(raw) % 4 == 0, f"unaligned shard byte length: {len(raw)}"
            assert len(raw) == entry["bytes"], "manifest byte length mismatch"
            assert _sha256_file(shard_path) == entry["sha256"], f"SHA-256 mismatch: {shard_path}"
            tokens = np.frombuffer(raw, dtype=np.dtype("<u4"))
            assert int(tokens.size) == entry["tokens"], "manifest token count mismatch"
            assert int(tokens.size) >= min_tokens, (
                f"shard {shard_path} has {tokens.size} tokens < min {min_tokens}"
            )
            assert int(tokens.max()) < vocab_size, (
                f"token ID {int(tokens.max())} >= vocab_size {vocab_size}"
            )
            split_tokens += int(tokens.size)
        assert split_tokens == loaded[f"{split_name}_tokens"], f"{split_name} total mismatch"
    assert loaded["train_tokens"] + loaded["val_tokens"] == loaded["total_tokens"]


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="zeller_shards_selftest_") as tmp:
        tmp_path = Path(tmp)

        # 1. Multi-shard synthetic test with explicit EOS token.
        syn_dir = tmp_path / "synthetic"
        syn_manifest = prepare_shards(
            source="synthetic",
            tokenizer_spec="byte",
            out_dir=syn_dir,
            max_tokens=4096,
            val_ratio=0.02,
            shard_tokens=1024,
            seq_len=64,
            eos_id=0,
            seed=123,
        )
        _verify_output(syn_dir, syn_manifest)
        assert syn_manifest["total_tokens"] == 4096
        assert syn_manifest["val_tokens"] >= 65
        assert len(syn_manifest["train"]) >= 3
        assert (syn_dir / "train" / "shard_00000.bin").is_file()
        assert (syn_dir / "val" / "shard_00000.bin").is_file()

        # 2. Local single-document .txt test (exercises val rebalance carve-out).
        txt_file = tmp_path / "sample.txt"
        txt_file.write_text("Zeller shard self-test! " * 200, encoding="utf-8")
        txt_dir = tmp_path / "local_txt"
        txt_manifest = prepare_shards(
            source=f"local:{txt_file}",
            tokenizer_spec="byte",
            out_dir=txt_dir,
            val_ratio=0.05,
            shard_tokens=2048,
            seq_len=64,
        )
        _verify_output(txt_dir, txt_manifest)

        # 3. Local .jsonl test with explicit --text-field and trailing-shard merge.
        jsonl_file = tmp_path / "sample.jsonl"
        rows = [json.dumps({"body": f"Row {i}: x^2 + {i} = {(i + 1) ** 2}\n"}) for i in range(60)]
        jsonl_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
        jsonl_dir = tmp_path / "local_jsonl"
        jsonl_manifest = prepare_shards(
            source=f"local:{jsonl_file}",
            tokenizer_spec="byte",
            out_dir=jsonl_dir,
            text_field="body",
            val_ratio=0.1,
            shard_tokens=512,
            seq_len=32,
        )
        _verify_output(jsonl_dir, jsonl_manifest)

        # 4. Stale-shard protection: shorter regeneration into the same out_dir must leave zero old shards.
        reuse_dir = tmp_path / "reuse"
        long_manifest = prepare_shards(
            source="synthetic",
            tokenizer_spec="byte",
            out_dir=reuse_dir,
            max_tokens=4096,
            val_ratio=0.25,
            shard_tokens=256,
            seq_len=32,
            seed=7,
        )
        _verify_output(reuse_dir, long_manifest)
        assert len(long_manifest["train"]) > 2
        short_manifest = prepare_shards(
            source="synthetic",
            tokenizer_spec="byte",
            out_dir=reuse_dir,
            max_tokens=512,
            val_ratio=0.25,
            shard_tokens=256,
            seq_len=32,
            seed=8,
        )
        _verify_output(reuse_dir, short_manifest)
        train_files = sorted(p.name for p in (reuse_dir / "train").glob("shard_*.bin"))
        val_files = sorted(p.name for p in (reuse_dir / "val").glob("shard_*.bin"))
        assert train_files == [Path(e["path"]).name for e in short_manifest["train"]]
        assert val_files == [Path(e["path"]).name for e in short_manifest["val"]]

        # 5. Synthetic mode without explicit max_tokens must terminate using finite default guard.
        default_syn_dir = tmp_path / "default_syn"
        default_syn_manifest = prepare_shards(
            source="synthetic",
            tokenizer_spec="byte",
            out_dir=default_syn_dir,
            max_tokens=None,
            val_ratio=0.1,
            shard_tokens=16384,
            seq_len=64,
            seed=9,
        )
        _verify_output(default_syn_dir, default_syn_manifest)
        assert default_syn_manifest["total_tokens"] == DEFAULT_SYNTHETIC_MAX_TOKENS

    print(
        f"PASS: prepare_shards self-test "
        f"(synthetic={syn_manifest['total_tokens']} toks, "
        f"train_shards={len(syn_manifest['train'])}, "
        f"val_shards={len(syn_manifest['val'])}, "
        f"local_txt={txt_manifest['total_tokens']} toks, "
        f"local_jsonl={jsonl_manifest['total_tokens']} toks, "
        f"stale_swap={short_manifest['total_tokens']} toks, "
        f"default_syn={default_syn_manifest['total_tokens']} toks)"
    )


def _parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean (0/1/true/false), got {value!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build sharded little-endian uint32 .bin token shards for Zeller."
    )
    parser.add_argument(
        "--source",
        help="Input source: 'hf:<repo_id>', 'local:<path>', or 'synthetic'.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Alias for '--source synthetic' for offline smoke tests.",
    )
    parser.add_argument("--config", default=None, help="Optional HuggingFace dataset config name.")
    parser.add_argument("--split", default="train", help="Dataset split (default: train).")
    parser.add_argument(
        "--text-field",
        default=None,
        help="Text column/field name (auto-detected if omitted).",
    )
    parser.add_argument(
        "--streaming",
        nargs="?",
        const=True,
        default=False,
        type=_parse_bool,
        help="Enable HF streaming mode (e.g. '--streaming 1' or '--streaming').",
    )
    parser.add_argument(
        "--tokenizer",
        default="byte",
        help="HF tokenizer ID/path, local tokenizer.json, or 'byte' (default: byte).",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output shard directory.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional cap on total tokens written across train + val.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help=f"Validation token fraction (default: {DEFAULT_VAL_RATIO}).",
    )
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=DEFAULT_SHARD_TOKENS,
        help=f"Tokens per .bin shard (default: {DEFAULT_SHARD_TOKENS} = 16 MiB).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=DEFAULT_SEQ_LEN,
        help=f"Target sequence length; guarantees >= seq_len + 1 tokens per shard (default: {DEFAULT_SEQ_LEN}).",
    )
    parser.add_argument(
        "--eos-id",
        type=int,
        default=None,
        help="EOS token ID appended between documents (auto-resolved from HF tokenizer when available).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for synthetic data generation.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Generate temporary synthetic/local shards, verify alignment & SHA-256, and clean up.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    source = "synthetic" if args.synthetic else args.source
    if not source:
        parser.error("Provide --source (hf:..., local:..., synthetic) or --synthetic or --self-test")
    if args.out_dir is None:
        parser.error("--out-dir is required unless --self-test is set")

    manifest = prepare_shards(
        source=source,
        tokenizer_spec=args.tokenizer,
        out_dir=args.out_dir,
        config=args.config,
        split=args.split,
        text_field=args.text_field,
        streaming=bool(args.streaming),
        max_tokens=args.max_tokens,
        val_ratio=args.val_ratio,
        shard_tokens=args.shard_tokens,
        seq_len=args.seq_len,
        eos_id=args.eos_id,
        seed=args.seed,
    )
    print(
        f"Wrote {manifest['total_tokens']} tokens "
        f"(train={manifest['train_tokens']} in {len(manifest['train'])} shards, "
        f"val={manifest['val_tokens']} in {len(manifest['val'])} shards) "
        f"to {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
