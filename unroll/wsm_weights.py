import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

HX = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "run.sh").exists() and (p / "unroll" / "winding").is_dir()
)
REPO = "scrollprize/winding_surface_model"
REVISION = "dcd02fe36a8dcc9bdda35c8b0b70106681e73992"
FILE = "atlas_joint_192_v4_step9000.pt"
SHA256 = "812916b7b79d3755b71c7185bc6e80f5b454dcc01baed17cad4da55a0db8afb9"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE}"
OUT_NAME = "wsm-v4.safetensors"


def library_root():
    env = os.getenv("HERCULEX_LIBRARY") or os.getenv("HERCULEX_DISC_PCIE")
    if env:
        return Path(env)
    return Path(
        subprocess.check_output(
            [str(HX / "run.sh"), "paths", "library"], cwd=HX, text=True
        ).strip()
    )


def default_path():
    return library_root() / "weights" / "surface" / OUT_NAME


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_key(k):
    k = k.replace("_orig_mod.", "")
    return k[7:] if k.startswith("module.") else k


def extract_wsm_state(src):
    import torch

    ck = torch.load(src, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and ("model" in ck or "ema" in ck):
        merged = {}
        for part in ("model", "ema"):
            if isinstance(ck.get(part), dict):
                for k, v in ck[part].items():
                    merged[_clean_key(k)] = v
    else:
        merged = {_clean_key(k): v for k, v in ck.items()}
    skip = {
        "winding.atlas.backbone.mask_token",
        "winding.atlas.backbone.local_cls_norm.weight",
        "winding.atlas.backbone.local_cls_norm.bias",
    }
    out = {}
    for k, v in merged.items():
        if ".all_modules." in k or k in skip:
            continue
        out[k] = v.detach().cpu().contiguous()
    if "uv_query" not in out or not any(k.startswith("winding.") for k in out):
        raise ValueError(f"incomplete WSM checkpoint (missing winding or mesh decoder): {src}")
    return out


def has_mesh_weights(path):
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with p.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return False
            hlen = struct.unpack("<Q", raw_len)[0]
            if hlen > 64 << 20:
                return False
            meta = json.loads(f.read(hlen))
    except (OSError, ValueError):
        return False
    return "uv_query" in meta and "winding.atlas.decoder.band.weight" in meta


def save_safetensors(state, dst):
    import torch

    header = {}
    chunks = []
    offset = 0
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        keep_f32 = (
            t.ndim < 2
            or "rope_embed." in k
            or k
            in (
                "uv_query",
                "winding.atlas.backbone.cls_token",
                "winding.atlas.backbone.reg_token",
            )
            or k.endswith(".null_kv")
            or k.startswith(("coarse_delta.", "coarse_valid.", "refine_delta.", "refine_valid."))
        )
        if t.is_floating_point() and not keep_f32:
            raw = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            dtype = "BF16"
        else:
            raw = t.to(torch.float32).numpy().tobytes()
            dtype = "F32"
        end = offset + len(raw)
        header[k] = {"dtype": dtype, "shape": list(t.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    head = json.dumps(header, separators=(",", ":")).encode()
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f"{dst.name}.{os.getpid()}.part")
    try:
        with part.open("wb") as f:
            f.write(struct.pack("<Q", len(head)))
            f.write(head)
            for c in chunks:
                f.write(c)
        os.replace(part, dst)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    return dst


def load_safetensors(path):
    import torch

    raw = Path(path).read_bytes()
    hlen = struct.unpack_from("<Q", raw, 0)[0]
    meta = json.loads(raw[8 : 8 + hlen])
    base = 8 + hlen
    out = {}
    for k, info in meta.items():
        if k == "__metadata__":
            continue
        s, e = info["data_offsets"]
        buf = memoryview(raw)[base + s : base + e]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        if dt == "BF16":
            arr = np.frombuffer(buf, dtype=np.uint16).copy()
            t = torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
        elif dt == "F16":
            t = torch.from_numpy(np.frombuffer(buf, dtype=np.float16).copy()).reshape(shape)
        elif dt == "F32":
            t = torch.from_numpy(np.frombuffer(buf, dtype=np.float32).copy()).reshape(shape)
        else:
            raise ValueError(f"unsupported safetensors dtype {dt} for {k}")
        out[k] = t
    return out


def export_checkpoint(src, dst=None, verify_sha=False):
    dst = Path(dst) if dst else default_path()
    if verify_sha and sha256_file(src) != SHA256:
        raise ValueError(f"{src} does not match expected sha256 {SHA256}")
    return save_safetensors(extract_wsm_state(src), dst)


def _cached_hf():
    home = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cand = (
        home
        / "hub"
        / f"models--{REPO.replace('/', '--')}"
        / "snapshots"
        / REVISION
        / FILE
    )
    return cand if cand.is_file() else None


def resolve_weights(path=None, fetch=True):
    explicit = path or os.getenv("UNROLL_WSM_WEIGHTS")
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"WSM weights not found: {p}")
    dst = default_path()
    if has_mesh_weights(dst):
        return dst
    if not fetch:
        return dst
    cached = _cached_hf()
    if cached is not None:
        return export_checkpoint(cached, dst, verify_sha=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".pt", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        print(f"fetching {URL}", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as r, tmp.open("wb") as out:
            h = hashlib.sha256()
            for chunk in iter(lambda: r.read(4 << 20), b""):
                out.write(chunk)
                h.update(chunk)
        if h.hexdigest() != SHA256:
            raise ValueError(f"WSM download sha256 mismatch: {h.hexdigest()}")
        return export_checkpoint(tmp, dst, verify_sha=False)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    args = sys.argv[1:]
    if not args or args[0] == "fetch":
        p = resolve_weights(fetch=True)
        print(f"WSM v4 ready: {p}")
        return
    if args[0] == "import" and len(args) == 2:
        src = Path(args[1])
        dst = default_path()
        if src.suffix == ".safetensors":
            if not has_mesh_weights(src):
                raise ValueError(f"safetensors missing WSM mesh decoder weights: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(f"{dst.name}.{os.getpid()}.part")
            part.write_bytes(src.read_bytes())
            os.replace(part, dst)
        else:
            export_checkpoint(src, dst, verify_sha=False)
        print(f"WSM v4 ready: {dst}")
        return
    if args[0] == "status":
        p = default_path()
        state = "ready" if has_mesh_weights(p) else ("stale" if p.is_file() else "missing")
        print(f"{'WSM v4 (CUDA winding + mesh)':36s} {state:8s} {p}")
        return
    sys.exit("Usage: ./run.sh weights fetch wsm | import wsm FILE | status")


if __name__ == "__main__":
    main()
