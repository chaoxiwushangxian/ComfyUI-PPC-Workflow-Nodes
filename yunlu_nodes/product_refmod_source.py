"""Bind ordered original files to the worker's decoded image tensors."""
import hashlib
import json
import os
from pathlib import Path

from . import product_refmod_asset as asset


IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}


MAX_MEDIA_BYTES = 64 * 1024 * 1024


def _read_media(path, binding):
    info = asset._no_link(path)
    if info.st_size != binding["bytes"] or not path.is_file():
        raise ValueError("Media file differs from its exact upload binding")
    flags = os.O_RDONLY | getattr(os,"O_BINARY",0) | getattr(os,"O_NOFOLLOW",0)
    with os.fdopen(os.open(path,flags),"rb") as stream:
        if os.fstat(stream.fileno()).st_size != binding["bytes"]:
            raise ValueError("Opened media differs from binding")
        raw = stream.read(binding["bytes"]+1)
    if len(raw) != binding["bytes"] or hashlib.sha256(raw).hexdigest() != binding["sha256"]:
        raise ValueError("Media SHA256 mismatch")
    return raw


def verify_product_photo_sources(scope, images, source_bindings_json):
    """Bind original bytes and the deployed native decoder, not a local pixel ABI.

    The API graph must connect the same ordered eight upload filenames. Each
    SHA-verified byte snapshot is decoded privately with that worker's actual
    LoadImage class and compared with its connected IMAGE. No file search or
    image rewriting can replace a source that fails its original digest.
    """
    import folder_paths
    import nodes
    import torch
    bindings = json.loads(source_bindings_json)
    if bindings == []:
        return []  # Manual IMAGE-port mode; API backend must provide bindings.
    if type(bindings) is not list or len(bindings) != len(images) or not 1 <= len(images) <= 8:
        raise ValueError("Exactly the selected 1..8 ordered original-source bindings are required")
    input_root = Path(folder_paths.get_input_directory()).resolve(strict=True)
    seen, receipts = set(), []
    for index, (binding, image) in enumerate(zip(bindings, images), 1):
        if type(binding) is not dict or set(binding) != {"filename","sha256","bytes"}:
            raise ValueError("An original-source binding requires filename, sha256, bytes")
        name = binding["filename"]
        if type(name) is not str or name in seen or Path(name).suffix.lower() not in IMAGE_EXT:
            raise ValueError("Distinct exact uploaded image filenames are required")
        if type(binding["bytes"]) is not int or not 1 <= binding["bytes"] <= MAX_MEDIA_BYTES:
            raise ValueError("Original source exceeds this candidate's file-size contract")
        seen.add(name)
        raw = _read_media(asset._contained(input_root, name), binding)
        snapshot = asset._contained(scope.checked(), f"source_{index:02d}_" + binding["sha256"] + Path(name).suffix.lower(), exists=False)
        with snapshot.open("xb") as out:
            out.write(raw)
        selector = snapshot.relative_to(scope.output_root).as_posix() + " [output]"
        loader_class = nodes.NODE_CLASS_MAPPINGS["LoadImage"]
        loader = loader_class()
        decoded = getattr(loader, loader_class.FUNCTION)(selector)[0]
        if not isinstance(image, torch.Tensor) or not isinstance(decoded, torch.Tensor) or image.dtype != decoded.dtype or image.shape != decoded.shape or not torch.equal(image.detach().cpu(), decoded.detach().cpu()):
            raise ValueError(f"Photo {index} IMAGE differs from its verified original bytes")
        receipts.append({"index":index,"filename":name,"sha256":binding["sha256"],"bytes":len(raw),
                         "deployed_decoder_matches_connected_image":True,
                         "decoded_pixel_sha256":hashlib.sha256(decoded.detach().cpu().contiguous().numpy().tobytes()).hexdigest()})
    return receipts
