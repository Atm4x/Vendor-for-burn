"""Export the publisher's pinned Fish Speech 1.5 weights for Windows releases."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

REVISION = "275a984d33c33659e39eed41ff5bcd6e67517f4c"
SOURCE = f"https://huggingface.co/fishaudio/fish-speech-1.5/resolve/{REVISION}/"
RELEASE = "https://github.com/Atm4x/Vendor-for-burn/releases/download/native-workers-v1.0.0/"
LICENSE = "CC-BY-NC-SA-4.0"
DOWNLOADS = {
    "config.json": (697, "a664db2371b8d3eb1e8caba60b3c4e13c6b82f1192df3f7fa8089141124e521b"),
    "tokenizer.tiktoken": (1698810, "065011318f0534795a6479fb9640d05ae308eae6a4b590c7c48f71e472bc8dbc"),
    "model.pth": (1275908030, "918dc960372cc1b77bbafb14c48ef7a1634ecf75d4eb85b78607223b780d6001"),
    "firefly-gan-vq-fsq-8x1024-21hz-generator.pth": (
        188518579, "01b81dbf753224a156c3fe139b88bf0b9a0f54b11bee864f95e66511c3ccd754"
    ),
}


def describe(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return path.stat().st_size, digest


def download(name, directory):
    size, expected = DOWNLOADS[name]
    target = directory / name
    with urllib.request.urlopen(SOURCE + name, timeout=60) as response, target.open("xb") as file:
        remaining = size
        while chunk := response.read(1024 * 1024):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError(f"Oversized publisher artifact: {name}")
            file.write(chunk)
    if describe(target) != (size, expected):
        raise ValueError(f"Unexpected publisher artifact: {name}")
    return target


def artifact(role, path, url, size, digest):
    return {
        "role": role.replace("-", "_"),
        "argument": f"--{role}",
        "path": path,
        "url": url,
        "size_bytes": size,
        "sha256": digest,
    }


def plan_for_export(exported, firefly_config, assets):
    def public_artifact(role, name):
        return artifact(role, f"semantic/{name}", SOURCE + name, *DOWNLOADS[name])

    def release_artifact(role, source, path):
        size, digest = describe(source)
        name = f"fish-speech-1.5-model-{digest[:16]}-{role}{source.suffix}"
        shutil.move(source, assets / name)
        return artifact(role, path, RELEASE + name, size, digest)

    return {"schema_version": 1, "models": [{
        "model_id": "fish_speech_1_5",
        "service": "tts",
        "source_revision": REVISION,
        "launch_arguments": [],
        "downloads": [
            public_artifact("semantic-config", "config.json"),
            public_artifact("semantic-tokenizer", "tokenizer.tiktoken"),
            release_artifact("semantic-manifest", exported / "semantic/manifest.json", "semantic/manifest.json"),
            release_artifact("semantic-weights", exported / "semantic/semantic.safetensors", "semantic/semantic.safetensors"),
            release_artifact("firefly-config", firefly_config, "firefly/config.json"),
            release_artifact("firefly-manifest", exported / "firefly/manifest.json", "firefly/manifest.json"),
            release_artifact("firefly-weights", exported / "firefly/firefly.safetensors", "firefly/firefly.safetensors"),
        ],
    }]}


def main():
    from export_checkpoint import export

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir()
    config = download("config.json", args.scratch)
    semantic = download("model.pth", args.scratch)
    firefly = download("firefly-gan-vq-fsq-8x1024-21hz-generator.pth", args.scratch)
    firefly_config = args.scratch / "firefly-config.json"
    reference = Path(__file__).resolve().parents[1] / "tests/fixtures/firefly_1_5.json"
    shutil.copyfile(reference, firefly_config)
    export(semantic, config, args.scratch / "semantic", "semantic", LICENSE)
    export(firefly, firefly_config, args.scratch / "firefly", "firefly", LICENSE)
    plan = plan_for_export(args.scratch, firefly_config, args.assets)
    (args.package / "install-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (args.package / "FISH-SPEECH-WEIGHTS-NOTICE.txt").write_text(
        "Fish Speech 1.5 weights by Fish Audio. Tensor serialization and normalization were "
        "changed for this worker. The derived weights are under CC-BY-NC-SA-4.0.\n"
        f"Source: https://huggingface.co/fishaudio/fish-speech-1.5/tree/{REVISION}\n"
        "License: https://creativecommons.org/licenses/by-nc-sa/4.0/\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
