"""Install the exact RGB frames used to generate the bundled Courthouse geometry."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/Robbyant/lingbot-map/b9dd1b1de535e6d36e777fb42b8433c781bfd783/example/"
HERE = Path(__file__).resolve().parent


def main():
    manifest = json.loads((HERE.parent / "example/manifest.json").read_text())
    scene = next(scene for scene in manifest["scenes"] if scene["name"] == "courthouse")
    output = HERE / "example"
    images = []
    for item in scene["files"][:36:3]:
        image = output / Path(item["file"]).name
        if not image.exists() or hashlib.sha256(image.read_bytes()).hexdigest() != item["sha256"]:
            with urlopen(BASE + item["file"], timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Checksum mismatch for {image.name}")
            image.write_bytes(data)
        images.append(str(image))
    metadata = dict(status="complete", depth_enabled=True, input_wh=[256, 144],
                    image_paths=images, completed_outputs=["courthouse.npz"])
    (output / "manifest.json").write_text(json.dumps(metadata))
    from demo import load_saved_predictions
    load_saved_predictions(output)
    print("Courthouse example ready.", flush=True)


if __name__ == "__main__":
    main()
