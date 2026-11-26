# LingBot-Map 2.0 for Pinokio

[![Install with Pinokio](https://badges.pinokio.co/install.svg)](https://pinokio.co/resolve?url=https://github.com/cocktailpeanut/lingbot-map-v2.pinokio)

Turn a video or a set of overlapping photos into a 3D point cloud on your computer. The viewer opens with **Courthouse**, a reconstructed example you can explore immediately. You can also create a scene from your own footage, switch between scenes and export the geometry as a GLB.

![The Courthouse point cloud in the running viewer, with the source photograph on the right and the scene selector above](docs/images/courthouse-viewer.webp)

## Open the viewer

1. Click **Install**. Pinokio sets up Python 3.11 and the Courthouse example. On supported hardware it also downloads and verifies the 4.63 GB model.
2. Click **Start**. A normal launch opens Courthouse automatically. If the workspace is already running, click **Open 3D viewer**.
3. Drag across the point cloud to orbit and scroll to zoom. The **Current Frame** preview shows the photograph corresponding to the playback position.

## Create a scene from photos or video

Drop media onto the viewer or choose **Add photos or video**. Use one of these inputs per reconstruction.

| Input | What to provide |
| --- | --- |
| Video | One clip with at least 8 readable frames. MP4, MOV, M4V, AVI, MKV and WebM are accepted. The launcher samples up to 48 frames evenly across the clip. |
| Photos | At least 8 overlapping JPG or PNG images of the same place from different positions. Give each file a distinct name. The launcher reads them in natural filename order, so `2.jpg` comes before `10.jpg`. |

The status line shows reconstruction progress. When the job finishes, the viewer opens the result and adds it to the **Scene** menu. You can create another scene or return to an earlier one from the same window.

To try another location, download an image sequence from [Robbyant’s example dataset](https://huggingface.co/datasets/robbyant/lingbot-map-v2-examples) and add its photos to the viewer.

![The Courthouse walk video after reconstruction, with the resulting scene selected and frame playback controls visible](docs/images/video-result.webp)

## Reopen or export a scene

- **Reopen a previous run.** Choose it in **Scene**. To open a run created elsewhere, click **Open saved scene** and enter the prediction folder on the computer running Pinokio. A LingBot scene consists of a completed, depth-enabled `manifest.json`, the `.npz` files it lists and the original images at the paths recorded in the manifest.
- **Inspect one frame.** Choose **4D (Only Show Current Frame)**. Under **Playback**, turn off **Playing** and use **Train Step** or **Next Step**. Choose **3D (Show All Frames)** to return to the accumulated point cloud.
- **Export the point cloud.** In the **Export GLB** panel, choose an **Output Path** and click **Export GLB**. The default **Points** export includes the cameras and their trajectory. For the point cloud alone, clear **Include Cameras**. The **Status** field shows the saved filename and point count.

The default export path is `app/export.glb` inside the launcher. Use an absolute output path outside `app/` to keep the export through a Reset.

<details>
<summary>See the settings for the Courthouse point-cloud export</summary>

![Export GLB in Points mode with Include Cameras and Show Trajectory selected. The status shows a successful Courthouse export.](docs/images/export-glb.webp)

</details>

## Model and hardware

The launcher uses Robbyant’s **LingBot-Map 2.0 Geometric Streaming Base Model**, the public checkpoint that reconstructs a scene frame by frame. The **Refine** step described in the 2.0 announcement can revisit earlier geometry to correct drift. Robbyant’s released checkpoint supports streaming reconstruction only. [Upstream release](https://github.com/Robbyant/lingbot-map-v2#-model-download) · [Model weights and license](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)

| Hardware | Capabilities |
| --- | --- |
| Apple Silicon with Metal | Photo and video reconstruction with the released weights and a launcher-supplied PyTorch Metal adapter. It processes frames at 256 × 144 in FP32. |
| Windows x64 with a native BF16 NVIDIA GPU and a CUDA 12.8-compatible driver | Runs directly on Windows using PyTorch CUDA attention at 512 × 288. Verified on a Shadow PC with an RTX A4500 using a 12-frame MP4 and a 12-photo sequence. WSL is unnecessary. |
| Linux with a native BF16 NVIDIA GPU and a CUDA 12.8-compatible driver | Photo and video reconstruction with upstream CUDA and FlashInfer at the checkpoint’s 512 × 288 resolution. |
| Other hardware with the viewer dependencies available | Courthouse, the scene library, and saved LingBot predictions. |

Install clones the upstream repository into `app/` and copies the launcher's workspace and platform adapters into `app/pinokio_ui/`. All reconstruction paths use the same official weights. After installation, viewing and reconstruction run locally.

The bundled example uses twelve Courthouse photos, frames 0 through 33 at intervals of three. Its geometry was generated with the released weights on Apple Metal. Install verifies the source photos against the upstream example manifest. The walkthrough screenshots use the same public imagery. [Courthouse images](https://github.com/Robbyant/lingbot-map/tree/b9dd1b1de535e6d36e777fb42b8433c781bfd783/example/courthouse) · [Dataset attribution](https://github.com/Robbyant/lingbot-map-v2/tree/main/example)

## Storage, updates and reset

The launcher keeps the photos or extracted video frames and the resulting predictions under `scenes/`. It discards the uploaded video copy after extracting frames. Imported prediction folders stay in their original locations.

**Update** refreshes the launcher’s tracking branch when configured, pulls the upstream app and reruns installation. **Reset** removes `app/`, including its environment, example, model weights and any exports saved there. Scenes in `scenes/` survive Reset and appear again after installation.

## Programmatic use

Set `LINGBOT_URL` to the workspace URL printed in the Start terminal. `GET /api/state` returns the scene library, available reconstruction capability and current job. Submit media to `POST /api/upload` using multipart field `media` for each file. A successful submission returns HTTP 202 and a job ID. Poll the state until the matching job reports `complete` or `failed`. The scene ID equals the job ID. Requests that make changes require the `X-Lingbot-Request: 1` header.

### curl

```sh
curl -fsS "$LINGBOT_URL/api/state"
curl -fsS -H 'X-Lingbot-Request: 1' -F 'media=@walkthrough.mp4' "$LINGBOT_URL/api/upload"
```

### JavaScript

Upload the photos selected in a browser file input on the workspace origin.

```js
async function reconstruct(files) {
  const body = new FormData()
  for (const file of files) body.append("media", file)
  const response = await fetch("/api/upload", {
    method: "POST", headers: { "X-Lingbot-Request": "1" }, body
  })
  if (!response.ok) throw new Error(await response.text())
  return response.json()
}
```

### Python

Open a saved scene from a folder on the machine running Pinokio.

```python
import json
import os
from urllib.request import Request, urlopen

request = Request(
    os.environ["LINGBOT_URL"] + "/api/import",
    data=json.dumps({"path": "/absolute/path/to/predictions"}).encode(),
    headers={"Content-Type": "application/json", "X-Lingbot-Request": "1"},
)
with urlopen(request) as response:
    print(json.load(response)["id"])
```

For an unattended launch, pass a saved prediction folder directly or pass `--mode=reconstruct` with an image directory.

```sh
pterm start start.js -- "--folder=/data/my saved scene"
pterm start start.js -- --mode=reconstruct "--folder=/data/my photos"
```

## License and credits

The original Pinokio launcher code is available under the [MIT License](LICENSE). Robbyant licenses its original LingBot-Map 2.0 code and model weights under [CC BY-NC 4.0](https://github.com/Robbyant/lingbot-map-v2/blob/main/LICENSE.txt). The launcher icon is Robbyant’s logo. The Courthouse example and screenshots use imagery from the [upstream example collection](https://github.com/Robbyant/lingbot-map-v2/tree/main/example).
