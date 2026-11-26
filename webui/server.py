"""Local scene library and media import for the upstream LingBot viewer."""
import argparse
import asyncio
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from aiohttp import ClientSession, WSMsgType, web
from PIL import Image
from lingbot_map2.utils.load_fn import image_paths

UI = Path(__file__).resolve().parent
APP = UI.parent
LIBRARY = APP.parent / "scenes"
PHOTOS = {".png", ".jpg", ".jpeg"}
VIDEOS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def new_scene():
    directory = LIBRARY / uuid.uuid4().hex
    directory.mkdir(parents=True)
    return directory


def save_scene(directory, label, folder):
    metadata = directory / "scene.json"
    temporary = metadata.with_suffix(".tmp")
    temporary.write_text(json.dumps({"label": label, "folder": str(folder)}), encoding="utf-8")
    temporary.replace(metadata)


def library():
    scenes = {"courthouse": {"label": "Courthouse · example", "folder": str(UI / "example")}}
    for meta in sorted(LIBRARY.glob("*/scene.json"), key=lambda path: path.stat().st_mtime):
        scenes[meta.parent.name] = read_json(meta)
    return scenes


def extract_video(source, frames):
    capture = cv2.VideoCapture(str(source))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 8:
            raise ValueError("Choose a readable video containing at least 8 frames.")
        for index, position in enumerate(np.linspace(0, count - 1, min(48, count), dtype=int)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            valid, frame = capture.read()
            if not valid or not cv2.imwrite(str(frames / f"{index:06d}.jpg"), frame):
                raise ValueError("Could not read all selected video frames. Try an MP4 or MOV.")
    finally:
        capture.release()


def validate_photos(directory):
    frames = image_paths(str(directory), None)
    if len(frames) < 8:
        raise ValueError("Choose at least 8 overlapping JPG or PNG photos, or one video.")
    for frame in frames:
        with Image.open(frame) as image:
            image.verify()
    return len(frames)


class Workspace:
    def __init__(self):
        self.enabled = (APP / "env/reconstruction.ready").is_file()
        self.viewer = None
        self.active = None
        self.lock = asyncio.Lock()
        self.task = None
        self.job = {}
        self.initial = "courthouse"

    async def select(self, key, folder):
        async with self.lock:
            if self.active == key:
                return

            def load():
                from demo import load_saved_predictions
                from lingbot_map2.vis import PointCloudViewer

                predictions, paths = load_saved_predictions(folder)
                display = {"point_size": 0.004, "downsample_factor": 2} if key == "courthouse" else {}
                viewer = PointCloudViewer(pred_dict=predictions, image_paths=paths,
                                          host="127.0.0.1", port=0, **display)
                if key == "courthouse":
                    # Frame the example from an actual capture pose on first connection.
                    pose = predictions["poses_c2w"][len(paths) // 2]
                    forward, center = pose[:3, 2], pose[:3, 3]
                    viewer._view = (center - 0.18 * forward, center + forward, -pose[:3, 1])
                viewer.run(background_mode=True)
                return viewer

            viewer = await asyncio.to_thread(load)
            previous, self.viewer = self.viewer, viewer
            self.active = key
            if previous:
                await asyncio.to_thread(previous.close)

    async def import_folder(self, path):
        folder = Path(path).expanduser().resolve()
        for key, entry in library().items():
            if folder == Path(entry["folder"]):
                await self.select(key, folder)
                return key
        if not (folder / "manifest.json").is_file():
            raise ValueError("Choose the saved prediction folder containing manifest.json.")
        key = uuid.uuid4().hex
        await self.select(key, folder)
        directory = LIBRARY / key
        directory.mkdir()
        save_scene(directory, folder.name, folder)
        return key

    async def reconstruct(self, directory, label, images, video=None):
        process = None
        try:
            if video:
                self.job["message"] = "Extracting video frames…"
                await asyncio.to_thread(extract_video, video, images)
                video.unlink()
            count = await asyncio.to_thread(validate_photos, images)
            self.job.update(message=f"Loading the model for {count} frames…", count=count)
            checkpoint = APP / "checkpoints/base-streaming"
            output = directory / "predictions"
            if sys.platform == "darwin":
                worker = ["-m", "pinokio_ui.mps_infer", "--device", "mps", "--no-compile",
                          "--width", "256", "--height", "144"]
            elif sys.platform == "win32":
                worker = ["-m", "pinokio_ui.windows_infer", "--no-compile"]
            else:
                worker = ["infer.py"]
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-u", *worker, "--checkpoint", str(checkpoint / "model_weights.pt"),
                "--config", str(checkpoint / "config.json"), "--images", str(images), "--output",
                str(output), cwd=APP, env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"},
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            last_line = ""
            async for line in process.stdout:
                line = line.decode(errors="replace").strip()
                if line:
                    last_line = line
                    print(line, flush=True)
                if line.startswith("Saved ") and (output / "progress.json").exists():
                    written = read_json(output / "progress.json")["written_frames"]
                    self.job["message"] = f"Reconstructed {written} of {count} frames…"
            code = await process.wait()
            if code or read_json(output / "manifest.json")["status"] != "complete":
                raise ValueError(last_line or f"Reconstruction stopped (exit {code}).")
            save_scene(directory, label, output)
            self.initial = directory.name
            self.job.update(status="complete", message=f"Reconstructed {count} frames.")
        except Exception as error:
            self.job.update(status="failed", message=str(error))
        finally:
            if process and process.returncode is None:
                process.terminate()
                await process.wait()
            if not (directory / "scene.json").exists():
                shutil.rmtree(directory, ignore_errors=True)

    def start_job(self, directory, label, images, video=None):
        self.job = {"id": directory.name, "status": "running", "message": "Reading frames…"}
        self.task = asyncio.create_task(self.reconstruct(directory, label, images, video))


def make_app(args):
    workspace = Workspace()
    routes = web.RouteTableDef()

    @web.middleware
    async def errors(request, handler):
        if request.method == "POST" and request.headers.get("X-Lingbot-Request") != "1":
            raise web.HTTPForbidden(text="Open the local LingBot workspace to make changes.")
        if request.headers.get("Upgrade", "").lower() == "websocket":
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.host:
                # Pinokio's loopback proxy can strip the port from Host. It preserves
                # the public host and port in X-Forwarded-Host.
                forwarded = request.headers.get("X-Forwarded-Host")
                if not (request.remote in {"127.0.0.1", "::1"}
                        and forwarded == urlsplit(origin).netloc
                        and urlsplit("//" + request.host).hostname == urlsplit(origin).hostname):
                    raise web.HTTPForbidden(text="Unexpected WebSocket origin.")
        try:
            return await handler(request)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            print(f"Workspace: {error}", flush=True)
            return web.json_response({"error": str(error)}, status=422)

    @routes.get("/")
    async def index(request):
        return web.FileResponse(UI / "index.html")

    @routes.get("/api/state")
    async def state(request):
        return web.json_response({"scenes": [
            {"id": key, "label": entry["label"]} for key, entry in library().items()
        ], "initial": workspace.initial, "job": workspace.job, "canReconstruct": workspace.enabled})

    @routes.post("/api/view/{key}")
    async def open_view(request):
        key = request.match_info["key"]
        entry = library().get(key)
        if entry is None:
            raise web.HTTPNotFound()
        await workspace.select(key, entry["folder"])
        workspace.initial = key
        return web.json_response({"id": key})

    @routes.post("/api/import")
    async def import_folder(request):
        body = await request.json()
        key = await workspace.import_folder(body["path"])
        workspace.initial = key
        return web.json_response({"id": key})

    @routes.post("/api/upload")
    async def upload(request):
        if not workspace.enabled:
            raise web.HTTPBadRequest(text="This installation supports viewing saved scenes only.")
        if workspace.job.get("status") == "running":
            raise web.HTTPConflict(text="A reconstruction is already in progress.")
        directory = new_scene()
        workspace.job = {"id": directory.name, "status": "running", "message": "Receiving media…"}
        images = directory / "images"
        images.mkdir()
        try:
            reader = await request.multipart()
            names = []
            video = None
            async for part in reader:
                if part.name != "media" or not part.filename:
                    raise ValueError("Choose photos or one video.")
                name = Path(part.filename.replace("\\", "/")).name
                ext = Path(name).suffix.lower()
                if ext in VIDEOS and not names:
                    video = path = directory / ("video" + ext)
                elif ext in PHOTOS and video is None:
                    path = images / name
                else:
                    raise ValueError("Choose JPG/PNG photos together or one video by itself.")
                if path.exists():
                    raise ValueError("Each photo needs a distinct filename.")
                with path.open("xb") as file:
                    while chunk := await part.read_chunk(256 * 1024):
                        file.write(chunk)
                names.append(name)
            if not video and len(names) < 8:
                raise ValueError("Choose at least 8 overlapping JPG or PNG photos, or one video.")
            label = Path(names[0]).stem if video else f"{Path(names[0]).stem} · {len(names)} photos"
            workspace.start_job(directory, label, images, video)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            workspace.job = {}
            raise
        return web.json_response({"id": directory.name}, status=202)

    @routes.get("/viewer/{key}")
    async def viewer(request):
        if workspace.active != request.match_info["key"]:
            raise web.HTTPConflict(text="Reopen this scene to reconnect the viewer.")
        port = workspace.viewer.server.get_port()
        target = f"http://127.0.0.1:{port}/"
        async with ClientSession() as client:
            if request.headers.get("Upgrade", "").lower() != "websocket":
                async with client.get(target) as response:
                    return web.Response(body=await response.read(), content_type="text/html")
            protocols = request.headers.get("Sec-WebSocket-Protocol", "").split(",")
            protocols = [p.strip() for p in protocols if p.strip()]
            async with client.ws_connect(target, protocols=protocols, max_msg_size=0) as upstream:
                browser = web.WebSocketResponse(protocols=protocols, max_msg_size=0)
                await browser.prepare(request)

                async def relay(source, destination):
                    async for message in source:
                        if message.type == WSMsgType.BINARY:
                            await destination.send_bytes(message.data)
                        elif message.type == WSMsgType.TEXT:
                            await destination.send_str(message.data)

                relays = [asyncio.create_task(relay(browser, upstream)),
                          asyncio.create_task(relay(upstream, browser))]
                try:
                    await asyncio.wait(relays, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in relays:
                        task.cancel()
                    await asyncio.gather(*relays, return_exceptions=True)
                    await browser.close()
                return browser

    async def startup(app):
        LIBRARY.mkdir(exist_ok=True)
        if args.predictions:
            # Defer viewer construction until after Pinokio captures the workspace URL.
            folder = Path(args.predictions).expanduser().resolve()
            key = next((k for k, v in library().items() if Path(v["folder"]) == folder), None)
            if key is None and (folder / "manifest.json").is_file():
                entry = new_scene()
                save_scene(entry, folder.name, folder)
                key = entry.name
            if key:
                workspace.initial = key
            else:
                workspace.job = {"status": "failed", "message": "Saved folder needs a manifest.json."}
        elif args.images and workspace.enabled:
            images = Path(args.images).expanduser().resolve()
            workspace.start_job(new_scene(), images.name, images)
        elif args.images:
            workspace.job = {"status": "failed", "message": "Reconstruction is unavailable on this installation."}

    async def shutdown(app):
        if workspace.task and not workspace.task.done():
            workspace.task.cancel()
            await asyncio.gather(workspace.task, return_exceptions=True)
        if workspace.viewer:
            await asyncio.to_thread(workspace.viewer.close)

    app = web.Application(middlewares=[errors])
    app.add_routes(routes)
    app.on_startup.append(startup)
    app.on_shutdown.append(shutdown)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--images")
    group.add_argument("--predictions")
    args = parser.parse_args()
    web.run_app(make_app(args), host="127.0.0.1", port=args.port, access_log=None)
