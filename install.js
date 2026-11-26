module.exports = {
  requires: { bundle: "ai" },
  run: [{
    when: "{{!exists('app/.git')}}",
    method: "shell.run",
    params: { message: "git clone https://github.com/Robbyant/lingbot-map-v2.git app" }
  }, {
    method: "fs.copy",
    params: { src: "webui", dest: "app/pinokio_ui", options: { recursive: true } }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      venv_python: "3.11",
      message: [
        "uv pip install aiohttp scipy -r pyproject.toml --extra vis --excludes ../viewer-excludes.txt",
        "python -m pinokio_ui.prepare_example",
        "python -c \"from lingbot_map2.vis import PointCloudViewer\""
      ]
    }
  }, {
    when: "{{exists('app/env/reconstruction.ready')}}",
    method: "fs.rm",
    params: { path: "app/env/reconstruction.ready" }
  }, {
    when: "{{(platform === 'linux' || (platform === 'win32' && arch === 'x64')) && gpu === 'nvidia' && (!gpu_target || Number(gpu_target.slice(3)) >= 80)}}",
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      message: [
        // The CUDA 12.8 index first ships a Linux ARM64 wheel in the PyTorch 2.9 series.
        "uv pip install torch=={{arch === 'arm64' ? '2.9.1' : '2.8.0'}} --index-url https://download.pytorch.org/whl/cu128",
        "python -c \"import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), 'Reconstruction requires a CUDA device with native BF16 support.'\""
      ]
    }
  }, {
    when: "{{platform === 'linux' && gpu === 'nvidia' && (!gpu_target || Number(gpu_target.slice(3)) >= 80)}}",
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      message: [
        // FlashInfer 0.5.3 supports CUDA 12.8 and the upstream FA2 paged-prefill API.
        "uv pip install -e \".[vis]\" flashinfer-python==0.5.3 huggingface-hub",
        "python -c \"from flashinfer import BatchPrefillWithPagedKVCacheWrapper; from lingbot_map2 import load_model\"",
        "python download_model.py",
        "python -c \"from pathlib import Path; Path('env/reconstruction.ready').touch()\""
      ]
    }
  }, {
    when: "{{platform === 'win32' && arch === 'x64' && gpu === 'nvidia' && (!gpu_target || Number(gpu_target.slice(3)) >= 80)}}",
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      message: [
        "uv pip install huggingface-hub",
        "python -m pinokio_ui.windows_infer --help",
        "python download_model.py",
        "python -c \"from pathlib import Path; Path('env/reconstruction.ready').touch()\""
      ]
    }
  }, {
    when: "{{platform === 'darwin' && arch === 'arm64'}}",
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      message: [
        "uv pip install \"torch>=2.8\" huggingface-hub",
        "python -c \"import torch; assert torch.backends.mps.is_available(), 'Apple Metal is required for reconstruction.'\"",
        "python download_model.py",
        "python -c \"from pathlib import Path; Path('env/reconstruction.ready').touch()\""
      ]
    }
  }, {
    method: "fs.write",
    params: { path: "app/env/workspace.ready", text: "Installed\n" }
  }]
}
