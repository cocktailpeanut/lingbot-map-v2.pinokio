module.exports = {
  daemon: true,
  run: [{
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      message: {
        _: ["python", "-u", "-m", "pinokio_ui.server"],
        port: "{{port}}",
        predictions: "{{args && args.folder && args.mode !== 'reconstruct' ? args.folder : undefined}}",
        images: "{{args && args.mode === 'reconstruct' ? args.folder : undefined}}"
      },
      on: [{
        event: "/(http:\\/\\/[0-9.:]+)/",
        done: true
      }]
    }
  }, {
    method: "local.set",
    params: { url: "{{input.event[1]}}" }
  }]
}
