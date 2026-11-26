module.exports = {
  run: [{
    method: "shell.run",
    params: {
      shell: "bash",
      // A locally created launcher has no tracking branch until it is published.
      message: "if git rev-parse --verify --quiet '@{upstream}' >/dev/null 2>&1; then git pull --ff-only; fi"
    }
  }, {
    when: "{{exists('app/.git')}}",
    method: "shell.run",
    params: { path: "app", message: "git pull --ff-only" }
  }, {
    method: "script.start",
    params: { uri: "install.js" }
  }]
}
