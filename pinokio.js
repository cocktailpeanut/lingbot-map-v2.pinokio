module.exports = {
  version: "7.0",
  ...require("./pinokio.json"),
  menu: async (kernel, info) => {
    for (const [script, text] of [["update.js", "Updating"], ["reset.js", "Resetting"], ["install.js", "Installing"]]) {
      if (info.running(script)) return [{ default: true, text, href: script }]
    }
    if (info.running("start.js")) {
      const url = info.local("start.js")?.url
      const terminal = { icon: "fa-solid fa-terminal", text: "Terminal", href: "start.js" }
      if (!url) return [{ ...terminal, default: true }]
      return [{ default: true, icon: "fa-solid fa-cube", text: "Open 3D viewer", href: url }, terminal]
    }

    const install = { icon: "fa-solid fa-download", text: "Install", href: "install.js" }
    const reset = {
      icon: "fa-solid fa-rotate-left", text: "Reset", href: "reset.js",
      confirm: "Remove the app folder, including its environment, downloaded weights and any files saved inside it?"
    }
    if (!info.exists("app/env/workspace.ready")) {
      return [{ ...install, default: true }, ...(info.exists("app") ? [reset] : [])]
    }
    return [
      { default: true, icon: "fa-solid fa-cube", text: "Start", href: "start.js" },
      { icon: "fa-solid fa-arrows-rotate", text: "Update", href: "update.js" },
      install, reset
    ]
  }
}
