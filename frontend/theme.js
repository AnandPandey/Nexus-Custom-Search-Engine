// Loaded before the page is drawn, so saved colors never flash the default ones first.
// Without a saved choice, light or dark follows the system, and the palette is mint.
const systemDark = matchMedia("(prefers-color-scheme: dark)");
const PALETTES = ["mint", "ocean", "violet", "sunset", "rose", "gold"];
const look = {}; // used when storage is blocked; lasts until the page is closed

function saved(name) {
  try {
    return localStorage.getItem(name) ?? look[name];
  } catch {
    return look[name];
  }
}

function save(name, value) {
  look[name] = value;
  try {
    localStorage.setItem(name, value);
  } catch {
    // `look` has it
  }
  applyLook();
}

function applyLook() {
  const root = document.documentElement;
  const theme = saved("theme");
  const dark = theme ? theme === "dark" : systemDark.matches;
  root.dataset.theme = dark ? "dark" : "light";
  const palette = saved("palette");
  root.dataset.palette = PALETTES.includes(palette) ? palette : "mint";
  const button = document.querySelector("#theme");
  if (button) button.title = button.ariaLabel = `Switch to ${dark ? "light" : "dark"} theme`;
  for (const choice of document.querySelectorAll("#palettes button")) {
    choice.ariaPressed = String(choice.value === root.dataset.palette);
  }
}

applyLook();
systemDark.addEventListener("change", applyLook);
addEventListener("storage", applyLook); // another tab changed it
addEventListener("DOMContentLoaded", () => {
  applyLook();
  document.querySelector("#theme")?.addEventListener("click", () => {
    save("theme", document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
  document.querySelector("#palettes")?.addEventListener("click", ({ target }) => {
    const choice = target.closest("button");
    if (choice) save("palette", choice.value);
  });
});
