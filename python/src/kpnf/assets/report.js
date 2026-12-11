// Light/dark selector; follows the system until the reader picks one, remembered per browser when storage works.
const root = document.documentElement;
try {
  const t = localStorage.getItem("kpnf-theme");
  if (t) root.dataset.theme = t;
} catch (e) {}
document.getElementById("theme").addEventListener("click", () => {
  const dark = root.dataset.theme
    ? root.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try {
    localStorage.setItem("kpnf-theme", root.dataset.theme);
  } catch (e) {}
});
