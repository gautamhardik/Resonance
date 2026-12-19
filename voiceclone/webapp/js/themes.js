// Colour themes. Each one names the two voice colours (first = the reference voice, second = the clone),
// the page background, and the colours of the 3D stage (neb = the three nebula colours, lum = how bright the nebula is). applyTheme() sets the CSS variables on <html>
// and hands the stage and the spectrogram their colours.
export const THEMES = {
  midnight: {
    label: "Midnight", note: "Ice blue and ember orange on navy",
    a: "#7fe3ff", aDeep: "#2f8dff", aLight: "#d3f7ff", b: "#ff8a4c", bDeep: "#ff3d2e", bLight: "#ffd3b0",
    ink: "#05060a", bg: "#0a0e1c", neb: ["#2f8dff", "#0aa5a8", "#ff3d2e"], lum: 0.8, panel: ["38, 50, 78", "18, 25, 42"], onA: "#06121a",
  },
  aurora: {
    label: "Aurora", note: "Mint green and violet on deep teal",
    a: "#6ff5c2", aDeep: "#10b981", aLight: "#d9fff1", b: "#c79bff", bDeep: "#8b4dff", bLight: "#eedfff",
    ink: "#03080a", bg: "#04131a", neb: ["#10b981", "#1e7bd0", "#8b4dff"], lum: 0.62, panel: ["24, 58, 62", "10, 28, 34"], onA: "#03170f",
  },
  sunset: {
    label: "Sunset", note: "Gold and rose on dark plum",
    a: "#ffd166", aDeep: "#ff9a1f", aLight: "#fff1cc", b: "#ff6b9a", bDeep: "#e0286d", bLight: "#ffd5e3",
    ink: "#0a0508", bg: "#160a16", neb: ["#c2185b", "#6d28d9", "#ff7a1a"], lum: 0.6, panel: ["70, 40, 62", "34, 18, 32"], onA: "#1c1200",
  },
  orchid: {
    label: "Orchid", note: "Periwinkle and pink on indigo",
    a: "#a9b8ff", aDeep: "#5b6dff", aLight: "#e3e8ff", b: "#ff7ad9", bDeep: "#e0329f", bLight: "#ffd8f4",
    ink: "#06051a", bg: "#0b0920", neb: ["#4f5bff", "#7a3fe0", "#e0329f"], lum: 0.55, panel: ["46, 42, 96", "22, 18, 52"], onA: "#0a0d2a",
  },
  graphite: {
    label: "Graphite", note: "White and lime on neutral black",
    a: "#eef2f8", aDeep: "#8f9db5", aLight: "#ffffff", b: "#c8ff4d", bDeep: "#74c80a", bLight: "#f0ffc8",
    ink: "#060708", bg: "#0a0b0d", neb: ["#5d6b82", "#39424f", "#74c80a"], lum: 0.36, panel: ["46, 50, 58", "20, 22, 27"], onA: "#0b0d10",
  },
};

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const mixRgb = (x, y, t) => x.map((v, i) => Math.round(v + (y[i] - v) * t));

/** Five-stop ramp for a spectrogram: black, dark, deep, accent, light. */
function ramp(deep, accent, light) {
  const d = rgb(deep), dark = mixRgb([0, 0, 0], d, 0.42), black = mixRgb([0, 0, 0], d, 0.05);
  return [[0, black], [0.3, dark], [0.6, d], [0.82, rgb(accent)], [1, rgb(light)]];
}

export function currentTheme() {
  const asked = new URLSearchParams(location.search).get("theme");
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch { /* private mode */ }
  return THEMES[asked] ? asked : THEMES[saved] ? saved : "midnight";
}

export function applyTheme(name, { scene, viz } = {}) {
  const t = THEMES[name] || THEMES.midnight, s = document.documentElement.style;
  document.documentElement.dataset.theme = name;
  const set = { "--ice": t.a, "--ice-deep": t.aDeep, "--ice-light": t.aLight, "--ice-rgb": rgb(t.a).join(", "),
    "--ember": t.b, "--ember-deep": t.bDeep, "--ember-light": t.bLight, "--ember-rgb": rgb(t.b).join(", "),
    "--ink": t.ink, "--on-ice": t.onA,
    "--panel": `linear-gradient(180deg, rgba(${t.panel[0]}, 0.5), rgba(${t.panel[1]}, 0.52))`, "--panel-flat": `rgba(${t.panel[1]}, 0.55)` };
  for (const k in set) s.setProperty(k, set[k]);
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", t.ink);
  scene?.setPalette?.({ bg: t.bg, a: t.neb[0], mid: t.neb[1], b: t.neb[2], lum: t.lum, refA: t.aDeep, refB: t.aLight, cloneA: t.bDeep, cloneB: t.bLight, accentA: t.a, accentB: t.b });
  viz?.setPalettes?.({ ice: ramp(t.aDeep, t.a, t.aLight), ember: ramp(t.bDeep, t.b, t.bLight) }, { ice: t.a, ember: t.b });
  try { localStorage.setItem("theme", name); } catch { /* private mode */ }
  return t;
}
