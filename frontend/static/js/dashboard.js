function getThemePalette() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  return {
    isLight,
    text: isLight ? "#1A1F29" : "#E7E9ED",
    muted: isLight ? "#5B6474" : "#A0A5AE",
    grid: isLight ? "#DCE1E9" : "#2F343D",
  };
}

const RENDERED_CHARTS = [];

document.addEventListener("DOMContentLoaded", () => {
  const toggleBtn = document.getElementById("menu-toggle");
  const closeBtn = document.getElementById("sidebar-close");
  const sidebar = document.getElementById("sidebar");
  const themeBtn = document.getElementById("theme-toggle");

  if (toggleBtn && sidebar) {
    toggleBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      sidebar.classList.toggle("open");
    });
  }
  if (closeBtn && sidebar) {
    closeBtn.addEventListener("click", () => sidebar.classList.remove("open"));
  }
  document.addEventListener("click", (e) => {
    if (sidebar && sidebar.classList.contains("open") && !sidebar.contains(e.target) && e.target !== toggleBtn) {
      sidebar.classList.remove("open");
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && sidebar && sidebar.classList.contains("open")) {
      sidebar.classList.remove("open");
    }
  });

  function syncThemeButton() {
    if (!themeBtn) return;
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    themeBtn.textContent = isLight ? "Dark Mode" : "Light Mode";
  }

  syncThemeButton();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const currentlyLight = document.documentElement.getAttribute("data-theme") === "light";
      const next = currentlyLight ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      if (localStorage.getItem("cookie_consent") !== "declined") {
        localStorage.setItem("theme", next);
      }
      syncThemeButton();

      const p = getThemePalette();
      if (typeof Plotly !== "undefined") {
        RENDERED_CHARTS.forEach((id) => {
          const el = document.getElementById(id);
          if (el) {
            Plotly.relayout(el, {
              "font.color": p.text,
              "xaxis.gridcolor": p.grid,
              "xaxis.zerolinecolor": p.grid,
              "xaxis.tickfont.color": p.muted,
              "yaxis.gridcolor": p.grid,
              "yaxis.zerolinecolor": p.grid,
              "yaxis.tickfont.color": p.muted,
              "legend.font.color": p.muted,
            });
          }
        });
      }
    });
  }

  // Cookie / storage consent banner
  const banner = document.getElementById("cookie-banner");
  const acceptBtn = document.getElementById("cookie-accept");
  const declineBtn = document.getElementById("cookie-decline");
  const openPrefsBtn = document.getElementById("open-cookie-prefs");

  window.openCookieBanner = function () {
    if (banner) banner.style.display = "flex";
  };

  if (banner && !localStorage.getItem("cookie_consent")) {
    banner.style.display = "flex";
  }
  if (acceptBtn && banner) {
    acceptBtn.addEventListener("click", () => {
      localStorage.setItem("cookie_consent", "accepted");
      banner.style.display = "none";
    });
  }
  if (declineBtn && banner) {
    declineBtn.addEventListener("click", () => {
      localStorage.setItem("cookie_consent", "declined");
      localStorage.removeItem("theme");
      banner.style.display = "none";
    });
  }
  if (openPrefsBtn) {
    openPrefsBtn.addEventListener("click", () => window.openCookieBanner());
  }
});

window.PLOTLY_THEME_LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: {
    family: '"Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    color: "#E7E9ED",
    size: 12,
  },
  margin: { t: 20, r: 16, b: 48, l: 52 },
  xaxis: {
    gridcolor: "#2F343D",
    zerolinecolor: "#2F343D",
    tickfont: { color: "#A0A5AE" },
  },
  yaxis: {
    gridcolor: "#2F343D",
    zerolinecolor: "#2F343D",
    tickfont: { color: "#A0A5AE" },
  },
  legend: {
    font: { color: "#A0A5AE" },
  },
};

window.PLOTLY_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d"],
};

window.renderChart = function (elId, traces, extraLayout = {}) {
  const el = document.getElementById(elId);
  if (!el || typeof Plotly === "undefined") return;
  const p = getThemePalette();
  const base = JSON.parse(JSON.stringify(window.PLOTLY_THEME_LAYOUT));
  base.font.color = p.text;
  base.xaxis.gridcolor = p.grid;
  base.xaxis.zerolinecolor = p.grid;
  base.xaxis.tickfont.color = p.muted;
  base.yaxis.gridcolor = p.grid;
  base.yaxis.zerolinecolor = p.grid;
  base.yaxis.tickfont.color = p.muted;
  base.legend.font.color = p.muted;

  const layout = Object.assign({}, base, extraLayout);
  if (extraLayout.xaxis) {
    layout.xaxis = Object.assign({}, base.xaxis, extraLayout.xaxis);
  }
  if (extraLayout.yaxis) {
    layout.yaxis = Object.assign({}, base.yaxis, extraLayout.yaxis);
  }
  if (extraLayout.margin) {
    layout.margin = Object.assign({}, base.margin, extraLayout.margin);
  }
  Plotly.newPlot(el, traces, layout, window.PLOTLY_CONFIG);
  if (!RENDERED_CHARTS.includes(elId)) {
    RENDERED_CHARTS.push(elId);
  }
};

let _resizeTimer = null;
window.addEventListener("resize", () => {
  if (typeof Plotly === "undefined") return;
  clearTimeout(_resizeTimer);
  _resizeTimer = setTimeout(() => {
    RENDERED_CHARTS.forEach((id) => {
      const el = document.getElementById(id);
      if (el) Plotly.Plots.resize(el);
    });
  }, 120);
});
