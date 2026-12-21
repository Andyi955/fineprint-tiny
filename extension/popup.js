/**
 * FinePrint-Tiny Chrome/Edge MV3 Popup Controller
 * Runs 100% locally with zero network requests.
 */
(function () {
  "use strict";

  let enginePromise = null;

  async function getEngine() {
    if (!enginePromise) {
      enginePromise = (async () => {
        const url = chrome.runtime.getURL("models/fineprint_tiny_v1.fpt");
        const resp = await fetch(url);
        const buf = await resp.arrayBuffer();
        const eng = new window.FinePrintTiny.FinePrintEngine(buf);
        const meta = document.getElementById("modelMeta");
        if (meta) {
          meta.textContent = `${(eng.modelBytes / 1024).toFixed(0)} KB INT8 · 0 cloud calls`;
        }
        return eng;
      })();
    }
    return enginePromise;
  }

  function escapeHtml(s) {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderHighlighted(text, topTokens) {
    if (!topTokens || topTokens.length === 0) return escapeHtml(text);
    const hot = new Set(topTokens.slice(0, 4).map((t) => t.token.toLowerCase()));
    return text
      .split(/(\s+)/)
      .map((part) => {
        const clean = part.toLowerCase().replace(/[^a-z0-9']/g, "").replace(/^'+|'+$/g, "");
        if (clean.length >= 2 && hot.has(clean)) {
          return `<span class="tok-hi">${escapeHtml(part)}</span>`;
        }
        return escapeHtml(part);
      })
      .join("");
  }

  function renderScanReport(container, report) {
    if (report.totalClauses === 0) {
      container.innerHTML = `<div class="status-note">No readable clauses found.</div>`;
      return;
    }
    const flagged = report.clauses.filter((c) => c.isUnfair);
    let html = `
      <div class="summary">
        <div class="summary-row">
          <strong>${report.flaggedCount} flagged of ${report.totalClauses} clauses</strong>
          <span class="risk-pill risk-${report.riskLevel}">${report.riskLevel} Risk</span>
        </div>
        <div class="status-note" style="margin-top:2px">
          Scanned offline in ${report.elapsedMs.toFixed(1)} ms
        </div>
      </div>
    `;
    if (flagged.length === 0) {
      html += `<div class="status-note" style="color:#6ee7b7">No potentially unfair clauses detected in the scanned text.</div>`;
      container.innerHTML = html;
      return;
    }
    html += `<div class="results-list">`;
    for (const c of flagged.slice(0, 40)) {
      const topEx = c.explanations[0];
      const tags = c.explanations
        .map((ex) => `<span class="tag">${escapeHtml(ex.shortName)} ${Math.round(ex.prob * 100)}%</span>`)
        .join("");
      html += `
        <div class="clause-card ${c.explanations.length > 1 || topEx.prob >= 0.85 ? "high" : ""}">
          <div class="clause-tags">${tags}</div>
          <p class="clause-text">${renderHighlighted(c.text, topEx.topTokens)}</p>
          <p class="clause-why">${escapeHtml(topEx.plainEnglish)}</p>
        </div>
      `;
    }
    html += `</div>`;
    container.innerHTML = html;
  }

  // Tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // Preload model right away
  getEngine().catch((err) => {
    document.getElementById("modelMeta").textContent = "Model load failed";
    document.getElementById("pageStatus").textContent = String(err);
  });

  // Scan current page & highlight inline
  document.getElementById("scanPageBtn").addEventListener("click", async () => {
    const btn = document.getElementById("scanPageBtn");
    const status = document.getElementById("pageStatus");
    const out = document.getElementById("pageResults");
    btn.disabled = true;
    status.textContent = "Scanning visible clauses locally...";
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab || !tab.id) throw new Error("No active tab available.");

      const eng = await getEngine();
      // Extract paragraph/list blocks from active tab
      const [{ result: pageText }] = await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: () => {
          const nodes = document.querySelectorAll("main p, main li, article p, article li, p, li");
          const seen = new Set();
          const lines = [];
          for (const el of nodes) {
            const rect = el.getBoundingClientRect();
            if (rect.width === 0 || rect.height === 0) continue;
            const txt = (el.innerText || "").replace(/\s+/g, " ").trim();
            if (txt.length >= 25 && txt.length <= 1500 && !seen.has(txt)) {
              seen.add(txt);
              lines.push(txt);
            }
          }
          return lines.slice(0, 350).join("\n");
        },
      });

      const report = eng.scanDocument(pageText || "");
      renderScanReport(out, report);

      const flaggedPayload = report.clauses
        .filter((c) => c.isUnfair)
        .slice(0, 80)
        .map((c) => ({
          snippet: c.text.slice(0, 85),
          label: c.explanations.map((e) => `${e.shortName} (${Math.round(e.prob * 100)}%)`).join(" · "),
          why: c.explanations[0].plainEnglish,
        }));

      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: (flags) => {
          // Clear previous highlights
          document.querySelectorAll("[data-fineprint-flagged]").forEach((el) => {
            el.style.outline = "";
            el.style.backgroundColor = "";
            el.removeAttribute("data-fineprint-flagged");
            el.removeAttribute("title");
          });
          if (!flags.length) return 0;
          let count = 0;
          const nodes = document.querySelectorAll("p, li");
          for (const el of nodes) {
            const txt = (el.innerText || "").replace(/\s+/g, " ").trim();
            for (const f of flags) {
              if (txt.includes(f.snippet)) {
                el.style.backgroundColor = "rgba(251, 146, 60, 0.16)";
                el.style.outline = "2px solid rgba(251, 146, 60, 0.72)";
                el.style.borderRadius = "4px";
                el.setAttribute("data-fineprint-flagged", "1");
                el.setAttribute("title", `FinePrint-Tiny: ${f.label}\n${f.why}`);
                count++;
                break;
              }
            }
          }
          return count;
        },
        args: [flaggedPayload],
      });

      status.textContent = `Highlighted ${flaggedPayload.length} potentially unfair clause(s) on this page.`;
    } catch (err) {
      status.textContent = `Could not scan page: ${err.message || err}`;
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("clearHighlightsBtn").addEventListener("click", async () => {
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab || !tab.id) return;
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: () => {
          document.querySelectorAll("[data-fineprint-flagged]").forEach((el) => {
            el.style.outline = "";
            el.style.backgroundColor = "";
            el.removeAttribute("data-fineprint-flagged");
            el.removeAttribute("title");
          });
        },
      });
      document.getElementById("pageStatus").textContent = "Highlights cleared.";
    } catch (_) {}
  });

  // Paste text scanner
  document.getElementById("scanPasteBtn").addEventListener("click", async () => {
    const text = document.getElementById("pasteInput").value;
    const out = document.getElementById("pasteResults");
    const eng = await getEngine();
    const report = eng.scanDocument(text);
    renderScanReport(out, report);
  });
})();
