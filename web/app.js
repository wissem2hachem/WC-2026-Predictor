const state = {
  data: { live: [], pretournament: [], predictions: [], meta: {} },
  mode: "live",
  selected: null,
  sortKey: "winner_pct",
  query: "",
};

const fmt = value => `${Number(value || 0).toFixed(1)}%`;
const byTeam = rows => Object.fromEntries(rows.map(row => [row.team, row]));

async function loadData() {
  const res = await fetch("/api/dashboard", { cache: "no-store" });
  state.data = await res.json();
  const rows = currentRows();
  state.selected = state.selected && rows.some(r => r.team === state.selected)
    ? state.selected
    : rows[0]?.team;
  render();
}

function currentRows() {
  return [...(state.data[state.mode] || [])]
    .filter(row => row.team.toLowerCase().includes(state.query.toLowerCase()))
    .sort((a, b) => Number(b[state.sortKey] || 0) - Number(a[state.sortKey] || 0));
}

function render() {
  renderMeta();
  renderLeaders();
  renderTable();
  renderDetail();
  renderPredictions();
}

function renderMeta() {
  const rows = state.data[state.mode] || [];
  const top = [...rows].sort((a, b) => b.winner_pct - a.winner_pct)[0];
  document.getElementById("teamCount").textContent = rows.length;
  document.getElementById("topTeam").textContent = top ? top.team : "-";
  document.getElementById("modeLabel").textContent = state.mode === "live"
    ? "Live-updated probabilities"
    : "Pre-tournament probabilities";
  document.getElementById("runMeta").textContent = rows.length ? `${rows.length} teams loaded` : "No simulation data";
}

function renderLeaders() {
  const leaders = [...(state.data[state.mode] || [])]
    .sort((a, b) => b.winner_pct - a.winner_pct)
    .slice(0, 4);
  document.getElementById("leaderGrid").innerHTML = leaders.map((row, idx) => `
    <article class="leader-card" data-team="${row.team}">
      <span>#${idx + 1}</span>
      <strong>${row.team}</strong>
      <span>Win ${fmt(row.winner_pct)} · Final ${fmt(row.final_pct)}</span>
      <div class="progress-track"><div class="progress-fill" style="width:${Math.min(row.winner_pct, 100)}%"></div></div>
    </article>
  `).join("");
  document.querySelectorAll(".leader-card").forEach(card => {
    card.addEventListener("click", () => {
      state.selected = card.dataset.team;
      render();
    });
  });
}

function renderTable() {
  const rows = currentRows();
  document.getElementById("teamTable").innerHTML = rows.map(row => `
    <tr data-team="${row.team}" class="${row.team === state.selected ? "selected" : ""}">
      <td class="team-name">${row.team}</td>
      <td>${fmt(row.r32_pct)}</td>
      <td>${fmt(row.r16_pct)}</td>
      <td>${fmt(row.qf_pct)}</td>
      <td>${fmt(row.sf_pct)}</td>
      <td>${fmt(row.final_pct)}</td>
      <td>${fmt(row.winner_pct)}</td>
    </tr>
  `).join("");
  document.querySelectorAll("#teamTable tr").forEach(row => {
    row.addEventListener("click", () => {
      state.selected = row.dataset.team;
      render();
    });
  });
}

function renderDetail() {
  const rows = state.data[state.mode] || [];
  const row = rows.find(item => item.team === state.selected) || rows[0];
  if (!row) return;
  state.selected = row.team;
  document.getElementById("selectedTeam").textContent = row.team;
  const stages = [
    ["R32", row.r32_pct], ["R16", row.r16_pct], ["QF", row.qf_pct],
    ["SF", row.sf_pct], ["Final", row.final_pct], ["Win", row.winner_pct],
  ];
  document.getElementById("stageBars").innerHTML = stages.map(([label, value]) => `
    <div class="stage-row">
      <span>${label}</span>
      <div class="progress-track"><div class="progress-fill" style="width:${Math.min(value, 100)}%"></div></div>
      <strong>${fmt(value)}</strong>
    </div>
  `).join("");

  const live = byTeam(state.data.live || {})[row.team]?.winner_pct ?? 0;
  const pre = byTeam(state.data.pretournament || {})[row.team]?.winner_pct ?? 0;
  const delta = live - pre;
  const deltaEl = document.getElementById("deltaValue");
  deltaEl.textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pts`;
  deltaEl.className = delta >= 0 ? "up" : "down";
}

function renderPredictions() {
  const predictions = state.data.predictions || [];
  const el = document.getElementById("predictionsList");
  if (!predictions.length) {
    el.innerHTML = `<div class="empty">No upcoming match rows in the prediction CSV.</div>`;
    return;
  }
  el.innerHTML = predictions.map(row => {
    const home = row.Home || row.home_team || row.HomeTeam || "Home";
    const away = row.Away || row.away_team || row.AwayTeam || "Away";
    const date = row.Date || row.date || "";
    const favorite = row.Favourite || row.Favorite || "-";
    return `
      <div class="prediction-item">
        <strong>${home} vs ${away}</strong>
        <strong>${favorite}</strong>
        <span>${date}</span>
        <span>${row["P(Win)"] || row["P(Home Win)"] || ""} · ${row["P(Draw)"] || ""} · ${row["P(Loss)"] || row["P(Away Win)"] || ""}</span>
      </div>
    `;
  }).join("");
}

document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    tab.classList.add("active");
    state.mode = tab.dataset.mode;
    render();
  });
});

document.getElementById("teamSearch").addEventListener("input", event => {
  state.query = event.target.value;
  renderTable();
});

document.getElementById("sortSelect").addEventListener("change", event => {
  state.sortKey = event.target.value;
  renderTable();
});

document.getElementById("refreshBtn").addEventListener("click", loadData);

loadData().catch(err => {
  document.getElementById("runMeta").textContent = "Data load failed";
  console.error(err);
});