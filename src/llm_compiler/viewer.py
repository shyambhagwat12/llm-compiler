"""Web viewer for llm-compiler artifacts.

Serves a self-contained SPA that displays compilation results:
agent trajectories, tool calls, LM calls, evaluation scores, and dataset info.

Usage:
    from llm_compiler.viewer import serve
    serve("artifact/", port=8080, open_browser=True)
"""

import json
import os
import threading
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path


def _read_jsonl(path: str) -> list:
    """Read a JSONL file and return a list of dicts."""
    items = []
    if not os.path.exists(path):
        return items
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _read_json(path: str):
    """Read a JSON file, return None if missing."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _read_text(path: str) -> str:
    """Read a text file, return empty string if missing."""
    if not os.path.exists(path):
        return ""
    with open(path) as f:
        return f.read()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>llm-compiler viewer</title>
<style>
:root {
  --bg: #0d1117;
  --bg-secondary: #161b22;
  --bg-tertiary: #21262d;
  --border: #30363d;
  --text: #e6edf3;
  --text-muted: #8b949e;
  --accent: #58a6ff;
  --accent-hover: #79c0ff;
  --green: #3fb950;
  --red: #f85149;
  --orange: #d29922;
  --purple: #bc8cff;
}
* { margin: 0; padding: 0; box-sizing: border-box; }
body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; font-size: 14px; line-height: 1.5; }
.container { max-width: 1280px; margin: 0 auto; padding: 0 24px; }

/* Header */
header { background: var(--bg-secondary); border-bottom: 1px solid var(--border); padding: 12px 0; position: sticky; top: 0; z-index: 100; }
header .container { display: flex; align-items: center; gap: 16px; }
header h1 { font-size: 18px; font-weight: 600; color: var(--text); }
header h1 span { color: var(--accent); }
.header-badge { background: var(--bg-tertiary); border: 1px solid var(--border); border-radius: 12px; padding: 2px 10px; font-size: 12px; color: var(--text-muted); }

/* Tabs */
nav { background: var(--bg-secondary); border-bottom: 1px solid var(--border); }
nav .container { display: flex; gap: 0; overflow-x: auto; }
nav button { background: none; border: none; color: var(--text-muted); padding: 10px 16px; font-size: 14px; cursor: pointer; border-bottom: 2px solid transparent; white-space: nowrap; font-family: inherit; }
nav button:hover { color: var(--text); }
nav button.active { color: var(--accent); border-bottom-color: var(--accent); }

/* Main content */
main { padding: 24px 0; min-height: calc(100vh - 100px); }
.tab-content { display: none; }
.tab-content.active { display: block; }

/* Cards */
.card { background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 6px; margin-bottom: 16px; }
.card-header { padding: 12px 16px; border-bottom: 1px solid var(--border); font-weight: 600; font-size: 14px; display: flex; align-items: center; justify-content: space-between; }
.card-body { padding: 16px; }

/* Tables */
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: left; padding: 8px 12px; background: var(--bg-tertiary); border-bottom: 1px solid var(--border); color: var(--text-muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; position: sticky; top: 0; }
td { padding: 8px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }
tr:hover td { background: rgba(88, 166, 255, 0.04); }

/* Metrics grid */
.metrics { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; margin-bottom: 20px; }
.metric { background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 6px; padding: 16px; }
.metric-value { font-size: 28px; font-weight: 700; color: var(--accent); }
.metric-label { font-size: 12px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-top: 4px; }

/* Badges */
.badge { display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 12px; font-weight: 500; }
.badge-green { background: rgba(63, 185, 80, 0.15); color: var(--green); }
.badge-red { background: rgba(248, 81, 73, 0.15); color: var(--red); }
.badge-orange { background: rgba(210, 153, 34, 0.15); color: var(--orange); }
.badge-purple { background: rgba(188, 140, 255, 0.15); color: var(--purple); }
.badge-blue { background: rgba(88, 166, 255, 0.15); color: var(--accent); }

/* Scrollable table wrapper */
.table-wrap { overflow-x: auto; }

/* Loading */
.loading { text-align: center; padding: 40px; color: var(--text-muted); }

/* SVG chart */
.chart-container { padding: 16px; }
.chart-label { fill: var(--text-muted); font-size: 11px; }
.chart-value { fill: var(--text); font-size: 11px; font-weight: 600; }
.chart-gridline { stroke: var(--border); stroke-dasharray: 4 4; }

/* Section heading */
.section-title { font-size: 16px; font-weight: 600; margin: 24px 0 12px; color: var(--text); border-bottom: 1px solid var(--border); padding-bottom: 8px; }
.section-title:first-child { margin-top: 0; }

/* Dataset row explorer — HuggingFace style */
.ds-table { width: 100%; }
.ds-table th { font-size: 11px; }
.ds-table td { max-width: 400px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; cursor: pointer; font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace; font-size: 12px; }
.ds-table tr.ds-row:hover td { background: rgba(88, 166, 255, 0.06); }
.ds-expanded { background: var(--bg); }
.ds-expanded td { white-space: normal; word-break: break-word; padding: 16px; max-width: none; cursor: default; }
.ds-expanded td .ds-field { margin-bottom: 12px; }
.ds-expanded td .ds-field:last-child { margin-bottom: 0; }
.ds-expanded td .ds-field-name { font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--accent); font-weight: 600; margin-bottom: 4px; }
.ds-expanded td .ds-field-value { font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace; font-size: 12px; white-space: pre-wrap; word-break: break-word; background: var(--bg-tertiary); padding: 8px 12px; border-radius: 4px; max-height: 300px; overflow-y: auto; }

/* Sample run rows */
.sample-row { cursor: pointer; }
.sample-row:hover td { background: rgba(88, 166, 255, 0.06); }
.sample-row td:first-child::before { content: "\25B6"; display: inline-block; margin-right: 8px; font-size: 10px; transition: transform 0.15s; }
.sample-row.open td:first-child::before { transform: rotate(90deg); }
.sample-detail { display: none; }
.sample-detail.open { display: table-row; }
.sample-detail td { padding: 0; background: var(--bg); }
.sample-detail-inner { padding: 16px; }

/* Tool call detail inside sample */
.tc-item { border: 1px solid var(--border); border-radius: 4px; margin-bottom: 8px; overflow: hidden; }
.tc-item:last-child { margin-bottom: 0; }
.tc-header { display: flex; align-items: center; gap: 8px; padding: 8px 12px; background: var(--bg-secondary); font-size: 12px; cursor: pointer; }
.tc-header:hover { background: var(--bg-tertiary); }
.tc-body { display: none; padding: 12px; font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace; font-size: 12px; white-space: pre-wrap; word-break: break-word; border-top: 1px solid var(--border); }
.tc-body.open { display: block; }
.tc-section { margin-bottom: 8px; }
.tc-section:last-child { margin-bottom: 0; }
.tc-section-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); font-weight: 600; margin-bottom: 2px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
.tc-section-content { background: var(--bg-tertiary); padding: 8px; border-radius: 3px; max-height: 200px; overflow-y: auto; }

/* Eval LM call rows */
.lm-row { cursor: pointer; }
.lm-row:hover td { background: rgba(88, 166, 255, 0.06); }
.lm-detail { display: none; }
.lm-detail.open { display: table-row; }
.lm-detail td { padding: 0; background: var(--bg); }
.lm-detail-inner { padding: 16px; }
.lm-msg { margin-bottom: 8px; border: 1px solid var(--border); border-radius: 4px; overflow: hidden; }
.lm-msg:last-child { margin-bottom: 0; }
.lm-msg-role { padding: 6px 12px; background: var(--bg-secondary); font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600; color: var(--text-muted); }
.lm-msg-content { padding: 8px 12px; font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace; font-size: 12px; white-space: pre-wrap; word-break: break-word; max-height: 200px; overflow-y: auto; }
</style>
</head>
<body>

<header>
  <div class="container">
    <h1><span>llm-compiler</span> viewer</h1>
    <span class="header-badge" id="header-task">loading...</span>
    <span class="header-badge" id="header-model"></span>
    <span class="header-badge" id="header-score"></span>
  </div>
</header>

<nav>
  <div class="container">
    <button class="active" data-tab="dataset">Dataset</button>
    <button data-tab="optimize">Optimize</button>
  </div>
</nav>

<main>
  <div class="container">

    <!-- Dataset Tab -->
    <div id="tab-dataset" class="tab-content active">
      <div class="metrics" id="dataset-metrics"></div>

      <div class="card">
        <div class="card-header">Training Examples <span class="badge badge-green" id="train-count"></span></div>
        <div class="card-body table-wrap" id="train-table-wrap"></div>
      </div>

      <div class="card">
        <div class="card-header">Evaluation Examples <span class="badge badge-orange" id="eval-count"></span></div>
        <div class="card-body table-wrap" id="eval-table-wrap"></div>
      </div>
    </div>

    <!-- Optimize Tab -->
    <div id="tab-optimize" class="tab-content">
      <!-- Section A: Target Model -->
      <div class="section-title">Target Model Runs</div>
      <div class="metrics" id="target-metrics"></div>
      <div class="card">
        <div class="card-header">Per-Sample Runs <span class="badge badge-blue" id="sample-count"></span></div>
        <div class="card-body table-wrap">
          <table id="sample-table">
            <thead><tr><th>Sample</th><th>Tool Calls</th><th>Success</th><th>Errors</th><th>Duration</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <!-- Section B: Eval Model -->
      <div class="section-title">Eval Model</div>
      <div class="metrics" id="eval-metrics"></div>
      <div class="card">
        <div class="card-header">Score Trajectory</div>
        <div class="card-body chart-container" id="score-chart"></div>
      </div>
      <div class="card">
        <div class="card-header">Evaluation Runs</div>
        <div class="card-body table-wrap">
          <table id="eval-runs-table">
            <thead><tr><th>#</th><th>Phase</th><th>Score</th><th>DevSet Size</th><th>Duration</th><th>Status</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-header">Eval LM Calls <span class="badge badge-blue" id="eval-lm-count"></span></div>
        <div class="card-body table-wrap">
          <table id="eval-lm-table">
            <thead><tr><th>#</th><th>Model</th><th>Duration</th><th>Status</th><th>Prompt Preview</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>

  </div>
</main>

<script>
let data = {};

// Tab switching
document.querySelectorAll('nav button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  });
});

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) return null;
  return r.json();
}

function esc(s) {
  if (s == null) return '';
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function trunc(s, n) {
  if (!s) return '';
  s = String(s);
  return s.length > n ? s.slice(0, n) + '...' : s;
}

function fmtMs(ms) {
  if (ms == null) return '-';
  if (ms < 1000) return ms.toFixed(0) + 'ms';
  return (ms / 1000).toFixed(1) + 's';
}

// Load all data
async function loadData() {
  const [summary, toolCalls, lmCalls, evaluations, optimization, trainData, evalData] = await Promise.all([
    fetchJSON('/api/summary'),
    fetchJSON('/api/tool-calls'),
    fetchJSON('/api/lm-calls'),
    fetchJSON('/api/evaluations'),
    fetchJSON('/api/optimization'),
    fetchJSON('/api/dataset/train'),
    fetchJSON('/api/dataset/eval'),
  ]);
  data = { summary, toolCalls, lmCalls, evaluations, optimization, trainData, evalData };
  renderAll();
}

function renderAll() {
  renderHeader();
  renderDataset();
  renderOptimize();
}

function renderHeader() {
  const s = data.summary;
  if (!s) return;
  const comp = s.compilation || {};
  const manifest = s.manifest || {};
  document.getElementById('header-task').textContent = manifest.name || comp.task_file || '?';
  document.getElementById('header-model').textContent = comp.model || manifest.model || '';
  const score = comp.final_score;
  if (score != null) {
    const el = document.getElementById('header-score');
    el.textContent = (score * 100).toFixed(0) + '%';
    el.className = 'header-badge';
    el.style.color = score >= 0.8 ? 'var(--green)' : score >= 0.5 ? 'var(--orange)' : 'var(--red)';
  }
}

// ── Dataset Tab ──

function renderDataset() {
  const train = data.trainData || [];
  const eval_ = data.evalData || [];
  const meta = (data.summary && data.summary.dataset_metadata) || {};

  document.getElementById('train-count').textContent = train.length;
  document.getElementById('eval-count').textContent = eval_.length;

  // Metrics
  const metricsDiv = document.getElementById('dataset-metrics');
  metricsDiv.innerHTML = [
    { value: train.length, label: 'Train Examples' },
    { value: eval_.length, label: 'Eval Examples' },
    { value: meta.verification || '-', label: 'Verification' },
  ].map(m => `<div class="metric"><div class="metric-value">${m.value}</div><div class="metric-label">${m.label}</div></div>`).join('');

  // HuggingFace-style tables with auto-detected columns
  renderDatasetTable('train-table-wrap', train);
  renderDatasetTable('eval-table-wrap', eval_);
}

function renderDatasetTable(containerId, examples) {
  const container = document.getElementById(containerId);
  if (!examples || examples.length === 0) {
    container.innerHTML = '<div class="loading">No examples.</div>';
    return;
  }

  // Auto-detect columns from all keys across examples
  const colSet = new Set();
  examples.forEach(ex => Object.keys(ex).forEach(k => colSet.add(k)));
  const cols = Array.from(colSet);

  let html = '<table class="ds-table"><thead><tr><th>#</th>';
  cols.forEach(c => { html += '<th>' + esc(c) + '</th>'; });
  html += '</tr></thead><tbody>';

  examples.forEach((ex, i) => {
    const rowId = containerId + '-row-' + i;
    html += '<tr class="ds-row" onclick="toggleDsRow(\'' + rowId + '\')">';
    html += '<td>' + (i + 1) + '</td>';
    cols.forEach(c => {
      const val = ex[c] != null ? String(ex[c]) : '';
      html += '<td>' + esc(trunc(val, 120)) + '</td>';
    });
    html += '</tr>';
    // Expanded row
    html += '<tr class="ds-expanded" id="' + rowId + '" style="display:none"><td colspan="' + (cols.length + 1) + '">';
    cols.forEach(c => {
      const val = ex[c] != null ? String(ex[c]) : '';
      html += '<div class="ds-field"><div class="ds-field-name">' + esc(c) + '</div><div class="ds-field-value">' + esc(val) + '</div></div>';
    });
    html += '</td></tr>';
  });

  html += '</tbody></table>';
  container.innerHTML = html;
}

function toggleDsRow(id) {
  const row = document.getElementById(id);
  row.style.display = row.style.display === 'none' ? 'table-row' : 'none';
}

// ── Optimize Tab ──

function renderOptimize() {
  renderTargetModel();
  renderEvalModel();
}

function renderTargetModel() {
  const toolCalls = (data.toolCalls || []).filter(c => c.phase === 'OPTIMIZE');

  // Group by parent_call_id
  const groups = {};
  toolCalls.forEach(c => {
    const pid = c.parent_call_id || 'unknown';
    if (!groups[pid]) groups[pid] = [];
    groups[pid].push(c);
  });

  const samples = Object.entries(groups).map(([pid, calls]) => {
    const successes = calls.filter(c => c.success).length;
    const errors = calls.filter(c => !c.success).length;
    const toolTimeMs = calls.reduce((s, c) => s + (c.duration_ms || 0), 0);

    // Wall-clock time: from first tool start to last tool end (includes LLM inference between tools)
    let wallClockMs = null;
    const starts = calls.filter(c => c.started_at).map(c => c.started_at);
    const ends = calls.filter(c => c.ended_at).map(c => c.ended_at);
    if (starts.length > 0 && ends.length > 0) {
      wallClockMs = (Math.max(...ends) - Math.min(...starts)) * 1000;
    }

    const llmTimeMs = wallClockMs != null ? wallClockMs - toolTimeMs : null;
    return { pid, calls, total: calls.length, successes, errors, toolTimeMs, wallClockMs, llmTimeMs };
  });

  const totalCalls = samples.reduce((s, g) => s + g.total, 0);
  const totalErrors = samples.reduce((s, g) => s + g.errors, 0);
  const hasTimestamps = samples.some(s => s.wallClockMs != null);

  let avgWallClock = '-';
  let totalWallClock = 0;
  let totalLlmTime = 0;
  let totalToolTime = 0;
  if (hasTimestamps) {
    const withTs = samples.filter(s => s.wallClockMs != null);
    totalWallClock = withTs.reduce((s, g) => s + g.wallClockMs, 0);
    totalLlmTime = withTs.reduce((s, g) => s + (g.llmTimeMs || 0), 0);
    totalToolTime = withTs.reduce((s, g) => s + g.toolTimeMs, 0);
    avgWallClock = fmtMs(totalWallClock / withTs.length);
  } else {
    totalToolTime = samples.reduce((s, g) => s + g.toolTimeMs, 0);
    avgWallClock = fmtMs(totalToolTime / (samples.length || 1));
  }

  // Metrics
  const metrics = [
    { value: samples.length, label: 'Samples' },
    { value: totalCalls, label: 'Tool Calls' },
    { value: totalErrors, label: 'Errors' },
    { value: avgWallClock, label: 'Avg E2E / Sample' },
  ];
  if (hasTimestamps) {
    metrics.push({ value: fmtMs(totalWallClock), label: 'Total Wall Clock' });
    metrics.push({ value: fmtMs(totalLlmTime), label: 'Total LLM Time' });
    metrics.push({ value: fmtMs(totalToolTime), label: 'Total Tool Time' });
  }
  document.getElementById('target-metrics').innerHTML = metrics.map(m =>
    `<div class="metric"><div class="metric-value">${m.value}</div><div class="metric-label">${m.label}</div></div>`
  ).join('');

  document.getElementById('sample-count').textContent = samples.length;

  // Sample table — columns adapt based on whether timestamps exist
  const thead = document.querySelector('#sample-table thead tr');
  thead.innerHTML = hasTimestamps
    ? '<th>Sample</th><th>Tool Calls</th><th>Success</th><th>Errors</th><th>E2E Time</th><th>LLM Time</th><th>Tool Time</th>'
    : '<th>Sample</th><th>Tool Calls</th><th>Success</th><th>Errors</th><th>Tool Time</th>';

  const colSpan = hasTimestamps ? 7 : 5;
  const tbody = document.querySelector('#sample-table tbody');
  tbody.innerHTML = samples.map((s, i) => {
    const rowId = 'sample-detail-' + i;
    const timeCols = hasTimestamps
      ? `<td><strong>${fmtMs(s.wallClockMs)}</strong></td><td style="color:var(--purple)">${fmtMs(s.llmTimeMs)}</td><td style="color:var(--text-muted)">${fmtMs(s.toolTimeMs)}</td>`
      : `<td>${fmtMs(s.toolTimeMs)}</td>`;
    return `<tr class="sample-row" onclick="toggleSample('${rowId}', this)">
      <td>Sample ${i + 1}</td>
      <td>${s.total}</td>
      <td><span class="badge badge-green">${s.successes}</span></td>
      <td>${s.errors > 0 ? '<span class="badge badge-red">' + s.errors + '</span>' : '0'}</td>
      ${timeCols}
    </tr>
    <tr class="sample-detail" id="${rowId}"><td colspan="${colSpan}"><div class="sample-detail-inner">
      ${renderToolCallDetail(s.calls)}
    </div></td></tr>`;
  }).join('');
}

function renderToolCallDetail(calls) {
  return calls.map((c, i) => {
    const tcId = 'tc-' + Math.random().toString(36).slice(2);
    const argsStr = c.args ? JSON.stringify(c.args, null, 2) : '-';
    const retStr = c.return_value || '-';
    return `<div class="tc-item">
      <div class="tc-header" onclick="event.stopPropagation();document.getElementById('${tcId}').classList.toggle('open')">
        <span class="badge badge-blue">${esc(c.tool_name)}</span>
        <span style="color:var(--text-muted)">${fmtMs(c.duration_ms)}</span>
        ${c.success ? '<span class="badge badge-green">OK</span>' : '<span class="badge badge-red">ERR</span>'}
        <span style="color:var(--text-muted);font-size:11px;margin-left:auto">${esc(trunc(argsStr.replace(/\n/g,' '), 80))}</span>
      </div>
      <div class="tc-body" id="${tcId}">
        <div class="tc-section"><div class="tc-section-label">Arguments</div><div class="tc-section-content">${esc(argsStr)}</div></div>
        <div class="tc-section"><div class="tc-section-label">Return Value</div><div class="tc-section-content">${esc(retStr)}</div></div>
      </div>
    </div>`;
  }).join('');
}

function toggleSample(id, row) {
  row.classList.toggle('open');
  const detail = document.getElementById(id);
  detail.classList.toggle('open');
}

function renderEvalModel() {
  const opt = data.optimization || {};
  const trajectory = opt.score_trajectory || [];
  const evals = data.evaluations || [];
  const comp = (data.summary && data.summary.compilation) || {};
  const lmCalls = (data.lmCalls || []).filter(c => c.phase === 'OPTIMIZE');

  // Metrics
  const finalScore = comp.final_score != null ? (comp.final_score * 100).toFixed(0) + '%' : '-';
  document.getElementById('eval-metrics').innerHTML = [
    { value: finalScore, label: 'Final Score' },
    { value: evals.length, label: 'Evaluations' },
    { value: trajectory.length, label: 'Optimization Rounds' },
  ].map(m => `<div class="metric"><div class="metric-value">${m.value}</div><div class="metric-label">${m.label}</div></div>`).join('');

  // Score chart
  renderScoreChart(trajectory);

  // Eval runs table
  const evTbody = document.querySelector('#eval-runs-table tbody');
  evTbody.innerHTML = evals.map((e, i) => `<tr>
    <td>${i + 1}</td>
    <td><span class="badge badge-purple">${esc(e.phase)}</span></td>
    <td><strong>${e.score != null ? e.score.toFixed(1) + '%' : '-'}</strong></td>
    <td>${e.devset_size || '-'}</td>
    <td>${fmtMs(e.duration_ms)}</td>
    <td>${e.success ? '<span class="badge badge-green">OK</span>' : '<span class="badge badge-red">FAIL</span>'}</td>
  </tr>`).join('');

  // Eval LM calls
  document.getElementById('eval-lm-count').textContent = lmCalls.length;
  const lmTbody = document.querySelector('#eval-lm-table tbody');
  lmTbody.innerHTML = lmCalls.map((c, i) => {
    const rowId = 'eval-lm-detail-' + i;
    const msgs = c.messages || [];
    const lastUser = msgs.filter(m => m.role === 'user').pop();
    const preview = lastUser ? lastUser.content : (msgs[0] ? msgs[0].content : '');
    const completionPreview = (c.completions && c.completions[0]) || '';
    return `<tr class="lm-row" onclick="document.getElementById('${rowId}').classList.toggle('open')">
      <td>${i + 1}</td>
      <td>${esc(c.model || '?')}</td>
      <td>${fmtMs(c.duration_ms)}</td>
      <td>${c.success ? '<span class="badge badge-green">OK</span>' : '<span class="badge badge-red">ERR</span>'}</td>
      <td style="max-width:400px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(trunc(preview, 100))}</td>
    </tr>
    <tr class="lm-detail" id="${rowId}"><td colspan="5"><div class="lm-detail-inner">
      ${msgs.map(m => `<div class="lm-msg"><div class="lm-msg-role">${esc(m.role)}</div><div class="lm-msg-content">${esc(m.content)}</div></div>`).join('')}
      ${completionPreview ? '<div class="lm-msg"><div class="lm-msg-role" style="color:var(--green)">completion</div><div class="lm-msg-content">' + esc(completionPreview) + '</div></div>' : ''}
    </div></td></tr>`;
  }).join('');
}

function renderScoreChart(trajectory) {
  const container = document.getElementById('score-chart');
  if (!trajectory || trajectory.length === 0) {
    container.innerHTML = '<div class="loading">No score trajectory data.</div>';
    return;
  }

  const w = 600, h = 200, pad = 40;
  const barW = Math.min(60, (w - pad * 2) / trajectory.length - 8);
  const maxScore = 100;

  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w}px">`;
  for (let pct = 0; pct <= 100; pct += 25) {
    const y = pad + (1 - pct / maxScore) * (h - pad * 2);
    svg += `<line x1="${pad}" y1="${y}" x2="${w - pad}" y2="${y}" class="chart-gridline" />`;
    svg += `<text x="${pad - 4}" y="${y + 4}" class="chart-label" text-anchor="end">${pct}%</text>`;
  }
  trajectory.forEach((pt, i) => {
    const x = pad + i * ((w - pad * 2) / trajectory.length) + 4;
    const barH = (pt.score / maxScore) * (h - pad * 2);
    const y = h - pad - barH;
    const color = pt.score >= 80 ? 'var(--green)' : pt.score >= 50 ? 'var(--orange)' : 'var(--red)';
    svg += `<rect x="${x}" y="${y}" width="${barW}" height="${barH}" rx="3" fill="${color}" />`;
    svg += `<text x="${x + barW / 2}" y="${y - 4}" class="chart-value" text-anchor="middle">${pt.score.toFixed(0)}%</text>`;
    svg += `<text x="${x + barW / 2}" y="${h - pad + 14}" class="chart-label" text-anchor="middle">${esc(pt.phase)}</text>`;
  });
  svg += '</svg>';
  container.innerHTML = svg;
}

// Init
loadData();
</script>
</body>
</html>"""


class ArtifactHandler(BaseHTTPRequestHandler):
    """HTTP handler that serves the viewer SPA and artifact data as JSON APIs."""

    artifact_dir = "."

    def log_message(self, format, *args):
        """Suppress default request logging."""
        pass

    def _send_json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_text(self, text, content_type="text/plain"):
        data = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_404(self):
        self.send_response(404)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"Not found")

    def do_GET(self):
        d = self.artifact_dir

        if self.path == "/" or self.path == "/index.html":
            self._send_text(HTML_PAGE, "text/html")

        elif self.path == "/api/summary":
            compilation = _read_json(os.path.join(d, "compilation.json"))
            manifest = _read_json(os.path.join(d, "manifest.json"))
            dataset_meta = _read_json(os.path.join(d, "dataset", "metadata.json"))
            self._send_json({
                "compilation": compilation,
                "manifest": manifest,
                "dataset_metadata": dataset_meta,
            })

        elif self.path == "/api/tool-calls":
            items = _read_jsonl(os.path.join(d, "traces", "tool_calls.jsonl"))
            self._send_json(items)

        elif self.path == "/api/lm-calls":
            items = _read_jsonl(os.path.join(d, "traces", "lm_calls.jsonl"))
            self._send_json(items)

        elif self.path == "/api/evaluations":
            items = _read_jsonl(os.path.join(d, "traces", "evaluations.jsonl"))
            self._send_json(items)

        elif self.path == "/api/optimization":
            obj = _read_json(os.path.join(d, "traces", "optimization_summary.json"))
            self._send_json(obj or {})

        elif self.path == "/api/dataset/train":
            items = _read_jsonl(os.path.join(d, "dataset", "train.jsonl"))
            self._send_json(items)

        elif self.path == "/api/dataset/eval":
            items = _read_jsonl(os.path.join(d, "dataset", "eval.jsonl"))
            self._send_json(items)

        elif self.path == "/api/agent":
            config = _read_json(os.path.join(d, "agent", "config.json"))
            planner = _read_json(os.path.join(d, "agent", "planner_prompt.json"))
            tools = _read_json(os.path.join(d, "agent", "tools.json"))
            self._send_json({
                "config": config,
                "planner_prompt": planner,
                "tools": tools,
            })

        elif self.path == "/api/report":
            text = _read_text(os.path.join(d, "COMPILATION_REPORT.md"))
            self._send_text(text)

        else:
            self._send_404()


def serve(artifact_dir: str, port: int = 8080, open_browser: bool = True):
    """Start the viewer HTTP server.

    Args:
        artifact_dir: Path to the artifact directory.
        port: Port to serve on.
        open_browser: Whether to auto-open the browser.
    """
    artifact_dir = os.path.abspath(artifact_dir)
    if not os.path.isdir(artifact_dir):
        raise FileNotFoundError(f"Artifact directory not found: {artifact_dir}")

    ArtifactHandler.artifact_dir = artifact_dir
    server = HTTPServer(("127.0.0.1", port), ArtifactHandler)

    url = f"http://127.0.0.1:{port}"
    print(f"Serving artifact viewer at {url}")
    print(f"Artifact dir: {artifact_dir}")
    print("Press Ctrl+C to stop")

    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()
