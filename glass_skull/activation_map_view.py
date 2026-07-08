from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


_COMPONENT_DIR = Path(__file__).parent / "components" / "activation_map"


def _json_script_payload(payload: dict[str, Any]) -> str:
    # Round floats to 4 decimals via a dumps/loads round-trip (C speed) and use
    # compact separators: full-precision doubles roughly double the embedded
    # JSON size for zero visual gain.
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    compact = json.dumps(
        json.loads(compact, parse_float=lambda text: round(float(text), 4)),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return html.escape(compact.replace("</", "<\\/"), quote=False)


def activation_map_html(payload: dict, height: int = 1920) -> str:
    data = _json_script_payload(payload)
    return f"""
<div class="gs-map-shell" style="height:{int(height)}px">
  <style>
    .gs-map-shell {{
      position: relative;
      width: 100%;
      min-height: 320px;
      border-radius: 18px;
      overflow: visible;
      background:
        radial-gradient(circle at top, rgba(87, 204, 255, 0.20), transparent 28%),
        linear-gradient(180deg, rgba(12, 17, 31, 0.98), rgba(8, 11, 22, 0.98));
      box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.08),
        inset 0 -1px 0 rgba(111, 164, 255, 0.08),
        0 24px 64px rgba(0, 0, 0, 0.35);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    #gs-activation-map {{
      width: 100%;
      height: 100%;
      display: block;
      background:
        linear-gradient(180deg, rgba(255, 255, 255, 0.02), rgba(255, 255, 255, 0.00));
    }}
    .gs-map-controls {{
      position: absolute;
      z-index: 4;
      left: 12px;
      right: 12px;
      top: 10px;
      display: none;
      grid-template-columns: repeat(5, minmax(112px, 1fr));
      gap: 8px;
      padding: 8px;
      border: 1px solid rgba(146, 188, 255, 0.20);
      border-radius: 8px;
      background: rgba(6, 10, 20, 0.76);
      backdrop-filter: blur(14px);
      color: rgba(228, 238, 255, 0.92);
      font-size: 11px;
    }}
    .gs-map-controls label {{
      display: grid;
      gap: 3px;
      min-width: 0;
    }}
    .gs-map-controls span {{
      color: rgba(169, 185, 214, 0.82);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .gs-map-controls select,
    .gs-map-controls input {{
      min-width: 0;
      height: 24px;
      border: 1px solid rgba(146, 188, 255, 0.28);
      border-radius: 6px;
      background: rgba(10, 16, 29, 0.92);
      color: rgba(241, 246, 255, 0.96);
      font: inherit;
    }}
    .gs-map-controls .gs-check {{
      grid-template-columns: 18px minmax(0, 1fr);
      align-items: center;
      gap: 6px;
    }}
    .gs-map-controls .gs-check input {{
      width: 16px;
      height: 16px;
    }}
    .gs-map-tooltip {{
      position: absolute;
      z-index: 5;
      display: none;
      min-width: 160px;
      max-width: 280px;
      padding: 10px 12px;
      border-radius: 12px;
      border: 1px solid rgba(146, 188, 255, 0.28);
      background: rgba(7, 11, 22, 0.92);
      color: rgba(238, 245, 255, 0.96);
      backdrop-filter: blur(16px);
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.42);
      pointer-events: none;
      font-size: 12px;
      line-height: 1.45;
    }}
    .gs-map-tooltip .gs-tip-title {{
      margin-bottom: 6px;
      color: rgba(142, 219, 255, 0.95);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }}
    .gs-map-tooltip .gs-tip-row {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
      white-space: normal;
    }}
    .gs-map-tooltip .gs-tip-key {{
      color: rgba(167, 180, 208, 0.80);
    }}
    .gs-map-tooltip .gs-tip-value {{
      color: rgba(244, 248, 255, 0.96);
      text-align: right;
      overflow-wrap: anywhere;
    }}
    .gs-map-context-menu {{
      position: absolute;
      z-index: 6;
      display: none;
      min-width: 178px;
      padding: 6px;
      border-radius: 10px;
      border: 1px solid rgba(146, 188, 255, 0.30);
      background: rgba(7, 11, 22, 0.96);
      color: rgba(238, 245, 255, 0.96);
      backdrop-filter: blur(16px);
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.46);
      font-size: 12px;
      line-height: 1.35;
    }}
    .gs-map-context-title {{
      padding: 7px 9px 6px;
      color: rgba(142, 219, 255, 0.95);
      font-size: 11px;
      font-weight: 700;
      overflow-wrap: anywhere;
    }}
    .gs-map-context-menu button {{
      display: block;
      width: 100%;
      padding: 8px 9px;
      border: 0;
      border-radius: 7px;
      background: transparent;
      color: rgba(238, 245, 255, 0.94);
      font: inherit;
      text-align: left;
      cursor: pointer;
    }}
    .gs-map-context-menu button:hover,
    .gs-map-context-menu button:focus {{
      outline: none;
      background: rgba(98, 228, 255, 0.14);
      color: rgba(255, 255, 255, 1);
    }}
    .gs-map-note {{
      color: rgba(167, 180, 208, 0.86);
      font-size: 11px;
      margin-bottom: 8px;
    }}
  </style>
  <div class="gs-map-note">Node clicks sync the Streamlit Node/cluster selector for steering.</div>
  <div class="gs-map-controls">
    <label><span>Mode</span><select id="visualization-mode"></select></label>
    <label><span>Box 2 order</span><select id="box2-arrangement"></select></label>
    <label><span>Prompt</span><select id="selected-prompt"></select></label>
    <label><span>Token</span><select id="selected-token"></select></label>
    <label><span>Top K</span><input id="top-k" type="range" min="1" max="32" step="1"></label>
    <label><span>Background</span><input id="background-opacity" type="range" min="0" max="1" step="0.05"></label>
    <label><span>Edge Threshold</span><input id="edge-threshold" type="range" min="0" max="1" step="0.05"></label>
    <label class="gs-check"><input id="show-aggregate" type="checkbox"><span>Show aggregate heatmap</span></label>
    <label class="gs-check"><input id="show-secondary" type="checkbox"><span>Show secondary branches</span></label>
    <label class="gs-check"><input id="developer-diagnostics" type="checkbox"><span>Developer diagnostics</span></label>
  </div>
  <canvas id="gs-activation-map"></canvas>
  <div id="gs-map-tooltip" class="gs-map-tooltip"></div>
  <div id="gs-map-context-menu" class="gs-map-context-menu" role="menu" aria-hidden="true"></div>
  <script id="gs-map-data" type="application/json">{data}</script>
  <script>
  const MAP_NODE_SELECTED = 'glass-skull-map-node-selected';
  const MAP_NODE_SEND_TO_STEERING = 'glass-skull-map-node-send-to-steering';
  const MAP_NODES_MULTI_SELECTED = 'glass-skull-map-nodes-multi-selected';
  const payload = JSON.parse(document.getElementById('gs-map-data').textContent);
  const canvas = document.getElementById('gs-activation-map');
  const tooltip = document.getElementById('gs-map-tooltip');
  const contextMenu = document.getElementById('gs-map-context-menu');
  const ctx = canvas.getContext('2d');
  const shell = canvas.parentElement;
  const controls = {{
    mode: document.getElementById('visualization-mode'),
    box2Arrangement: document.getElementById('box2-arrangement'),
    prompt: document.getElementById('selected-prompt'),
    token: document.getElementById('selected-token'),
    topK: document.getElementById('top-k'),
    backgroundOpacity: document.getElementById('background-opacity'),
    edgeThreshold: document.getElementById('edge-threshold'),
    showAggregate: document.getElementById('show-aggregate'),
    showSecondary: document.getElementById('show-secondary'),
    developerDiagnostics: document.getElementById('developer-diagnostics'),
  }};
  const rendererOptions = {{
    visualizationMode: payload.rendererOptions?.visualizationMode || payload.visualizationMode || 'aggregate_heatmap',
    selectedPromptId: payload.rendererOptions?.selectedPromptId ?? null,
    selectedTokenId: payload.rendererOptions?.selectedTokenId ?? null,
    topK: Number(payload.rendererOptions?.topK ?? 8),
    backgroundOpacity: Number(payload.rendererOptions?.backgroundOpacity ?? 0.24),
    edgeThreshold: Number(payload.rendererOptions?.edgeThreshold ?? 0),
    showAggregateHeatmap: Boolean(payload.rendererOptions?.showAggregateHeatmap),
    showSecondaryBranches: payload.rendererOptions?.showSecondaryBranches !== false,
    developerDiagnostics: Boolean(payload.rendererOptions?.developerDiagnostics),
    box2ArrangementMode: payload.rendererOptions?.box2ArrangementMode || payload.box2Ordering?.defaultMode || 'position_order',
  }};
  let hoverTarget = null;
  let contextTarget = null;
  let selected = {{
    layerId: payload.diagnostics?.selectedLayer?.layerId || payload.layers?.[0]?.layerId || null,
    groupId: payload.diagnostics?.selectedGroup?.groupId || payload.nodeGroups?.[0]?.groupId || null,
    batchId: payload.diagnostics?.selectedBatch?.batchId || payload.activationPaths?.[0]?.batchId || payload.batches?.[0]?.batchId || null,
    edgeId: null
  }};
  let hitTargets = [];
  let box5SortMode = 'activation_desc';
  let box5ScrollOffset = 0;
  let copyStatusMessage = '';
  let copyStatusUntil = 0;
  const multiSelected = new Map();
  let boxSelect = null;
  let suppressNextClick = false;

  function option(select, value, label) {{
    const node = document.createElement('option');
    node.value = String(value ?? '');
    node.textContent = String(label ?? value ?? '');
    select.appendChild(node);
  }}

  function initControls() {{
    ['single_prompt', 'batch_overlay', 'aggregate_heatmap', 'compare_prompts'].forEach((mode) => option(controls.mode, mode, mode));
    controls.mode.value = rendererOptions.visualizationMode;
    const box2Modes = Array.isArray(payload.box2Ordering?.modes) && payload.box2Ordering.modes.length
      ? payload.box2Ordering.modes
      : [
        {{ id: 'position_order', label: 'Position order' }},
        {{ id: 'activation_desc', label: 'Activation desc' }},
        {{ id: 'activation_asc', label: 'Activation asc' }},
        {{ id: 'cluster_id', label: 'Cluster ID' }},
        {{ id: 'node_range', label: 'Node range' }},
        {{ id: 'annotated_first', label: 'Annotated first' }},
      ];
    box2Modes.forEach((mode) => option(controls.box2Arrangement, mode.id, mode.label));
    controls.box2Arrangement.value = rendererOptions.box2ArrangementMode;
    const promptIds = [...new Set((payload.activationPaths || []).map((path) => path.promptId).filter((value) => value !== null && value !== undefined))];
    if (!promptIds.length) option(controls.prompt, '', 'unavailable');
    promptIds.forEach((promptId) => option(controls.prompt, promptId, promptId));
    controls.prompt.value = rendererOptions.selectedPromptId ?? promptIds[0] ?? '';
    const tokenIds = [...new Set((payload.activationPaths || []).map((path) => path.tokenIndex).filter((value) => value !== null && value !== undefined))];
    if (!tokenIds.length) option(controls.token, '', 'unavailable');
    tokenIds.forEach((tokenId) => option(controls.token, tokenId, tokenId));
    controls.token.value = rendererOptions.selectedTokenId ?? tokenIds[0] ?? '';
    controls.topK.value = rendererOptions.topK;
    controls.backgroundOpacity.value = rendererOptions.backgroundOpacity;
    controls.edgeThreshold.value = rendererOptions.edgeThreshold;
    controls.showAggregate.checked = rendererOptions.showAggregateHeatmap;
    controls.showSecondary.checked = rendererOptions.showSecondaryBranches;
    controls.developerDiagnostics.checked = rendererOptions.developerDiagnostics;
    Object.values(controls).forEach((control) => control.addEventListener('input', () => {{
      rendererOptions.visualizationMode = controls.mode.value;
      rendererOptions.selectedPromptId = controls.prompt.value;
      rendererOptions.selectedTokenId = controls.token.value === '' ? null : Number(controls.token.value);
      rendererOptions.topK = Number(controls.topK.value);
      rendererOptions.backgroundOpacity = Number(controls.backgroundOpacity.value);
      rendererOptions.edgeThreshold = Number(controls.edgeThreshold.value);
      rendererOptions.showAggregateHeatmap = controls.showAggregate.checked;
      rendererOptions.showSecondaryBranches = controls.showSecondary.checked;
      rendererOptions.developerDiagnostics = controls.developerDiagnostics.checked;
      rendererOptions.box2ArrangementMode = controls.box2Arrangement.value || 'position_order';
      requestAnimationFrame(drawAll);
    }}));
  }}

  function roundedPath(x, y, w, h, r) {{
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h - radius);
    ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    ctx.lineTo(x + radius, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
  }}

  function fmtNumber(value) {{
    if (value === null || value === undefined || Number.isNaN(Number(value))) return '0.00';
    return Number(value).toFixed(2);
  }}

  function fmtOptionalNumber(value) {{
    if (value === null || value === undefined || Number.isNaN(Number(value))) return 'unavailable';
    return Number(value).toFixed(2);
  }}

  function escapeHtml(value) {{
    return String(value ?? '')
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#39;');
  }}

  function trimText(value, limit = 28) {{
    const text = String(value || '');
    const compact = text.replace(/\\s+/g, ' ').trim();
    return compact.length <= limit ? compact : compact.slice(0, limit - 1) + '…';
  }}

  function promptText(detail) {{
    const text = trimText(detail?.promptText || detail?.promptPreview || '', 260);
    return text || 'unavailable';
  }}

  function promptPreviewList(detail) {{
    const values = Array.isArray(detail?.promptPreviewList) ? detail.promptPreviewList : [];
    if (values.length) return values.map((value) => trimText(value, 260)).filter(Boolean);
    const single = promptText(detail);
    return single === 'unavailable' ? [] : [single];
  }}

  function promptRows(detail) {{
    const prompts = promptPreviewList(detail);
    if (prompts.length > 1) {{
      const rows = prompts.slice(0, 5).map((value, index) => [`prompt ${{index + 1}}`, value]);
      if (prompts.length > 5) {{
        rows.push(['all prompts', `click for details (${{prompts.length}} total)`]);
      }}
      return rows;
    }}
    return [['prompt', promptText(detail)]];
  }}

  function hexToRgb(hex) {{
    const text = String(hex || '').replace('#', '').trim();
    if (text.length !== 6) return [98, 228, 255];
    const value = Number.parseInt(text, 16);
    if (!Number.isFinite(value)) return [98, 228, 255];
    return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
  }}

  function rgba(rgb, alpha) {{
    const values = Array.isArray(rgb) && rgb.length >= 3 ? rgb : [98, 228, 255];
    return `rgba(${{values[0]}}, ${{values[1]}}, ${{values[2]}}, ${{Math.max(0, Math.min(1, alpha))}})`;
  }}

  function promptStyle(detail = null) {{
    const rgb = Array.isArray(detail?.promptRgb) ? detail.promptRgb : hexToRgb(detail?.promptColor || '#62E4FF');
    const opacity = Number(detail?.promptOpacity ?? 1);
    const dash = Array.isArray(detail?.promptDash) ? detail.promptDash : [];
    return {{
      color: detail?.promptColor || '#62E4FF',
      rgb,
      opacity: Number.isFinite(opacity) ? opacity : 1,
      dash,
    }};
  }}

  function annotationRows(detail) {{
    const tags = Array.isArray(detail?.annotationTags) && detail.annotationTags.length
      ? detail.annotationTags.filter(Boolean)
      : (Array.isArray(detail?.tags) ? detail.tags.filter(Boolean) : []);
    const note = trimText(detail?.annotationNote || detail?.notes || detail?.note || '', 150);
    const match = detail?.annotationMatchType || 'none';
    const rows = [['annotation match', match]];
    if (tags.length) rows.push(['tags', tags.join(', ')]);
    if (note) rows.push(['note', note]);
    return rows;
  }}

  function nodeDisplayId(detail) {{
    return String(detail?.nodeId || detail?.groupId || detail?.node_id || '').trim();
  }}

  function nodeTooltipTitle(detail) {{
    const nodeId = nodeDisplayId(detail);
    return nodeId ? `Node ${{nodeId}}` : 'Node';
  }}

  function nodeTooltipRows(detail, group = null) {{
    const nodeId = nodeDisplayId(detail) || nodeDisplayId(group);
    const resolvedGroup = group || groupById(nodeId) || groupById(detail?.groupId) || null;
    const layer = detail?.layerId || resolvedGroup?.layerId || (detail?.layer !== undefined ? `L${{detail.layer}}` : '');
    const tags = [
      ...(Array.isArray(resolvedGroup?.annotationTags) ? resolvedGroup.annotationTags : []),
      ...(Array.isArray(detail?.annotationTags) ? detail.annotationTags : []),
      ...(Array.isArray(detail?.tags) ? detail.tags : []),
    ].filter(Boolean);
    const annotationDetail = {{
      annotationTags: [...new Set(tags)],
      annotationNote: resolvedGroup?.annotationNote || detail?.annotationNote || detail?.notes || detail?.note || '',
      annotationMatchType: resolvedGroup?.annotationMatchType || detail?.annotationMatchType || 'none',
    }};
    return [
      ['node_id', nodeId],
      ['layer', layer],
      ['cluster_id', detail?.clusterId ?? resolvedGroup?.clusterId],
      ...annotationRows(annotationDetail),
      ['activation', fmtOptionalNumber(detail?.activation ?? detail?.activationValue ?? resolvedGroup?.activationValue)],
      ['normalized_activation', fmtOptionalNumber(detail?.normalizedActivation ?? resolvedGroup?.normalizedActivation)],
      ['prompt_id', detail?.promptId],
      ['batch_id', detail?.batchId],
      ['token_id', detail?.tokenIndex ?? detail?.tokenId],
      ['token', trimText(detail?.token || detail?.tokenText || '', 30)],
      ['confidence', fmtOptionalNumber(detail?.confidence ?? resolvedGroup?.confidence)],
      ['mode', detail?.visualizationMode || detail?.dataMode || resolvedGroup?.visualizationMode || ''],
    ];
  }}

  function layerById(layerId) {{
    return (payload.layers || []).find((layer) => layer.layerId === layerId) || null;
  }}

  function validLayerIds() {{
    return (payload.layers || []).map((layer) => layer.layerId);
  }}

  function layerOrdinal(layerId) {{
    const layer = layerById(layerId);
    if (layer && Number.isFinite(Number(layer.renderIndex))) return Number(layer.renderIndex);
    if (layer && Number.isFinite(Number(layer.ordinal))) return Number(layer.ordinal);
    return validLayerIds().indexOf(layerId);
  }}

  function nearestValidLayerId(layerId) {{
    const layers = payload.layers || [];
    if (!layers.length) return null;
    if (layerById(layerId)) return layerId;
    const target = Number(String(layerId || '').replace('L', ''));
    if (!Number.isFinite(target)) return layers[0].layerId;
    return layers
      .slice()
      .sort((left, right) => {{
        const leftIndex = Number(left.index ?? String(left.layerId || '').replace('L', ''));
        const rightIndex = Number(right.index ?? String(right.layerId || '').replace('L', ''));
        return Math.abs(leftIndex - target) - Math.abs(rightIndex - target) || leftIndex - rightIndex;
      }})[0]?.layerId || layers[0].layerId;
  }}

  function groupsForLayer(layerId) {{
    return (payload.nodeGroups || []).filter((group) => group.layerId === layerId);
  }}

  function groupById(groupId) {{
    return (payload.nodeGroups || []).find((group) => group.groupId === groupId) || null;
  }}

  function batchById(batchId) {{
    return (payload.batches || []).find((batch) => batch.batchId === batchId) || null;
  }}

  function pathByBatchId(batchId) {{
    return filteredPaths().find((path) => path.batchId === batchId) || null;
  }}

  function edgeById(edgeId) {{
    return (payload.activationEdges || []).find((edge) => edge.edgeId === edgeId) || null;
  }}

  function syncSelection() {{
    if (!layerById(selected.layerId) && payload.layers?.length) {{
      selected.layerId = nearestValidLayerId(selected.layerId);
    }}
    const layerGroups = groupsForLayer(selected.layerId);
    if (!groupById(selected.groupId) || (groupById(selected.groupId) && groupById(selected.groupId).layerId !== selected.layerId)) {{
      selected.groupId = layerGroups[0]?.groupId || null;
    }}
    if (!batchById(selected.batchId) && payload.batches?.length) {{
      selected.batchId = payload.batches[0].batchId;
    }}
  }}

  function tooltipHtml(title, rows) {{
    const body = (rows || [])
      .filter((row) => row && row[1] !== undefined && row[1] !== null && String(row[1]) !== '')
      .map((row) => `<div class="gs-tip-row"><span class="gs-tip-key">${{escapeHtml(row[0])}}</span><span class="gs-tip-value">${{escapeHtml(row[1])}}</span></div>`)
      .join('');
    return `<div class="gs-tip-title">${{escapeHtml(title)}}</div>${{body}}`;
  }}

  function effectiveVisualizationState(detail = null) {{
    const payloadMode = payload.visualizationMode || payload.diagnostics?.visualizationMode || '';
    const payloadReason = payload.unavailableReason || payload.diagnostics?.unavailableReason || '';
    if (payload.visualizationMode === 'unavailable') {{
      return {{
        mode: 'unavailable',
        reason: detail?.unavailableReason || payloadReason,
      }};
    }}
    const detailMode = detail?.visualizationMode || '';
    const mode = detailMode || payloadMode;
    return {{
      mode,
      reason: mode === 'unavailable' ? (detail?.unavailableReason || payloadReason) : '',
    }};
  }}

  function visualizationRows(detail = null) {{
    const state = effectiveVisualizationState(detail);
    const rows = [['mode', state.mode || '']];
    if (state.reason) {{
      rows.push(['unavailableReason', trimText(state.reason, 42)]);
    }}
    return rows;
  }}

  function rangeText(value) {{
    if (!Array.isArray(value) || value.length < 2) return '';
    return `${{value[0]}}..${{value[1]}}`;
  }}

  function displayValue(value) {{
    if (value === null || value === undefined || value === '') return 'unavailable';
    if (Array.isArray(value)) return value.length ? value.join('..') : 'unavailable';
    return String(value);
  }}

  function groupActivationValue(group) {{
    const raw = Number(group?.activationValue ?? group?.activation ?? 0);
    return Number.isFinite(raw) ? raw : 0;
  }}

  function nodeNumber(value) {{
    const text = String(value ?? '');
    const match = text.match(/(?:^|-)N?(-?\\d+)$/);
    if (match) return Number(match[1]);
    const parsed = Number(text);
    return Number.isFinite(parsed) ? parsed : null;
  }}

  function nodeSortText(value) {{
    const number = nodeNumber(value);
    return number === null ? `z:${{String(value ?? '')}}` : `a:${{String(number).padStart(10, '0')}}`;
  }}

  function nodeRangeStart(group) {{
    const range = group?.nodeRange;
    if (Array.isArray(range) && range.length) {{
      const start = Number(range[0]);
      if (Number.isFinite(start)) return start;
    }}
    return null;
  }}

  function hasAnnotation(group) {{
    const tags = Array.isArray(group?.annotationTags) ? group.annotationTags.filter(Boolean) : [];
    return Boolean(tags.length || String(group?.annotationNote || '').trim());
  }}

  function orderedGroupsForBox2(layerId) {{
    const groups = groupsForLayer(layerId);
    const mode = rendererOptions.box2ArrangementMode || 'position_order';
    const order = payload.box2Ordering?.ordersByLayer?.[layerId]?.[mode] || [];
    if (order.length) {{
      const byId = new Map(groups.map((group) => [String(group.groupId), group]));
      const ordered = order.map((groupId) => byId.get(String(groupId))).filter(Boolean);
      const included = new Set(ordered.map((group) => String(group.groupId)));
      groups.forEach((group) => {{
        if (!included.has(String(group.groupId))) ordered.push(group);
      }});
      return ordered;
    }}
    const stable = (group) => nodeSortText(group?.nodeId || group?.groupId);
    const copy = groups.slice();
    if (mode === 'activation_desc') return copy.sort((a, b) => groupActivationValue(b) - groupActivationValue(a) || stable(a).localeCompare(stable(b)));
    if (mode === 'activation_asc') return copy.sort((a, b) => groupActivationValue(a) - groupActivationValue(b) || stable(a).localeCompare(stable(b)));
    if (mode === 'cluster_id') return copy.sort((a, b) => nodeSortText(a?.clusterId).localeCompare(nodeSortText(b?.clusterId)) || stable(a).localeCompare(stable(b)));
    if (mode === 'node_range') {{
      return copy.sort((a, b) => {{
        const left = nodeRangeStart(a);
        const right = nodeRangeStart(b);
        if (left === null && right !== null) return 1;
        if (left !== null && right === null) return -1;
        if (left !== null && right !== null && left !== right) return left - right;
        return stable(a).localeCompare(stable(b));
      }});
    }}
    if (mode === 'annotated_first') {{
      return copy.sort((a, b) => Number(!hasAnnotation(a)) - Number(!hasAnnotation(b)) || groupActivationValue(b) - groupActivationValue(a) || stable(a).localeCompare(stable(b)));
    }}
    return copy.sort((a, b) => Number(a?.yPosition ?? 0.5) - Number(b?.yPosition ?? 0.5) || stable(a).localeCompare(stable(b)));
  }}

  function addHitTarget(x, y, w, h, tooltipHtmlValue, meta = {{}}) {{
    hitTargets.push({{ x, y, w, h, tooltip: tooltipHtmlValue, ...meta }});
  }}

  function addPathSegmentHitTarget(x1, y1, x2, y2, tooltipHtmlValue, meta = {{}}) {{
    hitTargets.push({{
      type: 'segment',
      x1,
      y1,
      x2,
      y2,
      padding: 10,
      tooltip: tooltipHtmlValue,
      ...meta,
    }});
  }}

  function targetContains(target, x, y) {{
    if (target.type === 'segment') {{
      return distanceToSegment(x, y, target.x1, target.y1, target.x2, target.y2) <= (target.padding || 0);
    }}
    return x >= target.x && x <= target.x + target.w && y >= target.y && y <= target.y + target.h;
  }}

  function isNodeContextTarget(target) {{
    return Boolean(
      target?.groupId &&
      (target.sourcePane === 'box1' || target.sourcePane === 'box1-node' || target.sourcePane === 'box2' || target.sourcePane === 'comparison')
    );
  }}

  function mapNodeId(target) {{
    return nodeDisplayId(target) || nodeDisplayId(groupById(target?.groupId)) || String(target?.groupId || '').trim();
  }}

  function publishMapNodeSelection(target, messageType = MAP_NODE_SELECTED) {{
    if (!target?.groupId) return;
    window.parent?.postMessage({{
      type: messageType,
      groupId: target.groupId,
      nodeId: mapNodeId(target),
      layerId: target.layerId || null,
      sourcePane: target.sourcePane || '',
    }}, '*');
  }}

  function publishMultiSelection() {{
    const targets = Array.from(multiSelected.values());
    if (!targets.length) return;
    window.parent?.postMessage({{
      type: MAP_NODES_MULTI_SELECTED,
      groupIds: targets.map((target) => target.groupId),
      nodeIds: targets.map((target) => target.nodeId),
      sourcePane: 'box1',
    }}, '*');
  }}

  function toggleMultiSelect(target) {{
    if (!isNodeContextTarget(target)) return false;
    const groupId = String(target.groupId);
    if (multiSelected.has(groupId)) {{
      multiSelected.delete(groupId);
    }} else {{
      multiSelected.set(groupId, {{ groupId, nodeId: mapNodeId(target), layerId: target.layerId || null }});
    }}
    afterMultiSelectionChange();
    return true;
  }}

  function afterMultiSelectionChange() {{
    if (multiSelected.size) {{
      publishMultiSelection();
      setCopyStatus(`${{multiSelected.size}} node${{multiSelected.size === 1 ? '' : 's'}} selected → steering`);
    }} else {{
      setCopyStatus('Multi-selection cleared');
    }}
  }}

  function boxSelectRect() {{
    if (!boxSelect) return null;
    const x = Math.min(boxSelect.x0, boxSelect.x1);
    const y = Math.min(boxSelect.y0, boxSelect.y1);
    return {{ x, y, w: Math.abs(boxSelect.x1 - boxSelect.x0), h: Math.abs(boxSelect.y1 - boxSelect.y0) }};
  }}

  function applyBoxSelection() {{
    const rect = boxSelectRect();
    if (!rect || (rect.w < 4 && rect.h < 4)) return;
    let added = 0;
    const seen = new Set();
    for (const target of hitTargets) {{
      if (!isNodeContextTarget(target) || target.type === 'segment') continue;
      const cx = target.x + target.w / 2;
      const cy = target.y + target.h / 2;
      if (cx < rect.x || cx > rect.x + rect.w || cy < rect.y || cy > rect.y + rect.h) continue;
      const groupId = String(target.groupId);
      if (seen.has(groupId)) continue;
      seen.add(groupId);
      if (!multiSelected.has(groupId)) {{
        multiSelected.set(groupId, {{ groupId, nodeId: mapNodeId(target), layerId: target.layerId || null }});
        added += 1;
      }}
    }}
    if (added || multiSelected.size) afterMultiSelectionChange();
  }}

  function filteredPaths() {{
    let paths = payload.activationPaths || [];
    if (rendererOptions.visualizationMode === 'single_prompt') {{
      paths = paths.filter((path) => String(path.promptId) === String(rendererOptions.selectedPromptId));
    }}
    if (rendererOptions.selectedTokenId !== null && rendererOptions.selectedTokenId !== undefined && rendererOptions.selectedTokenId !== '') {{
      paths = paths.filter((path) => Number(path.tokenIndex) === Number(rendererOptions.selectedTokenId));
    }}
    return paths;
  }}

  function filteredEdges() {{
    const visiblePaths = filteredPaths();
    const identities = new Set(visiblePaths.map((path) => `${{path.promptId}}:${{path.tokenIndex}}`));
    return (payload.activationEdges || []).filter((edge) => {{
      if (Number(edge.weight || 0) < Number(rendererOptions.edgeThreshold || 0)) return false;
      if (rendererOptions.visualizationMode === 'batch_overlay' && rendererOptions.selectedTokenId === null) return true;
      return identities.has(`${{edge.promptId}}:${{edge.tokenIndex}}`);
    }});
  }}

  function shouldDrawHeatmap() {{
    return rendererOptions.visualizationMode === 'aggregate_heatmap' || rendererOptions.showAggregateHeatmap;
  }}

  function distanceToSegment(px, py, x1, y1, x2, y2) {{
    const dx = x2 - x1;
    const dy = y2 - y1;
    if (!dx && !dy) {{
      return Math.hypot(px - x1, py - y1);
    }}
    const t = Math.max(0, Math.min(1, (((px - x1) * dx) + ((py - y1) * dy)) / ((dx * dx) + (dy * dy))));
    const sx = x1 + t * dx;
    const sy = y1 + t * dy;
    return Math.hypot(px - sx, py - sy);
  }}

  function clamp(value, min, max) {{
    const number = Number(value);
    if (!Number.isFinite(number)) return min;
    return Math.max(min, Math.min(max, number));
  }}

  function clampedPoint(x, y, bounds) {{
    return {{
      x: clamp(x, bounds.left, bounds.right),
      y: clamp(y, bounds.top, bounds.bottom),
    }};
  }}

  function withPanelClip(bounds, draw) {{
    ctx.save();
    ctx.beginPath();
    ctx.rect(bounds.left, bounds.top, bounds.right - bounds.left, bounds.bottom - bounds.top);
    ctx.clip();
    draw();
    ctx.restore();
  }}

  function panel(x, y, w, h) {{
    ctx.save();
    const fill = ctx.createLinearGradient(x, y, x, y + h);
    fill.addColorStop(0, 'rgba(23, 34, 58, 0.68)');
    fill.addColorStop(1, 'rgba(8, 13, 24, 0.88)');
    const glow = ctx.createLinearGradient(x, y, x + w, y + h);
    glow.addColorStop(0, 'rgba(130, 217, 255, 0.08)');
    glow.addColorStop(1, 'rgba(89, 110, 255, 0.03)');
    roundedPath(x, y, w, h, 18);
    ctx.fillStyle = fill;
    ctx.fill();
    roundedPath(x, y, w, h, 18);
    ctx.fillStyle = glow;
    ctx.fill();
    roundedPath(x, y, w, h, 18);
    ctx.strokeStyle = 'rgba(145, 177, 255, 0.18)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x + 14, y + 34);
    ctx.lineTo(x + w - 14, y + 34);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.stroke();
    ctx.restore();
  }}

  function drawLabel(text, x, y, align = 'left', color = 'rgba(224, 233, 251, 0.92)', size = 12, weight = 600) {{
    ctx.save();
    ctx.fillStyle = color;
    ctx.font = `${{weight}} ${{size}}px Inter, sans-serif`;
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y);
    ctx.restore();
  }}

  function drawPath(path, left, right, top, bottom, index) {{
    const points = path.points || [];
    if (!points.length) return;
    const style = promptStyle(path);
    const hovered = hoverTarget?.batchId === path.batchId || hoverTarget?.pathId === path.pathId;
    const selectedPath = selected.batchId === path.batchId;
    const isApprox = path.visualizationMode === 'scalar_approx' || path.approximationReason;
    const alphaBase = Number(rendererOptions.backgroundOpacity || 0.24);
    const alpha = selectedPath ? 0.88 : hovered ? 0.72 : isApprox ? Math.max(0.12, alphaBase) : Math.max(0.18, alphaBase + 0.14);
    const finalAlpha = selectedPath ? alpha : alpha * style.opacity;
    const coords = points.map((point) => ({{
      x: left + (point.x || 0) * (right - left),
      y: top + (point.y || 0.5) * (bottom - top),
      point,
    }}));
    ctx.save();
    ctx.beginPath();
    coords.forEach((coord, coordIndex) => {{
      if (coordIndex === 0) {{
        ctx.moveTo(coord.x, coord.y);
      }} else {{
        const prev = coords[coordIndex - 1];
        const midX = (prev.x + coord.x) / 2;
        ctx.bezierCurveTo(midX, prev.y, midX, coord.y, coord.x, coord.y);
      }}
    }});
    ctx.strokeStyle = rgba(style.rgb, finalAlpha);
    ctx.lineWidth = selectedPath ? 4.6 : hovered ? 3.4 : 2.2;
    ctx.setLineDash(isApprox ? [10, 7] : style.dash);
    ctx.shadowColor = rgba(style.rgb, selectedPath ? 0.48 : 0.20 * style.opacity);
    ctx.shadowBlur = selectedPath ? 18 : 10;
    ctx.stroke();
    ctx.restore();

    coords.slice(1).forEach((coord, coordIndex) => {{
      const prev = coords[coordIndex];
      addPathSegmentHitTarget(
        prev.x,
        prev.y,
        coord.x,
        coord.y,
        tooltipHtml('Path', [
          ['type', 'Prompt path'],
          ['batch_id', path.batchId],
          ['prompt_id', path.promptId],
          ['token_id', path.tokenIndex],
          ...promptRows(path),
          ['layers', path.frequency || points.length],
          ['method', path.pathMethod || ''],
          ['tokenRange', trimText(path.tokenRange || '', 24)],
          ['output', trimText(path.outputToken || '', 24)],
          ['summary', trimText(path.activationSummary || '', 24)],
          ['strength', fmtNumber(path.strength)],
          ['attr', fmtNumber(path.attributionScore)],
          ['confidence', fmtNumber(path.confidence)],
          ['reason', trimText(path.approximationReason || '', 36)],
          ...visualizationRows(path),
        ]),
        {{
          batchId: path.batchId,
          pathId: path.pathId,
        }},
      );
    }});

    coords.forEach((coord) => {{
      const isFocusedPoint = coord.point.groupId === selected.groupId || coord.point.layerId === selected.layerId;
      const pointStyle = promptStyle(coord.point);
      ctx.save();
      ctx.beginPath();
      ctx.arc(coord.x, coord.y, isFocusedPoint ? 4.8 : 3.4, 0, Math.PI * 2);
      ctx.fillStyle = rgba(pointStyle.rgb, isFocusedPoint ? 0.95 : 0.82 * pointStyle.opacity);
      ctx.shadowColor = rgba(pointStyle.rgb, isFocusedPoint ? 0.58 : 0.38 * pointStyle.opacity);
      ctx.shadowBlur = isFocusedPoint ? 14 : 8;
      ctx.fill();
      ctx.restore();
      addHitTarget(
        coord.x - 10,
        coord.y - 10,
        20,
        20,
        tooltipHtml(nodeTooltipTitle(coord.point), nodeTooltipRows(coord.point, groupById(coord.point.groupId)).concat([
          ['path_method', path.pathMethod || ''],
        ])),
        {{
          batchId: path.batchId,
          pathId: path.pathId,
          groupId: coord.point.groupId,
          layerId: coord.point.layerId,
          sourcePane: 'box1-node',
          priority: 30,
        }},
      );
    }});

    if (rendererOptions.showSecondaryBranches) {{
      (path.branches || []).slice(0, rendererOptions.topK * 4).forEach((branch) => {{
        const bx = left + (branch.x || 0) * (right - left);
        const by = top + (branch.y || 0.5) * (bottom - top);
        ctx.save();
        ctx.beginPath();
        ctx.arc(bx, by, 2.4, 0, Math.PI * 2);
        ctx.fillStyle = rgba(promptStyle(branch).rgb, 0.34 * style.opacity);
        ctx.fill();
        ctx.restore();
      }});
    }}
  }}

  function layerX(layerId, left, right) {{
    const layers = payload.layers || [];
    const ordinal = layerOrdinal(layerId);
    const index = ordinal >= 0 ? ordinal : 0;
    return layers.length > 1 ? left + (index / (layers.length - 1)) * (right - left) : left + (right - left) / 2;
  }}

  function groupY(group, top, bottom) {{
    const y = Number(group?.yPosition);
    return top + (Number.isFinite(y) ? y : 0.5) * (bottom - top);
  }}

  function drawEdge(edge, left, right, top, bottom) {{
    const from = groupById(edge.fromNodeId || edge.fromGroupId);
    const to = groupById(edge.toNodeId || edge.toGroupId);
    if (!from || !to) return;
    const style = promptStyle(edge);
    const x1 = layerX(from.layerId, left, right);
    const y1 = groupY(from, top, bottom);
    const x2 = layerX(to.layerId, left, right);
    const y2 = groupY(to, top, bottom);
    const selectedEdge = selected.edgeId === edge.edgeId;
    const connected = selected.groupId && (selected.groupId === from.groupId || selected.groupId === to.groupId);
    const hovered = hoverTarget?.edgeId === edge.edgeId;
    const isApprox = edge.visualizationMode === 'scalar_approx' || edge.approximationReason;
    const weight = Math.max(0, Math.min(1, Number(edge.weight || 0)));
    const confidence = Math.max(0, Math.min(1, Number(edge.confidence || 0)));
    const alpha = selectedEdge ? 0.92 : hovered ? 0.78 : connected ? 0.58 : Math.max(0.10, weight * (isApprox ? 0.42 : 0.72));
    const finalAlpha = selectedEdge ? alpha : alpha * style.opacity;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    const midX = (x1 + x2) / 2;
    ctx.bezierCurveTo(midX, y1, midX, y2, x2, y2);
    ctx.strokeStyle = isApprox
      ? rgba(style.rgb, Math.max(0.16, finalAlpha * 0.72))
      : rgba(style.rgb, finalAlpha);
    ctx.lineWidth = selectedEdge ? 4.2 : Math.max(0.8, 0.8 + weight * 4.8);
    if (isApprox) ctx.setLineDash([5, 6]);
    ctx.shadowColor = isApprox ? 'transparent' : rgba(style.rgb, finalAlpha * 0.38);
    ctx.shadowBlur = selectedEdge ? 16 : 8;
    ctx.stroke();
    ctx.restore();
    addPathSegmentHitTarget(
      x1,
      y1,
      x2,
      y2,
      tooltipHtml('Edge', [
        ['from', from.groupId],
        ['to', to.groupId],
        ['batch_id', edge.batchId],
        ['prompt_id', edge.promptId],
        ['token_id', edge.tokenIndex],
        ...promptRows(edge),
        ['weight', fmtNumber(weight)],
        ['method', edge.method || ''],
        ['confidence', fmtNumber(confidence)],
        ['reason', trimText(edge.approximationReason || '', 36)],
        ...visualizationRows(edge),
      ]),
      {{
        edgeId: edge.edgeId,
        groupId: from.groupId,
        layerId: from.layerId,
      }},
    );
  }}

  function drawHeatmapCloud(left, right, top, bottom) {{
    const cells = payload.heatmap || [];
    cells.forEach((cell) => {{
      const x = layerX(`L${{cell.layer}}`, left, right);
      const y = top + Number(cell.y ?? 0.5) * (bottom - top);
      const intensity = Math.max(0, Math.min(1, Number(cell.normalizedActivation || 0)));
      const r = 3 + Math.sqrt(Math.max(1, Number(cell.count || 1))) * 1.8 + intensity * 6;
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(255, 184, 64, ${{0.08 + intensity * 0.42}})`;
      ctx.shadowColor = `rgba(255, 184, 64, ${{0.18 + intensity * 0.28}})`;
      ctx.shadowBlur = 10 + intensity * 18;
      ctx.fill();
      ctx.restore();
      addHitTarget(
        x - r - 4,
        y - r - 4,
        (r + 4) * 2,
        (r + 4) * 2,
        tooltipHtml('Aggregate heatmap', [
          ['layer', `L${{cell.layer}}`],
          ['node', cell.nodeId],
          ['count', cell.count],
          ['prompts', cell.promptCount],
          ...promptRows(cell),
          ...annotationRows(cell),
          ['max', fmtNumber(cell.activationMax)],
          ['mean', fmtNumber(cell.activationMean)],
          ['mode', 'aggregate_heatmap'],
        ]),
        {{ layerId: `L${{cell.layer}}`, groupId: cell.nodeId }},
      );
    }});
  }}

  function comparisonMarkersForLayer(layerId = null) {{
    const markers = Array.isArray(payload.comparePrompts?.comparisonMarkers)
      ? payload.comparePrompts.comparisonMarkers
      : [];
    if (!layerId) return markers;
    return markers.filter((marker) => marker.layerId === layerId);
  }}

  function comparisonLegendRows() {{
    const legend = Array.isArray(payload.comparePrompts?.legend) ? payload.comparePrompts.legend : [];
    if (legend.length) return legend;
    return [
      {{ label: 'Unique to Prompt A', color: '#FF4D5E', relation: 'unique_to_a' }},
      {{ label: 'Unique to Prompt B', color: '#A855F7', relation: 'unique_to_b' }},
      {{ label: 'Overlap', color: '#72F2B6', relation: 'overlap' }},
    ];
  }}

  function markerRgb(marker) {{
    if (Array.isArray(marker?.markerRgb) && marker.markerRgb.length >= 3) return marker.markerRgb;
    return hexToRgb(marker?.markerColor || '#FF4D5E');
  }}

  function comparisonMarkerTooltip(marker) {{
    return tooltipHtml(nodeTooltipTitle(marker), nodeTooltipRows(marker, groupById(marker.nodeId)).concat([
      ['relation', marker.relation],
      ['prompt_role', marker.promptRole],
      ['prompt', marker.promptName || `prompt ${{marker.promptId}}`],
      ['minor_activation', marker.isMinor ? 'yes' : 'no'],
      ['overlap_or_delta', marker.isDelta ? 'delta' : 'overlap'],
      ['reason', trimText(marker.approximationReason || '', 38)],
    ]));
  }}

  function drawComparisonMarker(marker, left, right, top, bottom, scale = 1) {{
    const rgb = markerRgb(marker);
    const size = Math.max(3, Number(marker.markerSize || 6) * scale);
    const point = clampedPoint(
      layerX(marker.layerId, left, right),
      top + Number(marker.y ?? 0.5) * (bottom - top),
      {{
        left: left + size + 8,
        right: right - size - 8,
        top: top + size + 8,
        bottom: bottom - size - 8,
      }},
    );
    const x = point.x;
    const y = point.y;
    const opacity = Math.max(0.16, Math.min(1, Number(marker.markerOpacity ?? 0.9)));
    ctx.save();
    ctx.fillStyle = rgba(rgb, opacity);
    ctx.strokeStyle = rgba(rgb, Math.min(1, opacity + 0.08));
    ctx.shadowColor = rgba(rgb, 0.38 * opacity);
    ctx.shadowBlur = marker.isMinor ? 6 : 16;
    ctx.beginPath();
    if (marker.markerShape === 'diamond') {{
      ctx.moveTo(x, y - size);
      ctx.lineTo(x + size, y);
      ctx.lineTo(x, y + size);
      ctx.lineTo(x - size, y);
      ctx.closePath();
    }} else {{
      ctx.arc(x, y, size, 0, Math.PI * 2);
    }}
    ctx.fill();
    if (marker.isMinor) {{
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }}
    ctx.restore();
    addHitTarget(
      x - size - 8,
      y - size - 8,
      (size + 8) * 2,
      (size + 8) * 2,
      comparisonMarkerTooltip(marker),
      {{
        layerId: marker.layerId,
        groupId: marker.nodeId,
        sourcePane: 'comparison',
        comparisonMarkerId: marker.markerId,
        priority: 30,
      }},
    );
  }}

  function drawComparisonMarkers(left, right, top, bottom, layerId = null, scale = 1) {{
    if (rendererOptions.visualizationMode !== 'compare_prompts') return;
    comparisonMarkersForLayer(layerId).forEach((marker) => drawComparisonMarker(marker, left, right, top, bottom, scale));
  }}

  function drawComparisonLayerMarker(marker, bounds, scale = 1) {{
    const rgb = markerRgb(marker);
    const size = Math.max(3, Number(marker.markerSize || 6) * scale);
    const laneOffset = marker.promptRole === 'B' ? 26 : 0;
    const x = clamp(bounds.left + 24 + laneOffset, bounds.left + size + 8, bounds.right - size - 8);
    const y = clamp(
      bounds.top + Number(marker.y ?? 0.5) * (bounds.bottom - bounds.top),
      bounds.top + size + 8,
      bounds.bottom - size - 8,
    );
    const opacity = Math.max(0.18, Math.min(1, Number(marker.markerOpacity ?? 0.9)));
    ctx.save();
    ctx.fillStyle = rgba(rgb, opacity);
    ctx.strokeStyle = rgba(rgb, Math.min(1, opacity + 0.10));
    ctx.shadowColor = rgba(rgb, 0.42 * opacity);
    ctx.shadowBlur = marker.isMinor ? 6 : 16;
    ctx.beginPath();
    if (marker.markerShape === 'diamond') {{
      ctx.moveTo(x, y - size);
      ctx.lineTo(x + size, y);
      ctx.lineTo(x, y + size);
      ctx.lineTo(x - size, y);
      ctx.closePath();
    }} else {{
      ctx.arc(x, y, size, 0, Math.PI * 2);
    }}
    ctx.fill();
    ctx.lineWidth = marker.isMinor ? 1.1 : 1.4;
    ctx.stroke();
    ctx.restore();
    addHitTarget(
      x - size - 8,
      y - size - 8,
      (size + 8) * 2,
      (size + 8) * 2,
      comparisonMarkerTooltip(marker),
      {{
        layerId: marker.layerId,
        groupId: marker.nodeId,
        sourcePane: 'comparison',
        comparisonMarkerId: marker.markerId,
        priority: 30,
      }},
    );
  }}

  function drawComparisonLayerMarkers(bounds, layerId, scale = 1) {{
    if (rendererOptions.visualizationMode !== 'compare_prompts') return;
    comparisonMarkersForLayer(layerId).forEach((marker) => drawComparisonLayerMarker(marker, bounds, scale));
  }}

  function comparisonVisibleCommonNodeIds() {{
    const ids = Array.isArray(payload.comparePrompts?.visibleCommonNodeIds)
      ? payload.comparePrompts.visibleCommonNodeIds
      : [];
    return new Set(ids.map((value) => String(value)));
  }}

  function comparisonGroupVisible(group) {{
    if (rendererOptions.visualizationMode !== 'compare_prompts') return true;
    return comparisonVisibleCommonNodeIds().has(String(group?.groupId || group?.nodeId || ''));
  }}

  function comparisonFilteredGroups(groups) {{
    if (rendererOptions.visualizationMode !== 'compare_prompts') return groups;
    return (groups || []).filter((group) => comparisonGroupVisible(group));
  }}

  function drawComparisonLegend(x, y) {{
    if (rendererOptions.visualizationMode !== 'compare_prompts') return;
    const rows = comparisonLegendRows();
    drawLabel('Red = unique to Prompt A', x, y, 'left', 'rgba(255, 96, 112, 0.94)', 11, 800);
    drawLabel('Purple = unique to Prompt B', x + 180, y, 'left', 'rgba(191, 140, 255, 0.94)', 11, 800);
    drawLabel(`Threshold ≥ ${{fmtNumber(payload.comparePrompts?.thresholdsUsed?.normalizedActivation ?? 0)}}`, x + 390, y, 'left', 'rgba(167, 180, 208, 0.82)', 11, 700);
    rows.slice(0, 3).forEach((row, index) => {{
      const rgb = hexToRgb(row.color);
      const sx = x + index * 132;
      ctx.save();
      ctx.beginPath();
      ctx.arc(sx, y + 21, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = rgba(rgb, 0.9);
      ctx.fill();
      ctx.restore();
      drawLabel(row.relation || row.label, sx + 10, y + 21, 'left', 'rgba(221, 231, 250, 0.82)', 10, 650);
    }});
  }}

  function drawOverviewNode(group, left, right, top, bottom) {{
    const cx = layerX(group.layerId, left, right);
    const cy = groupY(group, top, bottom);
    const style = promptStyle(group);
    const selectedGroup = selected.groupId === group.groupId;
    const connectedEdge = selected.edgeId && (() => {{
      const edge = edgeById(selected.edgeId);
      return edge && (edge.fromNodeId === group.groupId || edge.toNodeId === group.groupId);
    }})();
    const hovered = hoverTarget?.groupId === group.groupId;
    const activation = Math.max(0, Math.min(1, Number(group.normalizedActivation ?? group.activationValue ?? 0)));
    const radius = selectedGroup ? 6.8 : hovered || connectedEdge ? 5.8 : 3.2 + activation * 4.2;
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fillStyle = selectedGroup
      ? rgba(style.rgb, 0.96)
      : rgba(style.rgb, (0.28 + activation * 0.62) * style.opacity);
    ctx.shadowColor = rgba(style.rgb, 0.42 * style.opacity);
    ctx.shadowBlur = selectedGroup ? 18 : 8 + activation * 10;
    ctx.fill();
    if (selectedGroup || connectedEdge) {{
      ctx.beginPath();
      ctx.arc(cx, cy, radius + 4, 0, Math.PI * 2);
      ctx.strokeStyle = rgba(style.rgb, 0.70);
      ctx.lineWidth = 1.3;
      ctx.stroke();
    }}
    ctx.restore();
    addHitTarget(
      cx - radius - 8,
      cy - radius - 8,
      (radius + 8) * 2,
      (radius + 8) * 2,
      tooltipHtml(nodeTooltipTitle(group), nodeTooltipRows(group).concat([
        ['nodeRange', rangeText(group.nodeRange)],
        ['source', (group.sourceFields || []).join(', ')],
      ])),
      {{
        groupId: group.groupId,
        layerId: group.layerId,
        sourcePane: 'box1-node',
        priority: 30,
      }},
    );
  }}

  function drawFret(layer, index, total, left, right, top, bottom) {{
    const x = total > 1 ? left + (index / (total - 1)) * (right - left) : left + (right - left) / 2;
    const selectedLayer = selected.layerId === layer.layerId;
    const hovered = hoverTarget?.layerId === layer.layerId;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x, top - 10);
    ctx.lineTo(x, bottom + 12);
    ctx.strokeStyle = selectedLayer
      ? 'rgba(140, 230, 255, 0.86)'
      : hovered
        ? 'rgba(122, 183, 255, 0.66)'
        : 'rgba(138, 150, 186, 0.30)';
    ctx.lineWidth = selectedLayer ? 2.8 : 1.2;
    ctx.shadowColor = selectedLayer ? 'rgba(98, 220, 255, 0.36)' : 'transparent';
    ctx.shadowBlur = selectedLayer ? 14 : 0;
    ctx.stroke();
    ctx.restore();

    drawLabel(layer.name || layer.layerId || `L${{index}}`, x, bottom + 28, 'center', selectedLayer ? 'rgba(234, 247, 255, 0.98)' : 'rgba(179, 190, 221, 0.80)', 11, 700);
    addHitTarget(
      x - 22,
      top - 14,
      44,
      bottom - top + 50,
      tooltipHtml('Layer', [
        ['layer', layer.layerId],
        ['nodes', layer.groupCount || 0],
        ['density', fmtNumber(layer.activationDensity || 0)],
        ...visualizationRows(layer),
      ]),
      {{ layerId: layer.layerId }},
    );
  }}

  function groupActivation(group, layerGroups = []) {{
    if (Object.prototype.hasOwnProperty.call(group || {{}}, 'normalizedActivation')) {{
      const normalized = Number(group.normalizedActivation);
      if (Number.isFinite(normalized)) return Math.max(0, Math.min(1, normalized));
    }}
    const raw = Number(group?.activationValue ?? group?.activation);
    if (!Number.isFinite(raw) || raw <= 0) return 0;
    const maxRaw = Math.max(0, ...layerGroups.map((item) => Number(item?.activationValue ?? item?.activation)).filter((value) => Number.isFinite(value)));
    return maxRaw > 0 ? Math.max(0, Math.min(1, raw / maxRaw)) : 0;
  }}

  function box2Radius(activation, selectedGroup = false, hovered = false) {{
    const base = 2.8 + Math.sqrt(Math.max(0, activation)) * 7.4;
    const hoverLift = hovered ? 1.2 : 0;
    return selectedGroup ? Math.max(base + hoverLift, 6.4) : base + hoverLift;
  }}

  function box2Alpha(activation) {{
    return 0.16 + Math.max(0, Math.min(1, activation)) * 0.72;
  }}

  function selectedGroupOutline(cx, cy, radius) {{
    ctx.beginPath();
    ctx.arc(cx, cy, radius + 4.5, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(218, 249, 255, 0.78)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }}

  function box2NodeRenderDiagnostics(group) {{
    const hasNormalized = Object.prototype.hasOwnProperty.call(group || {{}}, 'normalizedActivation') && Number.isFinite(Number(group?.normalizedActivation));
    const hasRaw = Number.isFinite(Number(group?.activationValue ?? group?.activation));
    if (hasNormalized) return 'normalized_activation';
    if (hasRaw) return 'raw_activation_layer_normalized';
    return 'activation unavailable';
  }}

  function valueList(values) {{
    const list = Array.isArray(values) ? values : [];
    const unique = [];
    list.forEach((value) => {{
      if (value === null || value === undefined || value === '') return;
      const text = String(value);
      if (!unique.includes(text)) unique.push(text);
    }});
    return unique;
  }}

  function box2PromptEntries(group) {{
    const entries = Array.isArray(group?.promptActivations) ? group.promptActivations : [];
    if (entries.length) return entries;
    return [{{
      promptId: group?.promptId,
      batchId: group?.batchId,
      tokenIndex: group?.tokenIndex,
      tokenId: group?.tokenIndex,
      promptText: group?.promptText,
      promptPreview: group?.promptPreview,
      activationValue: group?.activationValue,
      normalizedActivation: group?.normalizedActivation,
      promptColor: group?.promptColor,
      promptRgb: group?.promptRgb,
      promptOpacity: group?.promptOpacity,
      promptDash: group?.promptDash,
    }}];
  }}

  function box2ColorStyle(group, activation) {{
    if (rendererOptions.visualizationMode === 'aggregate_heatmap' || payload.diagnostics?.promptColorMode === 'aggregate') {{
      return {{ color: '#FFB840', rgb: [255, 184, 64], opacity: 1, dash: [] }};
    }}
    if (rendererOptions.visualizationMode === 'batch_overlay') {{
      const entries = box2PromptEntries(group);
      return promptStyle(entries[0] || group);
    }}
    return promptStyle(group);
  }}

  function drawPromptOverlapMarkers(cx, cy, radius, group) {{
    if (rendererOptions.visualizationMode !== 'batch_overlay') return;
    const entries = box2PromptEntries(group);
    const promptIds = valueList(entries.map((entry) => entry.promptId));
    if (promptIds.length <= 1) return;
    const limit = Math.min(entries.length, 5);
    for (let index = 0; index < limit; index++) {{
      const entry = entries[index];
      const style = promptStyle(entry);
      const angle = (-Math.PI / 2) + (index / Math.max(limit, 1)) * Math.PI * 2;
      const mx = cx + Math.cos(angle) * (radius + 6);
      const my = cy + Math.sin(angle) * (radius + 6);
      ctx.save();
      ctx.beginPath();
      ctx.arc(mx, my, 2.4, 0, Math.PI * 2);
      ctx.fillStyle = rgba(style.rgb, 0.94 * style.opacity);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(mx, my, 3.8, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(5, 9, 18, 0.86)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.restore();
    }}
  }}

  function drawGroupDot(group, index, total, x, y, w, h, layerGroups = []) {{
    const cols = Math.max(1, Math.min(18, Math.ceil(Math.sqrt(total * 2.2))));
    const rows = Math.max(1, Math.ceil(total / cols));
    const col = index % cols;
    const row = Math.floor(index / cols);
    const cellW = w / cols;
    const cellH = h / rows;
    const cx = x + col * cellW + cellW / 2;
    const cy = y + row * cellH + cellH / 2;
    const selectedGroup = selected.groupId === group.groupId;
    const hovered = hoverTarget?.groupId === group.groupId;
    const activation = groupActivation(group, layerGroups);
    const radius = box2Radius(activation, selectedGroup, hovered);
    const alpha = box2Alpha(activation);
    const style = box2ColorStyle(group, activation);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fillStyle = rgba(style.rgb, alpha * style.opacity);
    ctx.shadowColor = rgba(style.rgb, (0.16 + activation * 0.46) * style.opacity);
    ctx.shadowBlur = 5 + activation * 18 + (selectedGroup ? 5 : 0);
    ctx.fill();
    drawPromptOverlapMarkers(cx, cy, radius, group);
    if (selectedGroup) {{
      selectedGroupOutline(cx, cy, radius);
    }}
    ctx.restore();
    const promptEntries = box2PromptEntries(group);
    const promptIds = valueList(group.promptIds || promptEntries.map((entry) => entry.promptId));
    const batchIds = valueList(group.batchIds || promptEntries.map((entry) => entry.batchId));
    const tokenIds = valueList(group.tokenIds || promptEntries.map((entry) => entry.tokenIndex ?? entry.tokenId));

    addHitTarget(
      cx - radius - 8,
      cy - radius - 8,
      (radius + 8) * 2,
      (radius + 8) * 2,
      tooltipHtml('Group', [
        ['node_id', group.nodeId || group.groupId],
        ['cluster_id', group.clusterId],
        ['group', group.groupId],
        ['layer', group.layerId],
        ['batch_id', group.batchId],
        ['prompt_id', group.promptId],
        ['token_id', group.tokenIndex],
        ['prompt_id(s)', promptIds.join(', ')],
        ['batch_id(s)', batchIds.join(', ')],
        ['token_id(s)', tokenIds.join(', ')],
        ['overlap prompts', group.promptOverlapCount || promptIds.length || 0],
        ...promptRows(group),
        ...annotationRows(group),
        ['batches', group.batchParticipation || 0],
        ['activation', fmtNumber(group.activationValue || 0)],
        ['normalized', fmtNumber(group.normalizedActivation || 0)],
        ['box2 activation source', box2NodeRenderDiagnostics(group)],
        ['tokenRange', rangeText(group.tokenRange)],
        ['nodeRange', rangeText(group.nodeRange)],
        ['confidence', fmtNumber(group.confidence || 0)],
        ['source', (group.sourceFields || []).join(', ')],
        ['reason', trimText(group.approximationReason || '', 38)],
        ['attr', fmtNumber(group.attributionScore || 0)],
        ...visualizationRows(group),
      ]),
      {{
        groupId: group.groupId,
        layerId: group.layerId,
        sourcePane: 'box2',
      }},
    );
  }}

  function drawSelectedTarget(x, y, groupId, bounds = null) {{
    const selectedGroup = groupById(groupId);
    const selectedLayer = layerById(selected.layerId);
    const selectedPath = rendererOptions.visualizationMode === 'aggregate_heatmap' ? null : pathByBatchId(selected.batchId);
    const selectedEdge = edgeById(selected.edgeId);
    const points = selectedPath?.points || [];
    const currentIndex = points.findIndex((point) => point.layerId === selected.layerId);
    const previewPoints = currentIndex >= 0
      ? points.slice(Math.max(0, currentIndex - 1), currentIndex + 2)
      : points.slice(0, 3);

    if (rendererOptions.visualizationMode !== 'aggregate_heatmap' && previewPoints.length > 1) {{
      const previewBounds = bounds || {{ left: x - 150, right: x + 150, top: y - 58, bottom: y + 58 }};
      const startX = clamp(x - 120, previewBounds.left, previewBounds.right);
      const span = Math.min(240, previewBounds.right - previewBounds.left);
      const baseGroupIndex = Number(previewPoints[0]?.groupIndex);
      const groupIndexBase = Number.isFinite(baseGroupIndex) ? baseGroupIndex : 0;
      withPanelClip(previewBounds, () => {{
        ctx.save();
        ctx.beginPath();
        previewPoints.forEach((point, index) => {{
          const rawGroupIndex = Number(point?.groupIndex);
          const groupIndexOffset = Number.isFinite(rawGroupIndex) ? rawGroupIndex - groupIndexBase : 0;
          const px = startX + (previewPoints.length === 1 ? span / 2 : (index / (previewPoints.length - 1)) * span);
          const py = y + groupIndexOffset * 18;
          const local = clampedPoint(px, py, previewBounds);
          if (index === 0) ctx.moveTo(local.x, local.y);
          else ctx.lineTo(local.x, local.y);
        }});
        ctx.strokeStyle = 'rgba(98, 228, 255, 0.65)';
        ctx.lineWidth = 3;
        ctx.shadowColor = 'rgba(79, 214, 255, 0.30)';
        ctx.shadowBlur = 12;
        ctx.stroke();
        ctx.restore();
      }});
    }}

    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, 28, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(13, 23, 43, 0.92)';
    ctx.shadowColor = 'rgba(87, 227, 255, 0.45)';
    ctx.shadowBlur = 22;
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, 28, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(120, 230, 255, 0.72)';
    ctx.lineWidth = 2.4;
    ctx.stroke();
    ctx.restore();

    drawLabel(selectedGroup?.groupId || 'No group', x, y - 8, 'center', 'rgba(236, 246, 255, 0.96)', 13, 700);
    if (selectedLayer) {{
      drawLabel(selectedLayer.name || selectedLayer.layerId, x - 132, y, 'left', 'rgba(158, 173, 205, 0.72)', 11, 600);
    }}
  }}

  function selectedDiagnostics() {{
    const base = payload.diagnostics || {{}};
    const selectedLayer = layerById(selected.layerId) || base.selectedLayer || null;
    const selectedGroup = groupById(selected.groupId) || base.selectedGroup || null;
    const selectedBatch = batchById(selected.batchId) || base.selectedBatch || null;
    const selectedPath = pathByBatchId(selected.batchId) || null;
    const selectedEdge = edgeById(selected.edgeId) || null;
    const pathPoints = selectedPath?.points || [];
    const selectedPoint = pathPoints.find((point) => point.groupId === selected.groupId)
      || pathPoints.find((point) => point.layerId === selected.layerId)
      || pathPoints[0]
      || null;

    return {{
      ...base,
      selectedBatch,
      selectedLayer,
      selectedGroup,
      selectedPath,
      activationValue: selectedPoint?.activationValue ?? selectedGroup?.activationValue ?? base.activationValue ?? 0,
      attributionScore: selectedGroup?.attributionScore ?? selectedPath?.attributionScore ?? base.attributionScore ?? 0,
      confidence: selectedPath?.confidence ?? base.confidence ?? 0,
      visualizationMode: selectedPoint?.visualizationMode || selectedGroup?.visualizationMode || selectedLayer?.visualizationMode || selectedPath?.visualizationMode || base.visualizationMode || payload.visualizationMode || '',
      selectedEdge,
      promptText: selectedEdge?.promptText || selectedPoint?.promptText || selectedPath?.promptText || selectedGroup?.promptText || '',
      promptPreviewList: selectedEdge?.promptPreviewList || selectedPoint?.promptPreviewList || selectedPath?.promptPreviewList || selectedGroup?.promptPreviewList || [],
      annotationTags: selectedGroup?.annotationTags || [],
      annotationNote: selectedGroup?.annotationNote || '',
      annotationMatchType: selectedGroup?.annotationMatchType || 'none',
      sourceToken: selectedPoint?.token || base.sourceToken || '',
      destinationToken: selectedBatch?.outputToken || base.destinationToken || '',
    }};
  }}

  function pathForPromptHit(entry, group) {{
    const promptId = entry?.promptId;
    const batchId = entry?.batchId;
    const tokenId = entry?.tokenIndex ?? entry?.tokenId;
    return (payload.activationPaths || []).find((path) => {{
      if (promptId !== null && promptId !== undefined && String(path.promptId) !== String(promptId)) return false;
      if (batchId !== null && batchId !== undefined && String(path.batchId) !== String(batchId)) return false;
      if (tokenId !== null && tokenId !== undefined && Number(path.tokenIndex ?? path.tokenId) !== Number(tokenId)) return false;
      const points = Array.isArray(path.points) ? path.points : [];
      return points.some((point) => String(point.groupId || point.nodeId) === String(group?.groupId || group?.nodeId));
    }}) || null;
  }}

  function promptHitsForGroup(group) {{
    if (!group) return [];
    const entries = box2PromptEntries(group).filter((entry) => {{
      return (entry?.promptId !== null && entry?.promptId !== undefined)
        || entry?.batchId
        || (entry?.tokenIndex !== null && entry?.tokenIndex !== undefined)
        || (entry?.tokenId !== null && entry?.tokenId !== undefined)
        || entry?.promptText
        || entry?.promptPreview;
    }});
    return entries.map((entry) => {{
      const path = pathForPromptHit(entry, group);
      const batch = batchById(entry.batchId);
      const promptTextValue = entry.promptText || group.promptText || '';
      return {{
        run_id: payload.diagnostics?.runId || '',
        prompt_id: entry.promptId,
        batch_id: entry.batchId,
        token_id: entry.tokenIndex ?? entry.tokenId,
        token_text: entry.tokenText || entry.token || group.token || '',
        prompt_text: promptTextValue,
        prompt_excerpt: entry.promptPreview || trimText(promptTextValue, 260),
        output_token: path?.outputToken || batch?.outputToken || '',
        activation: Number(entry.activationValue ?? entry.activation ?? group.activationValue ?? 0),
        normalized_activation: Number(entry.normalizedActivation ?? group.normalizedActivation ?? 0),
        layer: entry.layerId || group.layerId,
        cluster_id: entry.clusterId ?? group.clusterId,
        node_id: entry.nodeId || group.nodeId || group.groupId,
        node_range: group.nodeRange,
        path_id: path?.pathId || '',
      }};
    }}).sort((left, right) => {{
      const activationDelta = Number(right.activation || 0) - Number(left.activation || 0);
      if (activationDelta) return activationDelta;
      const promptDelta = String(left.prompt_id ?? '').localeCompare(String(right.prompt_id ?? ''), undefined, {{ numeric: true }});
      if (promptDelta) return promptDelta;
      return Number(left.token_id ?? -1) - Number(right.token_id ?? -1);
    }});
  }}

  function activationRank(group) {{
    if (!group) return null;
    const ranked = groupsForLayer(group.layerId).slice().sort((left, right) => groupActivationValue(right) - groupActivationValue(left));
    const index = ranked.findIndex((item) => item.groupId === group.groupId);
    return index >= 0 ? index + 1 : null;
  }}

  function activationPercentile(group) {{
    if (!group) return null;
    const values = groupsForLayer(group.layerId).map(groupActivationValue).sort((left, right) => left - right);
    if (!values.length) return null;
    const activation = groupActivationValue(group);
    const belowOrEqual = values.filter((value) => value <= activation).length;
    return (belowOrEqual / values.length) * 100;
  }}

  function selectedNodeDetails() {{
    const group = groupById(selected.groupId) || payload.diagnostics?.selectedGroup || null;
    const selectedLayer = layerById(selected.layerId) || payload.diagnostics?.selectedLayer || null;
    const hits = promptHitsForGroup(group);
    const initialDetails = payload.selectedNodeDetails || {{}};
    const hitActivations = hits.map((hit) => Number(hit.activation || 0));
    const activationValue = group ? groupActivationValue(group) : null;
    const summaryValues = hitActivations.length ? hitActivations : (activationValue === null ? [] : [activationValue]);
    const dataMode = payload.dataMode || payload.diagnostics?.dataMode || '';
    const aggregated = dataMode === 'aggregated' || payload.diagnostics?.data_granularity === 'aggregated';
    const unavailableReason = hits.length
      ? ''
      : aggregated
        ? 'Prompt-level hits unavailable because this trace is aggregated.'
        : (initialDetails.promptHitsUnavailableReason || 'Prompt-level hits unavailable for this node.');
    return {{
      selected: {{
        model: payload.modelMeta?.modelName || payload.diagnostics?.model || '',
        backend: payload.modelMeta?.backend || payload.diagnostics?.backend || '',
        run_id: payload.diagnostics?.runId || '',
        layer: group?.layerId || selectedLayer?.layerId || selected.layerId,
        cluster_id: group?.clusterId,
        node_id: group?.nodeId || group?.groupId,
        node_range: group?.nodeRange,
        group_label: group?.label || group?.name || '',
        match: group?.annotationMatchType || 'none',
        confidence: group?.confidence ?? payload.diagnostics?.confidence,
        visualization_mode: group?.visualizationMode || payload.visualizationMode || '',
        annotation_tags: Array.isArray(group?.annotationTags) ? group.annotationTags : [],
        annotation_note: group?.annotationNote || '',
      }},
      activationSummary: {{
        activation: activationValue,
        normalized_activation: group?.normalizedActivation ?? null,
        activation_rank_within_selected_layer: activationRank(group),
        activation_percentile: activationPercentile(group),
        prompt_hit_count: hits.length,
        max_activation: summaryValues.length ? Math.max(...summaryValues) : null,
        mean_activation: summaryValues.length ? summaryValues.reduce((total, value) => total + value, 0) / summaryValues.length : null,
        median_activation: summaryValues.length ? summaryValues.slice().sort((a, b) => a - b)[Math.floor(summaryValues.length / 2)] : null,
      }},
      promptLevelHitsAvailable: Boolean(hits.length),
      promptHitsUnavailableReason: unavailableReason,
      promptHits: hits,
      annotation: {{
        tags: Array.isArray(group?.annotationTags) ? group.annotationTags : [],
        note: group?.annotationNote || '',
        match_type: group?.annotationMatchType || 'none',
      }},
    }};
  }}

  function drawSmallRow(label, value, x, y, width, valueColor = 'rgba(238, 245, 255, 0.94)') {{
    drawLabel(label, x, y, 'left', 'rgba(155, 169, 199, 0.78)', 10, 700);
    drawLabel(displayValue(value), x + width, y, 'right', valueColor, 11, 650);
  }}

  function drawWrappedText(text, x, y, maxWidth, lineHeight = 14, maxLines = 2, color = 'rgba(221, 231, 250, 0.88)', size = 11, weight = 500) {{
    const words = String(text || 'unavailable').replace(/\\s+/g, ' ').trim().split(' ');
    const lines = [];
    let line = '';
    ctx.save();
    ctx.font = `${{weight}} ${{size}}px Inter, sans-serif`;
    words.forEach((word) => {{
      const candidate = line ? `${{line}} ${{word}}` : word;
      if (ctx.measureText(candidate).width <= maxWidth || !line) {{
        line = candidate;
      }} else {{
        lines.push(line);
        line = word;
      }}
    }});
    if (line) lines.push(line);
    ctx.fillStyle = color;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    lines.slice(0, maxLines).forEach((value, index) => {{
      const suffix = index === maxLines - 1 && lines.length > maxLines ? '...' : '';
      ctx.fillText(value + suffix, x, y + index * lineHeight);
    }});
    ctx.restore();
    return Math.min(lines.length, maxLines) * lineHeight;
  }}

  function drawSelectedGroupInfo(bounds, details = selectedNodeDetails()) {{
    drawLabel('Selected node / group', bounds.left, bounds.top + 10, 'left', 'rgba(141, 228, 255, 0.86)', 11, 800);
    const selectedInfo = details.selected || {{}};
    const summary = details.activationSummary || {{}};
    const rows = [
      ['layer', selectedInfo.layer],
      ['cluster_id', selectedInfo.cluster_id],
      ['node_id', selectedInfo.node_id],
      ['node_range', selectedInfo.node_range],
      ['group label', selectedInfo.group_label],
      ['tags', (selectedInfo.annotation_tags || []).join(', ')],
      ['note', trimText(selectedInfo.annotation_note || '', 44)],
      ['activation', fmtOptionalNumber(summary.activation)],
      ['normalized', fmtOptionalNumber(summary.normalized_activation)],
    ];
    rows.forEach((row, index) => drawSmallRow(row[0], row[1], bounds.left, bounds.top + 34 + index * 19, Math.max(84, bounds.right - bounds.left - 8)));
  }}

  function drawComparisonDiffSummary(content, topY) {{
    if (rendererOptions.visualizationMode !== 'compare_prompts') return;
    const compare = payload.comparePrompts || {{}};
    const counts = compare.counts || {{}};
    drawLabel('Comparison diff', content.left, topY, 'left', 'rgba(141, 228, 255, 0.86)', 11, 800);
    const rows = [
      ['Prompt A', compare.selectedPromptId],
      ['Prompt B', compare.comparePromptId],
      ['A-only', counts.uniqueToA ?? 0],
      ['B-only', counts.uniqueToB ?? 0],
      ['minor A', counts.minorUniqueToA ?? 0],
      ['minor B', counts.minorUniqueToB ?? 0],
      ['overlap', counts.overlap ?? 0],
    ];
    rows.forEach((row, index) => {{
      const x = content.left + (index % 4) * 170;
      const y = topY + 24 + Math.floor(index / 4) * 18;
      drawSmallRow(row[0], row[1], x, y, 120);
    }});
  }}

  function markdownText(value) {{
    return displayValue(value).replace(/\\s+/g, ' ').trim();
  }}

  function markdownCell(value) {{
    return markdownText(value).replaceAll('|', '\\\\|');
  }}

  function markdownLine(label, value) {{
    return `- **${{label}}:** ${{markdownText(value)}}`;
  }}

  function currentMapMarkdown() {{
    const details = selectedNodeDetails();
    const selectedInfo = details.selected || {{}};
    const summary = details.activationSummary || {{}};
    const annotation = details.annotation || {{}};
    const compare = payload.comparePrompts || {{}};
    const counts = compare.counts || {{}};
    const hits = sortPromptHits(Array.isArray(details.promptHits) ? details.promptHits : []);
    const lines = [];
    lines.push('# Glass Skull Map Selection', '');
    lines.push('## Map context');
    lines.push(markdownLine('visualization_mode', rendererOptions.visualizationMode));
    lines.push(markdownLine('selected_layer', selected.layerId));
    lines.push(markdownLine('selected_group', selected.groupId));
    lines.push(markdownLine('selected_batch', selected.batchId));
    lines.push('');
    lines.push('## Selected node / group');
    [
      ['model', selectedInfo.model],
      ['backend', selectedInfo.backend],
      ['run_id', selectedInfo.run_id],
      ['layer', selectedInfo.layer],
      ['cluster_id', selectedInfo.cluster_id],
      ['node_id', selectedInfo.node_id],
      ['node_range', selectedInfo.node_range],
      ['match', selectedInfo.match],
      ['confidence', fmtOptionalNumber(selectedInfo.confidence)],
      ['confidence_label', selectedInfo.confidence_label],
      ['data_mode', selectedInfo.data_mode],
      ['trace_source', selectedInfo.trace_source],
      ['visualization', selectedInfo.visualization_mode],
    ].forEach((row) => lines.push(markdownLine(row[0], row[1])));
    lines.push('');
    lines.push('## Activation summary');
    [
      ['activation', fmtOptionalNumber(summary.activation)],
      ['normalized', fmtOptionalNumber(summary.normalized_activation)],
      ['rank', summary.activation_rank_within_selected_layer],
      ['percentile', summary.activation_percentile === null || summary.activation_percentile === undefined ? 'unavailable' : `${{fmtNumber(summary.activation_percentile)}}%`],
      ['prompt_hits', summary.prompt_hit_count],
      ['max_activation', fmtOptionalNumber(summary.max_activation)],
      ['mean_activation', fmtOptionalNumber(summary.mean_activation)],
      ['median_activation', fmtOptionalNumber(summary.median_activation)],
    ].forEach((row) => lines.push(markdownLine(row[0], row[1])));
    lines.push('');
    lines.push('## Annotation');
    lines.push(markdownLine('match_type', annotation.match_type || 'none'));
    lines.push(markdownLine('tags', Array.isArray(annotation.tags) && annotation.tags.length ? annotation.tags.join(', ') : 'unavailable'));
    lines.push(markdownLine('note', annotation.note || 'unavailable'));
    if (rendererOptions.visualizationMode === 'compare_prompts') {{
      lines.push('');
      lines.push('## Comparison diff');
      [
        ['prompt_a', compare.selectedPromptId],
        ['prompt_b', compare.comparePromptId],
        ['unique_to_a', counts.uniqueToA ?? 0],
        ['unique_to_b', counts.uniqueToB ?? 0],
        ['minor_unique_to_a', counts.minorUniqueToA ?? 0],
        ['minor_unique_to_b', counts.minorUniqueToB ?? 0],
        ['overlap', counts.overlap ?? 0],
        ['threshold_normalized_activation', compare.thresholdsUsed?.normalizedActivation],
      ].forEach((row) => lines.push(markdownLine(row[0], row[1])));
    }}
    lines.push('');
    lines.push('## Prompt hits');
    lines.push(markdownLine('sort', box5SortMode === 'prompt_numeric' ? 'numeric order' : 'activation order'));
    if (!hits.length) {{
      lines.push(details.promptHitsUnavailableReason || 'Prompt-level hits unavailable.');
    }} else {{
      lines.push('');
      lines.push('| activation | normalized | prompt_id | batch_id | token_id | path_id | layer | node_id | cluster_id | text |');
      lines.push('|---:|---:|---|---|---|---|---|---|---|---|');
      hits.forEach((hit) => {{
        const text = `${{hit.token_text ? `token ${{hit.token_text}} | ` : ''}}${{hit.output_token ? `output ${{hit.output_token}} | ` : ''}}${{hit.prompt_excerpt || hit.prompt_text || 'unavailable'}}`;
        lines.push(`| ${{markdownCell(fmtOptionalNumber(hit.activation))}} | ${{markdownCell(fmtOptionalNumber(hit.normalized_activation))}} | ${{markdownCell(hit.prompt_id)}} | ${{markdownCell(hit.batch_id)}} | ${{markdownCell(hit.token_id)}} | ${{markdownCell(hit.path_id)}} | ${{markdownCell(hit.layer)}} | ${{markdownCell(hit.node_id)}} | ${{markdownCell(hit.cluster_id)}} | ${{markdownCell(text)}} |`);
      }});
    }}
    return lines.join('\\n');
  }}

  function fallbackCopyText(text) {{
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', 'readonly');
    area.style.position = 'fixed';
    area.style.left = '-9999px';
    document.body.appendChild(area);
    area.select();
    let copied = false;
    try {{
      copied = document.execCommand('copy');
    }} catch (error) {{
      copied = false;
    }}
    document.body.removeChild(area);
    return copied;
  }}

  function setCopyStatus(message) {{
    copyStatusMessage = message;
    copyStatusUntil = Date.now() + 2200;
    requestAnimationFrame(drawAll);
  }}

  async function copyCurrentMapMarkdown() {{
    const markdown = currentMapMarkdown();
    try {{
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        await navigator.clipboard.writeText(markdown);
      }} else if (!fallbackCopyText(markdown)) {{
        throw new Error('clipboard unavailable');
      }}
      setCopyStatus('Copied Markdown');
    }} catch (error) {{
      setCopyStatus(fallbackCopyText(markdown) ? 'Copied Markdown' : 'Copy failed');
    }}
  }}

  async function copyNodeId(target) {{
    const nodeId = mapNodeId(target);
    if (!nodeId) {{
      setCopyStatus('Copy failed');
      return;
    }}
    try {{
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        await navigator.clipboard.writeText(nodeId);
      }} else if (!fallbackCopyText(nodeId)) {{
        throw new Error('clipboard unavailable');
      }}
      setCopyStatus('Copied node ID');
    }} catch (error) {{
      setCopyStatus(fallbackCopyText(nodeId) ? 'Copied node ID' : 'Copy failed');
    }}
  }}

  function drawMapCopyButton(x, y, w, h) {{
    ctx.save();
    roundedPath(x, y, w, h, 7);
    ctx.fillStyle = 'rgba(98, 228, 255, 0.14)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(98, 228, 255, 0.34)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();
    drawLabel('Copy MD', x + w / 2, y + h / 2 + 0.5, 'center', 'rgba(218, 248, 255, 0.96)', 10, 800);
    addHitTarget(
      x,
      y,
      w,
      h,
      tooltipHtml('Copy map Markdown', [
        ['scope', 'current map selection'],
        ['includes', 'Box 4 and Box 5 data'],
      ]),
      {{
        sourcePane: 'box4',
        copyMapMarkdown: true,
      }},
    );
  }}

  function drawDiagnosticText(x, y, d) {{
    const state = effectiveVisualizationState(d);
    const rows = [
      ['visualizationMode', state.mode || ''],
      ['dataMode', payload.dataMode || d.dataMode || ''],
      ['promptColorMode', d.promptColorMode || ''],
      ['promptColorCount', d.promptColorCount ?? ''],
      ['paletteSize', d.paletteSize ?? ''],
      ['colorsReused', d.colorsReused ?? false],
      ['selectedBatch', d.selectedBatch?.batchId || selected.batchId || ''],
      ['selectedPrompt', rendererOptions.selectedPromptId ?? d.selectedPromptId ?? ''],
      ['selectedToken', rendererOptions.selectedTokenId ?? d.selectedTokenId ?? ''],
      ['selectedLayer', d.selectedLayer?.layerId || selected.layerId || ''],
      ['selectedGroup', d.selectedGroup?.groupId || selected.groupId || ''],
      ['promptText', trimText(d.promptText || '', 72)],
      ['annotationMatch', d.annotationMatchType || 'none'],
      ['annotationTags', Array.isArray(d.annotationTags) ? d.annotationTags.join(', ') : ''],
      ['annotationNote', trimText(d.annotationNote || '', 72)],
      ['activationValue', fmtNumber(d.activationValue || 0)],
      ['attributionScore', fmtNumber(d.attributionScore || 0)],
      ['confidence', fmtNumber(d.confidence || 0)],
      ['selectedEdge', d.selectedEdge?.edgeId || selected.edgeId || ''],
      ['edgeWeight', d.selectedEdge ? fmtNumber(d.selectedEdge.weight || 0) : ''],
	      ['edgeMethod', d.selectedEdge?.method || ''],
	      ['sourceToken', trimText(d.sourceToken || '', 24)],
	      ['destinationToken', trimText(d.destinationToken || '', 24)],
	      ['model', trimText(d.modelMeta?.modelName || '', 24)],
	      ['uiSelectedModelPath', trimText(d.uiSelectedModelPath || '', 58)],
	      ['uiSelectedModelName', trimText(d.uiSelectedModelName || '', 36)],
	      ['backendProcessModelPath', trimText(d.backendProcessModelPath || '', 58)],
	      ['backendInfoModelPath', trimText(d.backendInfoModelPath || '', 58)],
	      ['backendInfoModelName', trimText(d.backendInfoModelName || '', 36)],
	      ['activeModelFingerprint', trimText(d.activeModelFingerprint || '', 36)],
	      ['ggufArchitecture', d.ggufArchitecture || ''],
	      ['ggufLayerCount', d.ggufLayerCount ?? ''],
	      ['backendInfoLayerCount', d.backendInfoLayerCount ?? ''],
	      ['traceRequested', `${{d.traceRequestedMinLayer ?? ''}}..${{d.traceRequestedMaxLayer ?? ''}} (${{d.traceRequestedLayerCount ?? 0}})`],
	      ['traceReturned', `${{d.traceReturnedMinLayer ?? ''}}..${{d.traceReturnedMaxLayer ?? ''}} (${{d.traceReturnedLayerCount ?? 0}})`],
	      ['rendererLayers', `${{d.rendererMinLayer ?? ''}}..${{d.rendererMaxLayer ?? ''}} (${{d.rendererLayerCount ?? d.renderLayerCount ?? 0}})`],
	      ['modelIdentityMismatch', d.modelIdentityMismatch ?? false],
	      ['layerMismatchWarning', trimText(d.layerMismatchWarning || '', 58)],
	      ['staleCacheSuspected', d.staleCacheSuspected ?? false],
	    ];
    (payload.diagnostics?.warnings || []).forEach((warning, index) => {{
      rows.push([`warning${{index + 1}}`, trimText(warning, 58)]);
    }});
    if (state.reason) {{
      rows.push(['unavailableReason', trimText(state.reason, 42)]);
    }}
    ctx.save();
    ctx.fillStyle = 'rgba(224, 231, 244, 0.90)';
    ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    rows.forEach((row, index) => {{
      ctx.fillText(`${{row[0]}}: ${{row[1]}}`, x, y + index * 18);
    }});
    ctx.restore();
  }}

  function drawOverview(rect) {{
    const x = 12, y = 104, w = rect.width - 24, h = Math.max(480, rect.height * 0.32);
    panel(x, y, w, h);
    const layers = payload.layers || [];
    const edges = filteredEdges();
    const paths = filteredPaths();
    const groups = comparisonFilteredGroups(payload.nodeGroups || []);
    const left = x + 56, right = x + w - 56, top = y + 48, bottom = y + h - 54;

    ctx.save();
    for (let i = 0; i < 5; i++) {{
      const gy = top + (i / 4) * (bottom - top);
      ctx.beginPath();
      ctx.moveTo(left, gy);
      ctx.lineTo(right, gy);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.03)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }}
    ctx.restore();

    const overviewBounds = {{ left, right, top, bottom }};
    withPanelClip(overviewBounds, () => {{
      if (shouldDrawHeatmap()) {{
        drawHeatmapCloud(left, right, top, bottom);
      }}
      if (rendererOptions.visualizationMode !== 'aggregate_heatmap') {{
        edges.forEach((edge) => drawEdge(edge, left, right, top, bottom));
        paths.forEach((path, index) => drawPath(path, left, right, top, bottom, index));
      }}
      groups.forEach((group) => drawOverviewNode(group, left, right, top, bottom));
      drawComparisonMarkers(left, right, top, bottom, null, 1);
    }});
    layers.forEach((layer, index) => drawFret(layer, index, layers.length, left, right, top, bottom));
    drawComparisonLegend(x + 18, y + 20);
  }}

  function panelLayout(rect) {{
    const panelGap = 24;
    const layerY = Math.max(760, rect.height * 0.40);
    const layerH = 300;
    const drilldownH = 300;
    const drilldownY = layerY + layerH + panelGap;
    const infoY = drilldownY + drilldownH + panelGap;
    const infoH = 250;
    const box5Y = infoY + infoH + panelGap;
    return {{
      layerY,
      layerH,
      drilldownY: layerY + layerH + panelGap,
      drilldownH,
      infoY,
      infoH,
      box5Y,
      box5H: Math.max(220, rect.height - box5Y - 16),
    }};
  }}

  function drawLayerPane(rect) {{
    const layout = panelLayout(rect);
    const x = 62, y = layout.layerY, w = rect.width - 124, h = layout.layerH;
    panel(x, y, w, h);
    const layer = layerById(selected.layerId) || payload.layers?.[0] || null;
    const groups = comparisonFilteredGroups(orderedGroupsForBox2(selected.layerId));
    const layerBounds = {{ left: x + 76, right: x + w - 56, top: y + 46, bottom: y + h - 24 }};
    withPanelClip(layerBounds, () => {{
      groups.forEach((group, index) => drawGroupDot(group, index, groups.length, x + 76, y + 46, w - 132, h - 70, groups));
      drawComparisonLayerMarkers(layerBounds, selected.layerId, 1.18);
    }});
    if (layer) {{
      drawLabel(layer.name || layer.layerId, x + 18, y + 19, 'left', 'rgba(141, 228, 255, 0.82)', 11, 700);
    }}
    if (selected.groupId) {{
      drawLabel(selected.groupId, x + 18, y + h - 18, 'left', 'rgba(141, 228, 255, 0.82)', 11, 700);
    }}
    drawLabel(rendererOptions.box2ArrangementMode || 'position_order', x + w - 18, y + 19, 'right', 'rgba(167, 180, 208, 0.76)', 11, 600);
  }}

  function drawDrilldownPane(rect) {{
    const layout = panelLayout(rect);
    const x = 62, y = layout.drilldownY, w = rect.width - 124, h = layout.drilldownH;
    panel(x, y, w, h);
    const drilldownBounds = {{ left: x + 18, right: x + w - 18, top: y + 42, bottom: y + h - 18 }};
    const infoBounds = {{ left: x + 18, right: Math.min(x + 260, x + w * 0.34), top: y + 46, bottom: y + h - 18 }};
    withPanelClip(infoBounds, () => {{
      drawSelectedGroupInfo(infoBounds);
    }});
    withPanelClip(drilldownBounds, () => {{
      drawSelectedTarget(x + w / 2, y + h / 2 + 6, selected.groupId, drilldownBounds);
    }});
  }}

  function drawInfoPane(rect) {{
    const layout = panelLayout(rect);
    const x = 62, y = layout.infoY, w = rect.width - 124, h = layout.infoH;
    panel(x, y, w, h);
    const details = selectedNodeDetails();
    const selectedInfo = details.selected || {{}};
    const summary = details.activationSummary || {{}};
    const annotation = details.annotation || {{}};
    const content = {{ left: x + 18, right: x + w - 18, top: y + 8, bottom: y + h - 18 }};
    const box4RowStep = 15;
    withPanelClip(content, () => {{
      drawLabel('Selected node / group', content.left, y + 20, 'left', 'rgba(141, 228, 255, 0.86)', 11, 800);
      drawLabel('Activation summary', content.left + 260, y + 20, 'left', 'rgba(141, 228, 255, 0.86)', 11, 800);
      drawLabel('Annotation', content.right - 260, y + 20, 'left', 'rgba(141, 228, 255, 0.86)', 11, 800);
      drawMapCopyButton(content.right - 76, y + 8, 76, 24);
      if (copyStatusMessage && Date.now() < copyStatusUntil) {{
        drawLabel(copyStatusMessage, content.right - 88, y + 45, 'right', 'rgba(114, 242, 182, 0.94)', 10, 750);
      }} else if (copyStatusMessage && Date.now() >= copyStatusUntil) {{
        copyStatusMessage = '';
      }}

      const selectedRows = [
        ['model', selectedInfo.model],
        ['backend', selectedInfo.backend],
        ['run_id', selectedInfo.run_id],
        ['layer', selectedInfo.layer],
        ['cluster_id', selectedInfo.cluster_id],
        ['node_id', selectedInfo.node_id],
        ['node_range', selectedInfo.node_range],
        ['match', selectedInfo.match],
        ['confidence', fmtOptionalNumber(selectedInfo.confidence)],
        ['confidence label', selectedInfo.confidence_label],
        ['data', selectedInfo.data_mode],
        ['source', selectedInfo.trace_source],
        ['visualization', selectedInfo.visualization_mode],
      ];
      selectedRows.forEach((row, index) => drawSmallRow(row[0], row[1], content.left, y + 48 + index * box4RowStep, 220));

      const summaryRows = [
        ['activation', fmtOptionalNumber(summary.activation)],
        ['normalized', fmtOptionalNumber(summary.normalized_activation)],
        ['rank', summary.activation_rank_within_selected_layer],
        ['percentile', summary.activation_percentile === null || summary.activation_percentile === undefined ? 'unavailable' : `${{fmtNumber(summary.activation_percentile)}}%`],
        ['prompt hits', summary.prompt_hit_count],
        ['max activation', fmtOptionalNumber(summary.max_activation)],
        ['mean activation', fmtOptionalNumber(summary.mean_activation)],
        ['median activation', fmtOptionalNumber(summary.median_activation)],
      ];
      summaryRows.forEach((row, index) => drawSmallRow(row[0], row[1], content.left + 260, y + 48 + index * box4RowStep, 190));

      const annotationRows = [
        ['match type', annotation.match_type || 'none'],
        ['tags', Array.isArray(annotation.tags) && annotation.tags.length ? annotation.tags.join(', ') : 'unavailable'],
      ];
      annotationRows.forEach((row, index) => drawSmallRow(row[0], row[1], content.right - 260, y + 48 + index * box4RowStep, 220));
      drawWrappedText(annotation.note || 'unavailable', content.right - 260, y + 88, 230, 14, 3, 'rgba(221, 231, 250, 0.86)', 11, 500);
      drawComparisonDiffSummary(content, y + 190);
    }});
  }}

  function promptHitNumeric(value) {{
    const number = Number(value);
    return Number.isFinite(number) ? number : Number.MAX_SAFE_INTEGER;
  }}

  function sortPromptHits(hits) {{
    const copy = (hits || []).slice();
    if (box5SortMode === 'prompt_numeric') {{
      return copy.sort((left, right) => {{
        const promptDelta = promptHitNumeric(left.prompt_id) - promptHitNumeric(right.prompt_id);
        if (promptDelta) return promptDelta;
        const tokenDelta = promptHitNumeric(left.token_id) - promptHitNumeric(right.token_id);
        if (tokenDelta) return tokenDelta;
        return Number(right.activation || 0) - Number(left.activation || 0);
      }});
    }}
    return copy.sort((left, right) => {{
      const activationDelta = Number(right.activation || 0) - Number(left.activation || 0);
      if (activationDelta) return activationDelta;
      const promptDelta = promptHitNumeric(left.prompt_id) - promptHitNumeric(right.prompt_id);
      if (promptDelta) return promptDelta;
      return promptHitNumeric(left.token_id) - promptHitNumeric(right.token_id);
    }});
  }}

  function drawBox5SortButton(label, mode, x, y, w, h) {{
    const active = box5SortMode === mode;
    ctx.save();
    roundedPath(x, y, w, h, 7);
    ctx.fillStyle = active ? 'rgba(98, 228, 255, 0.16)' : 'rgba(255, 255, 255, 0.035)';
    ctx.fill();
    ctx.strokeStyle = active ? 'rgba(98, 228, 255, 0.38)' : 'rgba(146, 188, 255, 0.16)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();
    drawLabel(label, x + w / 2, y + h / 2 + 0.5, 'center', active ? 'rgba(213, 248, 255, 0.96)' : 'rgba(181, 194, 222, 0.88)', 10, 750);
    addHitTarget(
      x,
      y,
      w,
      h,
      tooltipHtml('Prompt hit sort', [
        ['sort', label],
        ['mode', mode],
      ]),
      {{
        sourcePane: 'box5',
        box5SortMode: mode,
      }},
    );
  }}

  function promptHitTooltip(hit) {{
    return tooltipHtml('Prompt hit', [
      ['prompt_id', hit.prompt_id],
      ['batch_id', hit.batch_id],
      ['token_id', hit.token_id],
      ['node_id', hit.node_id],
      ['cluster_id', hit.cluster_id],
      ['layer', hit.layer],
      ['activation', fmtOptionalNumber(hit.activation)],
      ['normalized_activation', fmtOptionalNumber(hit.normalized_activation)],
      ['path_id', hit.path_id],
      ['token', trimText(hit.token_text || '', 32)],
      ['output', trimText(hit.output_token || '', 32)],
      ['prompt', trimText(hit.prompt_excerpt || hit.prompt_text || '', 72)],
    ]);
  }}

  function drawPromptHitsBox5(rect) {{
    const layout = panelLayout(rect);
    const x = 62, y = layout.box5Y, w = rect.width - 124, h = layout.box5H;
    panel(x, y, w, h);
    const details = selectedNodeDetails();
    const hits = sortPromptHits(Array.isArray(details.promptHits) ? details.promptHits : []);
    const content = {{ left: x + 18, right: x + w - 18, top: y + 42, bottom: y + h - 18 }};
    const rowH = 44;
    const listTop = y + 58;
    const listBottom = y + h - 18;
    const visibleRows = Math.max(0, Math.floor((listBottom - listTop) / rowH));
    const maxOffset = Math.max(0, hits.length - visibleRows);
    box5ScrollOffset = Math.round(clamp(box5ScrollOffset, 0, maxOffset));

    drawLabel('Prompt hits', content.left, y + 20, 'left', 'rgba(141, 228, 255, 0.86)', 11, 800);
    drawLabel(`showing ${{hits.length ? box5ScrollOffset + 1 : 0}}-${{Math.min(hits.length, box5ScrollOffset + visibleRows)}} of ${{hits.length}}`, content.right - 244, y + 20, 'right', 'rgba(167, 180, 208, 0.76)', 10, 650);
    drawBox5SortButton('Activation order', 'activation_desc', content.right - 232, y + 8, 112, 24);
    drawBox5SortButton('Numeric order', 'prompt_numeric', content.right - 112, y + 8, 112, 24);

    addHitTarget(
      content.left,
      listTop,
      content.right - content.left,
      Math.max(24, listBottom - listTop),
      tooltipHtml('Prompt hits', [
        ['rows', hits.length],
        ['sort', box5SortMode === 'prompt_numeric' ? 'numeric order' : 'activation order'],
        ['scroll', 'mouse wheel'],
      ]),
      {{
        sourcePane: 'box5',
        box5Scroll: true,
      }},
    );

    withPanelClip({{ left: content.left, right: content.right, top: listTop, bottom: listBottom }}, () => {{
      if (!hits.length) {{
        drawWrappedText(details.promptHitsUnavailableReason || 'Prompt-level hits unavailable.', content.left, listTop + 20, content.right - content.left, 16, 3, 'rgba(255, 226, 122, 0.90)', 12, 600);
        return;
      }}
      hits.slice(box5ScrollOffset, box5ScrollOffset + visibleRows).forEach((hit, index) => {{
        const rowTop = listTop + index * rowH;
        const rowY = rowTop + 17;
        ctx.save();
        roundedPath(content.left, rowTop + 3, content.right - content.left - (maxOffset > 0 ? 14 : 0), rowH - 8, 8);
        ctx.fillStyle = 'rgba(255, 255, 255, 0.026)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(146, 188, 255, 0.10)';
        ctx.stroke();
        ctx.restore();
        drawLabel(`act ${{fmtOptionalNumber(hit.activation)}} / norm ${{fmtOptionalNumber(hit.normalized_activation)}}`, content.left + 10, rowY, 'left', 'rgba(244, 248, 255, 0.94)', 11, 750);
        drawLabel(`prompt ${{displayValue(hit.prompt_id)}} | batch ${{displayValue(hit.batch_id)}} | token ${{displayValue(hit.token_id)}}`, content.left + 220, rowY, 'left', 'rgba(221, 231, 250, 0.88)', 11, 650);
        drawLabel(`path ${{displayValue(hit.path_id)}}`, content.right - 24, rowY, 'right', 'rgba(167, 180, 208, 0.80)', 10, 650);
        drawWrappedText(`${{hit.token_text ? `token ${{hit.token_text}} | ` : ''}}${{hit.output_token ? `output ${{hit.output_token}} | ` : ''}}${{hit.prompt_excerpt || hit.prompt_text || 'unavailable'}}`, content.left + 10, rowY + 16, content.right - content.left - 38, 13, 1, 'rgba(181, 194, 222, 0.84)', 10, 500);
        addHitTarget(
          content.left,
          rowTop + 3,
          content.right - content.left - (maxOffset > 0 ? 14 : 0),
          rowH - 8,
          promptHitTooltip(hit),
          {{
            sourcePane: 'box5',
            box5Scroll: true,
          }},
        );
      }});
      if (maxOffset > 0) {{
        const trackX = content.right - 6;
        const trackTop = listTop + 4;
        const trackH = Math.max(24, listBottom - listTop - 8);
        const thumbH = Math.max(24, trackH * (visibleRows / Math.max(visibleRows, hits.length)));
        const thumbY = trackTop + (trackH - thumbH) * (box5ScrollOffset / maxOffset);
        ctx.save();
        roundedPath(trackX - 4, trackTop, 4, trackH, 3);
        ctx.fillStyle = 'rgba(146, 188, 255, 0.10)';
        ctx.fill();
        roundedPath(trackX - 4, thumbY, 4, thumbH, 3);
        ctx.fillStyle = 'rgba(98, 228, 255, 0.48)';
        ctx.fill();
        ctx.restore();
      }}
    }});
  }}

  function drawDiagnostics(rect) {{
    const x = 62, y = Math.max(640, rect.height * 0.80), w = rect.width - 124, h = rect.height - y - 16;
    if (!rendererOptions.developerDiagnostics && y < rect.height - 80) return;
    panel(x, y, w, Math.max(110, h));
    drawDiagnosticText(x + 18, y + 28, selectedDiagnostics());
  }}

  function findTarget(x, y) {{
    let best = null;
    let bestPriority = -Infinity;
    let bestIndex = -1;
    for (let i = hitTargets.length - 1; i >= 0; i--) {{
      const t = hitTargets[i];
      if (!targetContains(t, x, y)) continue;
      const priority = Number(t.priority || 0);
      if (priority > bestPriority || (priority === bestPriority && i > bestIndex)) {{
        best = t;
        bestPriority = priority;
        bestIndex = i;
      }}
    }}
    return best;
  }}

  function drawMultiSelectOverlay() {{
    if (multiSelected.size) {{
      const drawn = new Set();
      ctx.save();
      ctx.strokeStyle = 'rgba(126, 240, 180, 0.95)';
      ctx.lineWidth = 2;
      for (const target of hitTargets) {{
        if (target.type === 'segment' || !target.groupId) continue;
        if (!isNodeContextTarget(target)) continue;
        const groupId = String(target.groupId);
        if (!multiSelected.has(groupId)) continue;
        const key = `${{target.sourcePane}}:${{groupId}}:${{Math.round(target.x)}}:${{Math.round(target.y)}}`;
        if (drawn.has(key)) continue;
        drawn.add(key);
        const radius = Math.max(target.w, target.h) / 2 + 3.5;
        ctx.beginPath();
        ctx.arc(target.x + target.w / 2, target.y + target.h / 2, radius, 0, Math.PI * 2);
        ctx.stroke();
      }}
      ctx.restore();
    }}
    const rect = boxSelectRect();
    if (rect) {{
      ctx.save();
      ctx.fillStyle = 'rgba(126, 240, 180, 0.10)';
      ctx.strokeStyle = 'rgba(126, 240, 180, 0.85)';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([6, 4]);
      ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
      ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);
      ctx.restore();
    }}
  }}

  function drawAll() {{
    syncSelection();
    const rect = canvas.getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width, rect.height);
    hitTargets = [];
    drawOverview(rect);
    drawLayerPane(rect);
    drawDrilldownPane(rect);
    drawInfoPane(rect);
    drawPromptHitsBox5(rect);
    drawDiagnostics(rect);
    drawMultiSelectOverlay();
  }}

  function resizeCanvas() {{
    const rect = shell.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    canvas.style.width = rect.width + 'px';
    canvas.style.height = rect.height + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawAll();
  }}

  function positionTooltip(event, target, rect) {{
    const localX = event.clientX - rect.left;
    const localY = event.clientY - rect.top;
    const width = tooltip.offsetWidth || 280;
    const height = tooltip.offsetHeight || 80;
    const left = clamp(localX + 14, 8, Math.max(8, rect.width - width - 8));
    const preferredTop = target?.sourcePane === 'box5'
      ? event.clientY - rect.top - tooltip.offsetHeight - 14
      : localY + 14;
    const top = clamp(preferredTop, 8, Math.max(8, rect.height - height - 8));
    tooltip.style.left = `${{left}}px`;
    tooltip.style.top = `${{top}}px`;
  }}

  function hideContextMenu() {{
    contextTarget = null;
    contextMenu.style.display = 'none';
    contextMenu.setAttribute('aria-hidden', 'true');
  }}

  function positionContextMenu(event, rect) {{
    const localX = event.clientX - rect.left;
    const localY = event.clientY - rect.top;
    const width = contextMenu.offsetWidth || 180;
    const height = contextMenu.offsetHeight || 140;
    const left = clamp(localX, 8, Math.max(8, rect.width - width - 8));
    const top = clamp(localY, 8, Math.max(8, rect.height - height - 8));
    contextMenu.style.left = `${{left}}px`;
    contextMenu.style.top = `${{top}}px`;
  }}

  function showContextMenu(event, target, rect) {{
    contextTarget = target;
    const nodeId = mapNodeId(target) || String(target.groupId || '');
    contextMenu.innerHTML = `
      <div class="gs-map-context-title">${{escapeHtml(nodeId)}}</div>
      <button type="button" data-action="select">Select node</button>
      <button type="button" data-action="copy">Copy node ID</button>
      <button type="button" data-action="steering">Send to steering</button>
    `;
    contextMenu.style.display = 'block';
    contextMenu.setAttribute('aria-hidden', 'false');
    positionContextMenu(event, rect);
  }}

  function selectMapTarget(target) {{
    if (!target) return;
    if (target.layerId) {{
      selected.layerId = target.layerId;
    }}
    if (target.groupId) {{
      selected.groupId = target.groupId;
      const group = groupById(target.groupId);
      if (group?.layerId) {{
        selected.layerId = group.layerId;
      }}
    }}
    if (target.batchId) {{
      selected.batchId = target.batchId;
    }}
    if (target.edgeId) {{
      selected.edgeId = target.edgeId;
    }}
    syncSelection();
  }}

  function publishIfPrimaryMapNode(target) {{
    if (target?.groupId && (target.sourcePane === 'box1' || target.sourcePane === 'box1-node' || target.sourcePane === 'box2')) {{
      publishMapNodeSelection(target);
    }}
  }}

  canvas.addEventListener('mousedown', (event) => {{
    if (event.button !== 0 || !event.shiftKey) return;
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    boxSelect = {{ x0: x, y0: y, x1: x, y1: y }};
    tooltip.style.display = 'none';
    requestAnimationFrame(drawAll);
  }});

  canvas.addEventListener('mousemove', (event) => {{
    const rect = canvas.getBoundingClientRect();
    if (boxSelect) {{
      boxSelect.x1 = event.clientX - rect.left;
      boxSelect.y1 = event.clientY - rect.top;
      tooltip.style.display = 'none';
      requestAnimationFrame(drawAll);
      return;
    }}
    hoverTarget = findTarget(event.clientX - rect.left, event.clientY - rect.top);
    if (hoverTarget) {{
      tooltip.style.display = 'block';
      tooltip.innerHTML = hoverTarget.tooltip;
      positionTooltip(event, hoverTarget, rect);
    }} else {{
      tooltip.style.display = 'none';
    }}
    requestAnimationFrame(drawAll);
  }});

  window.addEventListener('mouseup', (event) => {{
    if (!boxSelect) return;
    const rect = canvas.getBoundingClientRect();
    boxSelect.x1 = event.clientX - rect.left;
    boxSelect.y1 = event.clientY - rect.top;
    const box = boxSelectRect();
    applyBoxSelection();
    boxSelect = null;
    suppressNextClick = Boolean(box && (box.w >= 4 || box.h >= 4));
    requestAnimationFrame(drawAll);
  }});

  canvas.addEventListener('mouseleave', () => {{
    hoverTarget = null;
    tooltip.style.display = 'none';
    requestAnimationFrame(drawAll);
  }});

  canvas.addEventListener('wheel', (event) => {{
    const rect = canvas.getBoundingClientRect();
    const target = findTarget(event.clientX - rect.left, event.clientY - rect.top);
    if (!target || target.sourcePane !== 'box5') return;
    const layout = panelLayout(rect);
    const rowH = 44;
    const listTop = layout.box5Y + 58;
    const listBottom = layout.box5Y + layout.box5H - 18;
    const visibleRows = Math.max(0, Math.floor((listBottom - listTop) / rowH));
    const details = selectedNodeDetails();
    const hits = Array.isArray(details.promptHits) ? details.promptHits : [];
    const maxOffset = Math.max(0, hits.length - visibleRows);
    if (!maxOffset) return;
    event.preventDefault();
    const direction = event.deltaY > 0 ? 1 : -1;
    const rows = Math.max(1, Math.ceil(Math.abs(event.deltaY) / 80));
    box5ScrollOffset = Math.round(clamp(box5ScrollOffset + direction * rows, 0, maxOffset));
    requestAnimationFrame(drawAll);
  }}, {{ passive: false }});

  canvas.addEventListener('contextmenu', (event) => {{
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const target = findTarget(event.clientX - rect.left, event.clientY - rect.top);
    if (!isNodeContextTarget(target)) {{
      hideContextMenu();
      return;
    }}
    hoverTarget = target;
    tooltip.style.display = 'none';
    showContextMenu(event, target, rect);
    requestAnimationFrame(drawAll);
  }});

  contextMenu.addEventListener('click', async (event) => {{
    const button = event.target?.closest?.('button[data-action]');
    if (!button || !contextTarget) return;
    const action = button.getAttribute('data-action');
    if (action === 'select') {{
      selectMapTarget(contextTarget);
      publishMapNodeSelection(contextTarget);
      hideContextMenu();
      requestAnimationFrame(drawAll);
      return;
    }}
    if (action === 'copy') {{
      await copyNodeId(contextTarget);
      hideContextMenu();
      return;
    }}
    if (action === 'steering') {{
      selectMapTarget(contextTarget);
      publishMapNodeSelection(contextTarget, MAP_NODE_SEND_TO_STEERING);
      setCopyStatus('Sent to steering');
      hideContextMenu();
      requestAnimationFrame(drawAll);
    }}
  }});

  canvas.addEventListener('click', (event) => {{
    hideContextMenu();
    if (suppressNextClick) {{
      suppressNextClick = false;
      return;
    }}
    if (!hoverTarget) return;
    if (event.ctrlKey || event.metaKey) {{
      if (toggleMultiSelect(hoverTarget)) {{
        requestAnimationFrame(drawAll);
      }}
      return;
    }}
    if (hoverTarget.copyMapMarkdown) {{
      copyCurrentMapMarkdown();
      return;
    }}
    if (hoverTarget.box5SortMode) {{
      box5SortMode = hoverTarget.box5SortMode;
      box5ScrollOffset = 0;
      requestAnimationFrame(drawAll);
      return;
    }}
    selectMapTarget(hoverTarget);
    publishIfPrimaryMapNode(hoverTarget);
    requestAnimationFrame(drawAll);
  }});

  window.addEventListener('click', (event) => {{
    if (!contextMenu.contains(event.target)) hideContextMenu();
  }});

  window.addEventListener('keydown', (event) => {{
    if (event.key !== 'Escape') return;
    hideContextMenu();
    if (boxSelect) {{
      boxSelect = null;
      requestAnimationFrame(drawAll);
      return;
    }}
    if (multiSelected.size) {{
      // Clears the local highlight only; steering targets already submitted
      // stay in the Steer tab so a stray Escape cannot wipe hand-edited text.
      multiSelected.clear();
      setCopyStatus('Multi-selection cleared');
      requestAnimationFrame(drawAll);
    }}
  }});

  window.addEventListener('resize', resizeCanvas);
  initControls();
  resizeCanvas();
  </script>
</div>
"""


def _legend_panel_html(payload: dict) -> str:
    panel = payload.get("promptLegendPanel") if isinstance(payload.get("promptLegendPanel"), dict) else {}
    entries = panel.get("entries") if isinstance(panel.get("entries"), list) else []
    color_mode = (payload.get("diagnostics") or {}).get("promptColorMode")
    if color_mode == "prompt_palette":
        if len(entries) <= 1:
            return ""
    elif color_mode == "path_palette":
        if not entries:
            return ""
    else:
        return ""
    selected_prompt = panel.get("selectedPromptId")
    rows = []
    for entry in entries:
        color = html.escape(str(entry.get("promptColor") or "#62E4FF"))
        prompt_id = html.escape(str(entry.get("promptId") if entry.get("promptId") is not None else ""))
        swatch = f"<span class='gs-prompt-legend-swatch' style='background:{color}; color:{color}' title='{color}'></span>"
        if color_mode == "path_palette":
            token_index_value = entry.get("tokenIndex")
            token_index = html.escape(str(token_index_value if token_index_value is not None else ""))
            path_id = html.escape(str(entry.get("pathId") or ""))
            token_label = html.escape(str(entry.get("tokenLabel") or (f"Token {token_index_value}" if token_index_value is not None else "Token")))
            token_text_raw = str(entry.get("tokenText") or entry.get("token") or "")
            token_text = html.escape(token_text_raw.strip() or "(empty)")
            rows.append(
                f"<div class='gs-prompt-legend-row' data-prompt-id='{prompt_id}' data-token-index='{token_index}' data-path-id='{path_id}'>"
                f"{swatch}"
                f"<span class='gs-prompt-legend-id'>{token_label}</span>"
                f"<span class='gs-prompt-legend-label'>{token_text}</span>"
                "</div>"
            )
            continue
        label = html.escape(str(entry.get("label") or entry.get("promptPreview") or f"prompt {prompt_id}"))
        selected = str(entry.get("promptId")) == str(selected_prompt) if selected_prompt is not None else False
        rows.append(
            f"<div class='gs-prompt-legend-row{' is-selected' if selected else ''}' data-prompt-id='{prompt_id}'>"
            f"{swatch}"
            f"<span class='gs-prompt-legend-id'>{prompt_id}</span>"
            f"<span class='gs-prompt-legend-label'>{label}</span>"
            "</div>"
        )
    more_count = int(panel.get("moreCount") or 0)
    if more_count:
        more_label = "token paths" if color_mode == "path_palette" else "prompts"
        rows.append(f"<div class='gs-prompt-legend-more'>+ {more_count} more {more_label}</div>")
    warning = ""
    if panel.get("colorsReused"):
        warning_text = (
            "Palette colors are reused; token rows disambiguate paths."
            if color_mode == "path_palette"
            else "Palette colors are reused; prompt IDs disambiguate paths."
        )
        warning = f"<div class='gs-prompt-legend-warning'>{warning_text}</div>"
    title = html.escape(str(panel.get("title") or ("Individual token colors" if color_mode == "path_palette" else "Prompt paths")))
    return """
<style>
  .gs-prompt-legend-panel {
    margin-top: 10px;
    border: 1px solid rgba(146, 188, 255, 0.20);
    border-radius: 8px;
    background: rgba(6, 10, 20, 0.78);
    color: rgba(226, 239, 255, 0.92);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    padding: 10px 12px;
  }
  .gs-prompt-legend-title {
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 8px;
  }
  .gs-prompt-legend-list {
    display: grid;
    gap: 6px;
    max-height: 180px;
    overflow-y: auto;
  }
  .gs-prompt-legend-row {
    display: grid;
    grid-template-columns: 14px minmax(32px, max-content) minmax(0, 1fr);
    align-items: center;
    gap: 8px;
    width: 100%;
    box-sizing: border-box;
    min-width: 0;
    padding: 5px 6px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.025);
  }
  .gs-prompt-legend-row.is-selected {
    outline: 1px solid rgba(141, 228, 255, 0.62);
    background: rgba(98, 228, 255, 0.08);
  }
  .gs-prompt-legend-swatch {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    box-shadow: 0 0 10px currentColor;
  }
  .gs-prompt-legend-id {
    font-size: 11px;
    font-weight: 700;
    color: rgba(244, 248, 255, 0.94);
  }
  .gs-prompt-legend-label,
  .gs-prompt-legend-more,
  .gs-prompt-legend-warning {
    display: block;
    min-width: 0;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 11px;
    color: rgba(180, 193, 222, 0.84);
  }
  .gs-prompt-legend-warning {
    margin-top: 8px;
    color: rgba(255, 226, 122, 0.90);
  }
</style>
<div class="gs-prompt-legend-panel">
  <div class="gs-prompt-legend-title">""" + title + """</div>
  <div class="gs-prompt-legend-list">
    """ + "\n".join(rows) + """
  </div>
  """ + warning + """
</div>
"""


def render_activation_map(payload: dict, key: str = "activation_map_canvas", height: int = 1920, html: str | None = None) -> dict[str, Any] | None:
    import streamlit as st
    import streamlit.components.v1 as components

    activation_map_component = components.declare_component("activation_map", path=str(_COMPONENT_DIR))
    selection = activation_map_component(
        html=html if html is not None else activation_map_html(payload, height=height),
        height=height,
        default=None,
        key=key,
    )
    legend_html = _legend_panel_html(payload)
    if legend_html:
        st.markdown(legend_html, unsafe_allow_html=True)
    return selection if isinstance(selection, dict) else None
