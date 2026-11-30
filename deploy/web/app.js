/** Operator UI: polls the API, draws the yard and the order in progress, and sends gate-in /
 *  gate-out orders, move confirmations and rejections. */
import { YardView, AGE_BANDS, NEXT_COLOR, PICK_COLOR, TARGET_COLOR, blockName } from './yard3d.js';

const POLL_MS = 2000;
const $ = id => document.getElementById(id);

const esc = s => String(s ?? '').replace(/[&<>"']/g,
  c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const posLabel = p => p ? `${blockName(p.block)} · bay ${p.bay + 1} · row ${p.row + 1} · tier ${p.tier + 1}` : 'truck';

function fmtTime(iso) {
  if (!iso) return '';
  const d = new Date(iso), today = new Date().toDateString() === d.toDateString();
  return today ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
               : d.toLocaleDateString([], { day: '2-digit', month: 'short' });
}

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...options });
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    let detail = body?.detail;
    if (Array.isArray(detail)) detail = detail.map(e => e.msg).join('; ');
    throw new Error(detail || `${res.status} ${res.statusText}`);
  }
  return body;
}

let toastTimer;
function toast(msg, kind = 'ok') {
  const t = $('toast');
  t.textContent = msg;
  t.className = `toast ${kind}`;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 4500);
}

// ---------------------------------------------------------------------------- yard

const tooltip = $('tooltip');
let lastYard = null;
const view = new YardView($('yard3d'), {
  onHover(c, x, y) {
    if (!c) { tooltip.hidden = true; return; }
    tooltip.innerHTML = `<b>${esc(c.container_no)}</b><br>${posLabel(c.pos)}<br>`
      + `${c.dwell_ticks.toFixed(1)} days in the yard`;
    tooltip.style.left = `${x + 14}px`;
    tooltip.style.top = `${y + 14}px`;
    tooltip.hidden = false;
  },
  onPick(choice) { setPick(choice); },
  onBlock(id) { focusBlock(view.focus === id ? null : id); },
});

function focusBlock(id) {
  view.setFocus(id);
  document.querySelectorAll('#block-buttons button')
    .forEach(b => b.classList.toggle('active', Number(b.dataset.block) === id));
}

$('view-3d').onclick = () => focusBlock(null);
$('view-top').onclick = () => view.viewTop();

function renderBlockButtons(blocks) {
  const el = $('block-buttons');
  if (el.childElementCount) return;
  el.innerHTML = blocks.map(b => `<button type="button" data-block="${b.block_id}"
    title="Open block ${blockName(b.block_id)}">${blockName(b.block_id)}</button>`).join('');
  el.onclick = e => {
    const id = e.target.dataset.block;
    if (id !== undefined) focusBlock(view.focus === Number(id) ? null : Number(id));
  };
}

$('legend').innerHTML = AGE_BANDS.map(b =>
  `<div><span class="swatch" style="background:${b.color}"></span>${b.label}</div>`).join('')
  + `<div><span class="swatch" style="background:${NEXT_COLOR}"></span>next move</div>`
  + `<div><span class="swatch" style="background:${TARGET_COLOR}"></span>destination</div>`
  + `<div><span class="swatch" style="background:${PICK_COLOR}"></span>your choice</div>`;

function renderStats(yard) {
  const capacity = yard.blocks.reduce((s, b) => s + b.num_bays * b.num_rows * b.num_tiers, 0);
  const n = yard.containers.length;
  const crane = yard.crane;
  $('stats').innerHTML = [
    `Containers <b>${n} / ${capacity}</b> (${Math.round(100 * n / Math.max(capacity, 1))}%)`,
    `Queued <b>${yard.queued}</b>`,
    `Crane <b>${blockName(crane.block)} · bay ${crane.bay + 1} · row ${crane.row + 1}</b>`,
    `Time <b>${new Date(yard.now).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}</b>`,
  ].map(s => `<span>${s}</span>`).join('');
}

// ---------------------------------------------------------------------------- current order

const MOVE_TEXT = { store: 'Store', relocate: 'Relocate', retrieve: 'Release' };
// Panel mode: null, 'reject' or 'override'; while overriding, the operator's pick and reason.
let mode = null, pick = null, reason = '';
let currentKey = null, current = null, lastQueued = 0;

/** Which clicks in the yard mean something: an override's choice while overriding, otherwise
 *  the correction's container then stack while the correction tab is open. */
function syncPick() {
  if (mode === 'override') view.setPick(current?.type === 'outbound' ? 'container' : 'stack', pick);
  else if (activeTab === 'correction') view.setPick(corr.container ? 'stack' : 'container', corr);
  else view.setPick(null, null);
}

function setMode(m) {
  mode = m; pick = null; reason = '';
  syncPick();
  renderCurrent(current, lastQueued, true);
}

function setPick(choice) {
  if (mode === 'override') {
    pick = choice;
    syncPick();
    renderCurrent(current, lastQueued, true);
  } else if (activeTab === 'correction') {
    if (choice.container) corr.container = choice.container;
    if (choice.stack) corr.stack = choice.stack;
    syncPick();
    renderCorrection();
  }
}

function stackLabel(s) { return `${blockName(s.block)} · bay ${s.bay + 1} · row ${s.row + 1}`; }

function overridePanel(order) {
  const outbound = order.type === 'outbound';
  const chosen = !pick ? '<span class="muted">nothing chosen yet</span>'
    : pick.container ? `<b class="mono">${esc(pick.container.container_no)}</b> <span class="muted">${posLabel(pick.container.pos)}</span>`
    : `<b>${stackLabel(pick.stack)}</b>`;
  return `<div class="override-panel">
    <p>${outbound
      ? 'Click the container to release in the yard (open a block to see inside), or type its number.'
      : 'Click the stack to store on: a container in it, or an empty stack pad.'}</p>
    ${outbound ? `<input id="pick-no" class="mono" maxlength="11" placeholder="Container number"
                   value="${esc(pick?.container?.container_no ?? '')}">` : ''}
    <p>Chosen: ${chosen}</p>
    <input id="override-reason" maxlength="200" placeholder="Reason (e.g. stability, oldest first)"
           value="${esc(reason)}">
    <div class="row-buttons">
      <button class="primary" id="override-apply" ${pick ? '' : 'disabled'}>Use my choice</button>
      <button type="button" id="override-cancel">Cancel</button>
    </div>
  </div>`;
}

function overrideNote(order) {
  if (!order.override_reason) return '';
  const proposed = order.type === 'outbound'
    ? `${esc(order.model_container_no)}${order.model_pos ? ` (${posLabel(order.model_pos)})` : ''}`
    : order.model_pos ? stackLabel(order.model_pos) : '?';
  return `<div class="override-note">Operator override: ${esc(order.override_reason)}<br>
    <span class="muted">Model proposed ${proposed}</span></div>`;
}

function renderCurrent(order, queued, force = false) {
  if (mode && (!order || order.order_id !== current?.order_id)) {
    mode = null; pick = null; reason = ''; syncPick();
  }
  const key = JSON.stringify([order, queued, mode, pick]);
  if (!force && key === currentKey) return;
  currentKey = key;
  current = order;
  lastQueued = queued;
  const el = $('current');
  if (!order) {
    el.innerHTML = `<h2>Current order</h2><p class="muted">Crane idle. `
      + (queued ? `${queued} order(s) queued; the next one is being planned.` : 'No orders queued.')
      + `</p>`;
    return;
  }
  const next = order.moves.find(m => m.status !== 'done');
  const anyDone = order.moves.some(m => m.status === 'done');
  if (anyDone && mode) { mode = null; syncPick(); }
  const container = order.container_no || order.moves.at(-1)?.container_no;
  const steps = order.moves.map(m => {
    const cls = m.status === 'done' ? 'done' : m === next ? 'next' : '';
    const travel = m.move_type === 'retrieve' ? ` · crane travel ${m.crane_travel}` : '';
    return `<li class="${cls}">
      <span class="num">${m.status === 'done' ? '✓' : m.seq + 1}</span>
      <span>${MOVE_TEXT[m.move_type] ?? m.move_type} <b class="mono">${esc(m.container_no)}</b></span>
      ${m === next && !mode ? `<button class="primary" data-confirm="${m.move_id}">Done</button>` : '<span></span>'}
      <span class="pos">${posLabel(m.from_pos)} → ${m.to_pos ? posLabel(m.to_pos) : 'truck'}${travel}</span>
    </li>`;
  }).join('');
  const actions = anyDone ? ''
    : mode === 'reject'
      ? `<form class="reject" id="reject-form"><input name="reason" required maxlength="200" placeholder="Reason" autofocus>
           <button class="danger">Reject</button><button type="button" id="reject-cancel">Cancel</button></form>`
    : mode === 'override' ? overridePanel(order)
    : `<div class="row-buttons"><button id="override-open">Choose differently</button>
         <button class="danger" id="reject-open">Reject order</button></div>`;
  el.innerHTML = `<h2>Current order</h2>
    <div class="order-head">
      <span class="badge ${order.type}">${order.type === 'inbound' ? 'Gate in' : 'Gate out'}</span>
      <b>#${order.order_id}</b>
      ${container ? `<span class="mono">${esc(container)}</span>` : ''}
      ${order.truck_no ? `<span class="muted">truck ${esc(order.truck_no)}</span>` : ''}
    </div>
    ${overrideNote(order)}
    <ol class="steps">${steps}</ol>${actions}`;
}

$('current').addEventListener('click', async e => {
  const t = e.target;
  if (t.dataset.confirm) {
    t.disabled = true;
    try {
      const order = await api(`/moves/${t.dataset.confirm}/confirm`, { method: 'POST' });
      if (order.status === 'done') toast(`Order #${order.order_id} completed`);
    } catch (err) { toast(err.message, 'bad'); }
    refresh();
  } else if (t.id === 'reject-open') setMode('reject');
  else if (t.id === 'reject-cancel' || t.id === 'override-cancel') setMode(null);
  else if (t.id === 'override-open') setMode('override');
  else if (t.id === 'override-apply') {
    if (!reason.trim()) { toast('Give a reason for the override', 'bad'); $('override-reason').focus(); return; }
    const body = { reason };
    if (pick.container) body.container_no = pick.container.container_no; else body.stack = pick.stack;
    t.disabled = true;
    try {
      await api(`/orders/${current.order_id}/override`, { method: 'POST', body: JSON.stringify(body) });
      toast(`Order #${current.order_id} replanned with your choice`);
      setMode(null);
    } catch (err) { toast(err.message, 'bad'); t.disabled = false; }
    refresh();
  }
});

$('current').addEventListener('input', e => {
  if (e.target.id === 'override-reason') reason = e.target.value;
});

// Typed container number: pick it when it matches a container in the yard.
$('current').addEventListener('change', e => {
  if (e.target.id !== 'pick-no') return;
  const no = e.target.value.trim().toUpperCase();
  const c = lastYard?.containers.find(x => x.container_no === no);
  if (c) setPick({ container: c });
  else if (no) toast(`${no} is not in the yard`, 'bad');
});

$('current').addEventListener('submit', async e => {
  e.preventDefault();
  if (e.target.id !== 'reject-form') return;
  const why = new FormData(e.target).get('reason');
  try {
    await api(`/orders/${current.order_id}/reject`, { method: 'POST', body: JSON.stringify({ reason: why }) });
    toast(`Order #${current.order_id} rejected`);
  } catch (err) { toast(err.message, 'bad'); }
  setMode(null);
  refresh();
});

// ---------------------------------------------------------------------------- new orders

let activeTab = 'inbound';
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('active', x === b));
  activeTab = b.dataset.tab;
  for (const t of ['inbound', 'outbound', 'correction']) $(`form-${t}`).hidden = activeTab !== t;
  syncPick();
  corrKey = null;
  renderCorrection();
});

// ---------------------------------------------------------------------------- corrections

// A move made outside the system: the container that was moved, and the stack it is on now.
const corr = { container: null, stack: null };

let corrKey = null;
function renderCorrection() {
  if (activeTab !== 'correction') return;
  const busy = current && `The crane is working on order #${current.order_id}; corrections can be
    recorded when it is free.`;
  const key = JSON.stringify([corr, busy]);   // unchanged: keep a half-typed number
  if (key === corrKey) return;
  corrKey = key;
  $('corr-state').innerHTML = `
    <p>1. Moved container:
      ${corr.container ? `<b class="mono">${esc(corr.container.container_no)}</b>
        <span class="muted">was at ${posLabel(corr.container.pos)}</span>`
        : `<span class="muted">click it in the yard, or type its number</span>`}</p>
    ${corr.container ? '' : `<input id="corr-no" class="mono" maxlength="11" placeholder="Container number">`}
    <p>2. Now on top of: ${corr.stack ? `<b>${stackLabel(corr.stack)}</b>`
        : `<span class="muted">${corr.container ? 'click the stack in the yard' : '—'}</span>`}</p>
    ${busy ? `<p class="warn">${busy}</p>` : ''}`;
  $('corr-submit').disabled = !(corr.container && corr.stack) || !!busy;
}

function clearCorrection() {
  corr.container = corr.stack = null;
  syncPick();
  renderCorrection();
}

$('corr-clear').onclick = clearCorrection;

$('form-correction').addEventListener('change', e => {
  if (e.target.id !== 'corr-no') return;
  const no = e.target.value.trim().toUpperCase();
  const c = lastYard?.containers.find(x => x.container_no === no);
  if (c) setPick({ container: c });
  else if (no) toast(`${no} is not in the yard`, 'bad');
});

$('form-correction').addEventListener('submit', async e => {
  e.preventDefault();
  const form = e.target, note = new FormData(form).get('note').trim();
  if (!corr.container || !corr.stack) return;
  try {
    const order = await api('/orders/correction', { method: 'POST', body: JSON.stringify({
      container_no: corr.container.container_no, stack: corr.stack, note }) });
    toast(`Recorded: ${corr.container.container_no} moved (order #${order.order_id})`);
    form.reset();
    clearCorrection();
  } catch (err) { toast(err.message, 'bad'); }
  refresh();
});

function bodyOf(form) {
  const data = {};
  for (const [k, v] of new FormData(form)) if (v.trim()) data[k] = v.trim();
  return data;
}

for (const type of ['inbound', 'outbound']) {
  $(`form-${type}`).addEventListener('submit', async e => {
    e.preventDefault();
    const form = e.target, body = bodyOf(form);
    if (body.container_no) body.container_no = body.container_no.toUpperCase();
    try {
      const order = await api(`/orders/${type}`, { method: 'POST', body: JSON.stringify(body) });
      toast(`Order #${order.order_id} queued`);
      form.reset();
    } catch (err) { toast(err.message, 'bad'); }
    refresh();
  });
}

// ---------------------------------------------------------------------------- recent orders

/** An "i" beside the status whose hover note says why the order was rejected or overridden. */
const TYPE_TEXT = { inbound: 'in', outbound: 'out', correction: 'moved' };

function noteIcon(o) {
  const [kind, note] = o.reject_reason ? ['rejected', `Rejected: ${o.reject_reason}`]
    : o.override_reason ? ['overridden', `Override: ${o.override_reason}`]
    : o.note ? ['corrected', `Moved outside the system: ${o.note}`] : [];
  return note ? ` <span class="info ${kind}" data-note="${esc(note)}">i</span>` : '';
}

function renderOrders(orders) {
  $('orders').innerHTML = orders.map(o => `<tr>
      <td>#${o.order_id}</td>
      <td><span class="badge ${o.type}">${TYPE_TEXT[o.type] ?? o.type}</span></td>
      <td><span class="badge ${o.status}">${o.status.replace('_', ' ')}</span>${noteIcon(o)}</td>
      <td class="mono">${esc(o.container_no)}</td>
      <td class="muted">${fmtTime(o.created_at)}</td>
    </tr>`)
    .join('') || '<tr><td class="muted">No orders yet.</td></tr>';
}

// ---------------------------------------------------------------------------- polling

let busy = false;
async function refresh() {
  if (busy) return;
  busy = true;
  try {
    const [yard, order, orders] = await Promise.all([
      api('/yard'), api('/orders/current'), api('/orders?limit=15')]);
    lastYard = yard;
    renderStats(yard);
    renderBlockButtons(yard.blocks);
    renderCurrent(order, yard.queued);
    renderCorrection();
    renderOrders(orders);
    view.render(yard, order);
    $('conn').textContent = 'live';
    $('conn').className = 'conn ok';
  } catch (err) {
    $('conn').textContent = 'API unreachable';
    $('conn').className = 'conn bad';
    console.error(err);
  } finally {
    busy = false;
  }
}

refresh();
setInterval(refresh, POLL_MS);
