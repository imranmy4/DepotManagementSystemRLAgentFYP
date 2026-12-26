/** Demo "control tower" panel, added to the operator UI by demo/server.py. It plays the gate /
 *  control-tower system: gate-in and gate-out orders go to the product API (POST /orders/*),
 *  exactly as an external system would send them; yard building, time and autoplay use /demo. */

const $ = id => document.getElementById(id);

async function call(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map(e => e.msg).join('; ') : res.statusText);
  }
  return data;
}

function say(msg, bad = false) {
  const el = $('demo-msg');
  el.textContent = msg;
  el.className = bad ? 'demo-msg bad' : 'demo-msg';
}

const num = id => Number($(id).value);

const card = document.createElement('section');
card.className = 'card demo';
card.innerHTML = `
  <details open>
    <summary><h2>Control tower (demo)</h2></summary>
    <div id="demo-stats" class="demo-stats muted">loading…</div>

    <h3>Gate</h3>
    <div class="demo-row">
      <input id="demo-cno" class="mono" maxlength="11" placeholder="container no. (blank = random)">
      <button type="button" id="demo-in">Gate in</button>
    </div>
    <div class="demo-row">
      <button type="button" id="demo-out">Gate out</button>
      <button type="button" id="demo-day">Day of traffic</button>
      <button type="button" id="demo-clear">Clear queue</button>
    </div>
    <div class="demo-grid">
      <label>Max in / day <input id="demo-max-in" type="number" min="0" max="100" value="5"></label>
      <label>Max out / day <input id="demo-max-out" type="number" min="0" max="100" value="5"></label>
    </div>

    <h3>Time</h3>
    <div class="demo-row">
      <input id="demo-days" type="number" min="1" max="365" value="7">
      <button type="button" id="demo-skip">Skip days</button>
    </div>

    <h3>Autoplay</h3>
    <div class="demo-row">
      <button type="button" id="demo-play" class="primary">Run</button>
      <label class="demo-check"><input id="demo-auto-days" type="checkbox" checked> new day when done</label>
    </div>
    <div class="demo-grid">
      <label>Actions / tick <input id="demo-speed" type="number" min="1" max="50" value="2"></label>
      <label>Tick (s) <input id="demo-every" type="number" min="0.2" max="10" step="0.1" value="1"></label>
    </div>

    <h3>Build yard</h3>
    <div class="demo-grid">
      <label>Fill % <input id="demo-fill" type="number" min="0" max="95" step="5" value="50"></label>
      <label>Ages
        <select id="demo-mode"><option value="structured">structured</option>
          <option value="uniform">uniform</option></select></label>
      <label>Mean age (d) <input id="demo-age-mean" type="number" min="1" max="365" value="10"></label>
      <label>Max age (d) <input id="demo-age-max" type="number" min="1" max="730" value="60"></label>
      <label>Seed <input id="demo-seed" type="number" min="0" value="0"></label>
    </div>
    <button type="button" id="demo-build" class="danger">Build yard (wipes everything)</button>
    <div id="demo-msg" class="demo-msg"></div>
  </details>`;
$('current').after(card);      // below the crane's current order, which autoplay drives

const traffic = () => ({ max_in: num('demo-max-in'), max_out: num('demo-max-out') });

async function refreshStats() {
  try {
    const s = await call('/demo/state');
    const age = s.mean_age == null ? '—' : `${s.mean_age.toFixed(0)} d`;
    $('demo-stats').innerHTML = `
      day <b>${s.day}</b> · mean age <b>${age}</b> · overdue &gt;${s.deadline} d <b>${s.overdue}</b><br>
      released <b>${s.retrieved}</b> · reshuffles/100 <b>${s.reshuffles_per_100.toFixed(0)}</b> ·
      travel/release <b>${s.travel_per_release.toFixed(1)}</b> · rejected <b>${s.rejected}</b>`;
    return s;
  } catch (err) { $('demo-stats').textContent = err.message; }
}

/** Run an action, report its outcome, refresh the demo statistics. */
async function act(fn) {
  try { say(await fn()); } catch (err) { say(err.message, true); }
  refreshStats();
}

$('demo-in').onclick = () => act(async () => {
  let no = $('demo-cno').value.trim().toUpperCase();
  if (!no) no = (await call('/demo/container-no')).container_no;
  const o = await call('/orders/inbound', { container_no: no, truck_no: 'DEMO' });
  $('demo-cno').value = '';
  return `Gate-in ${no}: order #${o.order_id} queued`;
});
$('demo-out').onclick = () => act(async () => {
  const o = await call('/orders/outbound', { truck_no: 'DEMO' });
  return `Gate-out: order #${o.order_id} queued`;
});
$('demo-day').onclick = () => act(async () => {
  const r = await call('/demo/day', traffic());
  return `Queued ${r.inbound} gate-in and ${r.outbound} gate-out orders`;
});
$('demo-clear').onclick = () => act(async () => `Rejected ${(await call('/demo/clear-queue', {})).rejected} queued order(s)`);
$('demo-skip').onclick = () => act(async () => {
  const r = await call('/demo/skip', { days: num('demo-days') });
  return `Skipped to day ${r.day}`;
});
$('demo-build').onclick = () => {
  if (!confirm('Build a new yard? This deletes every container, order and move.')) return;
  act(async () => {
    say('Building…');
    const r = await call('/demo/build', {
      fill: num('demo-fill') / 100, mode: $('demo-mode').value, age_mean: num('demo-age-mean'),
      age_max: num('demo-age-max'), seed: num('demo-seed') });
    return `Yard built: ${r.containers} containers`;
  });
};

// Autoplay: one /demo/step per tick; closing the tab stops it.
let timer = null, stepping = false;
async function tick() {
  if (stepping) return;
  stepping = true;
  try {
    await call('/demo/step', { n: num('demo-speed'), auto_days: $('demo-auto-days').checked, ...traffic() });
    refreshStats();
  } catch (err) { say(err.message, true); stopPlay(); }
  stepping = false;
}
function stopPlay() {
  clearInterval(timer);
  timer = null;
  $('demo-play').textContent = 'Run';
}
$('demo-play').onclick = () => {
  if (timer) return stopPlay();
  timer = setInterval(tick, Math.max(200, num('demo-every') * 1000));
  $('demo-play').textContent = 'Stop';
  tick();
};

refreshStats().then(s => {
  if (!s) return;
  $('demo-max-in').value = s.max_in;
  $('demo-max-out').value = s.max_out;
  $('demo-age-mean').value = s.age_mean;
  $('demo-age-max').value = s.age_max;
});
setInterval(() => { if (!timer) refreshStats(); }, 5000);
