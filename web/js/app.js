import { predictProba } from './trees.js';
import { mountGame } from './game.js';

// ---------- Editable cost assumptions (MYR). Documented in the writeup; rescuers can change them. ----------
// Sources: SPCA Selangor clinic price list (spca.org.my/what-we-do/spay-neuter, checked 2026-12-16):
//   sterilization cat RM120 / dog RM180, vaccination RM50, deworming RM5.
// iMoney "Guide to pet expenses in Malaysia" (1 Jul 2025): consultation from RM35, food + litter RM50-200 a month.
// The Star (19 Jun 2024): surgery for serious cases RM500-1,000. Minor-injury figure is our estimate.
export const COSTS = {
  weeklyFood: { dog: { 1: 15, 2: 25, 3: 35, 4: 45 }, cat: 15 },   // food + litter/supplies, within iMoney's RM50-200/month
  weeklyOther: 0,
  consult: 35,                                                      // one vet visit, added to any vet milestone
  vaccination: 100,                                                 // two shots at SPCA's RM50
  deworming: 5,
  sterilization: { dog: 180, cat: 120 },
  treatment: { 2: 250, 3: 750 },                                    // minor (estimate) / serious (midpoint of RM500-1,000)
  // The campaign model was trained on US goals. We transfer goals in units of "typical gifts", not exchange rate:
  // DonorsChoose median gift is $25; we assume a typical Malaysian online pet donation of RM30 (editable).
  typicalGiftUsd: 25, typicalGiftMyr: 30,
};
export const COST_SOURCES = [
  ['SPCA Selangor clinic prices', 'https://www.spca.org.my/what-we-do/spay-neuter/'],
  ['iMoney: guide to pet expenses in Malaysia (2025)', 'https://www.imoney.my/articles/guide-to-pet-expenses-malaysia'],
  ['The Star: pet care can go up to thousands of ringgit (2024)', 'https://www.thestar.com.my/news/nation/2024/06/19/pet-care-can-go-up-to-thousands-of-ringgit'],
];
const TARGET_P = 0.85;               // each milestone should have >= this estimated chance to fully fund
const STATES = { 41336: 'Johor', 41325: 'Kedah', 41367: 'Kelantan', 41401: 'Kuala Lumpur', 41415: 'Labuan', 41324: 'Melaka', 41332: 'Negeri Sembilan', 41335: 'Pahang', 41330: 'Perak', 41380: 'Perlis', 41327: 'Pulau Pinang', 41345: 'Sabah', 41342: 'Sarawak', 41326: 'Selangor', 41361: 'Terengganu' };

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const rm = v => 'RM' + Math.round(v).toLocaleString('en-MY');
const models = {};
const store = { get(k) { try { return Number(localStorage.getItem(k) || 0); } catch { return Number(memStore[k] || 0); } },
                set(k, v) { try { localStorage.setItem(k, v); } catch { memStore[k] = v; } } };
const memStore = {};
async function loadJSON(name) { return models[name] ??= await (await fetch(`models/${name}.json`)).json(); }

// ---------- Photo appeal (ONNX in the browser) ----------
let session = null;
async function photoSession() {
  if (!session) {
    ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL('../vendor/', import.meta.url).href;
    // Normal hosting serves the .onnx file; hosts that can't serve .onnx get a base64 .js copy (built by tools/build_b64.py).
    let bytes;
    const r = await fetch('models/photo_appeal_fp16.onnx').catch(() => null);
    if (r && r.ok) bytes = new Uint8Array(await r.arrayBuffer());
    else { const b64 = (await import('../models/photo_appeal_fp16.b64.js')).default; bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0)); }
    session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  }
  return session;
}
function toTensorAndStats(bitmap) {
  // Resize short side to 256, center-crop 224 (same as training), return CHW float tensor + simple photo stats.
  const s = 256 / Math.min(bitmap.width, bitmap.height);
  const w = Math.round(bitmap.width * s), h = Math.round(bitmap.height * s);
  const c = new OffscreenCanvas(224, 224), ctx = c.getContext('2d');
  ctx.drawImage(bitmap, -(w - 224) / 2, -(h - 224) / 2, w, h);
  const d = ctx.getImageData(0, 0, 224, 224).data, n = 224 * 224;
  const x = new Float32Array(3 * n), gray = new Float32Array(n);
  let bright = 0;
  for (let i = 0; i < n; i++) {
    const r = d[i * 4] / 255, g = d[i * 4 + 1] / 255, b = d[i * 4 + 2] / 255;
    x[i] = r; x[n + i] = g; x[2 * n + i] = b;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b; bright += gray[i];
  }
  let lap = 0, lap2 = 0, m = 0;
  for (let yy = 1; yy < 223; yy++) for (let xx = 1; xx < 223; xx++) {
    const i = yy * 224 + xx, v = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - 224] - gray[i + 224];
    lap += v; lap2 += v * v; m++;
  }
  const sharp = lap2 / m - (lap / m) ** 2;
  return { tensor: new ort.Tensor('float32', x, [1, 3, 224, 224]), brightness: bright / n, sharpness: sharp, aspect: bitmap.width / bitmap.height };
}
function percentile(score, q) { let i = 0; while (i < 100 && q[i + 1] <= score) i++; return i; }
function photoTips(st) {
  const t = [];
  if (st.brightness < 0.3) t.push('a bit dark: try daylight');
  if (st.brightness > 0.8) t.push('very bright: avoid direct flash');
  if (st.sharpness < 0.0015) t.push('looks blurry: hold steady or tap to focus');
  if (st.aspect > 1.8 || st.aspect < 0.55) t.push('very wide or tall: crop closer to the pet');
  return t;
}

const state = { photos: [] };
async function loadSamples() {
  const names = ['sample1.jpg', 'sample2.jpg', 'sample3.jpg'];
  const files = await Promise.all(names.map(async n => new File([await (await fetch('samples/' + n)).blob()], n, { type: 'image/jpeg' })));
  return onPhotos({ target: { files } });
}
async function onPhotos(e) {
  const files = [...e.target.files].slice(0, 6);
  if (!files.length) return;
  $('#photoStatus').textContent = 'Loading photo model (8 MB, cached after the first time)...';
  state.photos = [];
  try {
    const [sess, cal] = await Promise.all([photoSession(), loadJSON('photo_calibration')]);
    for (const f of files) {
      if (!f.type.startsWith('image/')) continue;
      let bmp;
      try { bmp = await createImageBitmap(f); } catch { continue; }
      const st = toTensorAndStats(bmp);
      const out = await sess.run({ image: st.tensor });
      const score = out.appeal.data[0];
      state.photos.push({ url: URL.createObjectURL(f), bmp, score, pct: percentile(score, cal.pred_quantiles), tips: photoTips(st) });
    }
  } catch (err) {
    $('#photoStatus').textContent = 'Photo model could not run in this browser. You can still build the campaign.';
    console.error(err); return;
  }
  state.photos.sort((a, b) => b.score - a.score);
  $('#photoStatus').textContent = state.photos.length ? `Ranked ${state.photos.length} photo(s). The top one becomes the cover.` : 'No readable images found.';
  $('#photoGrid').innerHTML = state.photos.map((p, i) => `
    <figure class="${i === 0 ? 'best' : ''}"><img src="${p.url}" alt="pet photo ${i + 1}">
      <figcaption>${i === 0 ? '⭐ Cover · ' : ''}more appealing than ${p.pct}% of shelter photos
      ${p.tips.length ? `<br><span class="tip">Tip: ${esc(p.tips.join('; '))}</span>` : ''}</figcaption></figure>`).join('');
}

// ---------- Adoption wait -> care cost ----------
function readForm() {
  const fd = new FormData($('#petForm')), o = Object.fromEntries(fd.entries());
  for (const k of ['Type', 'Age', 'Gender', 'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'State', 'Fee', 'mixed_breed', 'prior'])
    o[k] = Number(o[k]);
  o.name = (o.name || '').trim(); o.story = (o.story || '').trim();
  return o;
}
function validate(o) {
  if (!o.name) return 'Please give the pet a name.';
  if (!(o.Age >= 0 && o.Age <= 240)) return 'Age should be between 0 and 240 months.';
  if (!(o.Fee >= 0 && o.Fee <= 3000)) return 'Fee should be between RM0 and RM3,000.';
  if (!(o.prior >= 0 && o.prior <= 500)) return 'Past campaigns should be between 0 and 500.';
  if (o.payLink && !/^https:\/\//i.test(o.payLink)) return 'Donation link must start with https://';
  return '';
}
async function adoptionWait(o) {
  const m = await loadJSON('adoption');
  const row = { ...o, Quantity: 1, PhotoAmt: Math.max(1, state.photos.length), desc_len: o.story.length };
  const p = predictProba(m, m.features.map(f => row[f]));
  return { p, days: p.reduce((s, v, i) => s + v * m.days[i], 0) };
}
function careItems(o, days) {
  const dog = o.Type === 1, items = [];
  if (o.Health > 1) items.push({ label: o.Health === 3 ? 'Treatment for serious injury' : 'Treatment for minor injury', cost: COSTS.treatment[o.Health], urgent: true });
  if (o.Vaccinated !== 1) items.push({ label: 'Vaccinations', cost: COSTS.vaccination, urgent: true });
  if (o.Dewormed !== 1) items.push({ label: 'Deworming', cost: COSTS.deworming, urgent: true });
  if (items.length) items.unshift({ label: 'Vet consultation', cost: COSTS.consult, urgent: true });
  if (o.Sterilized !== 1 && o.Age >= 5) items.push({ label: 'Sterilization', cost: COSTS.sterilization[dog ? 'dog' : 'cat'] });
  const weekly = (dog ? COSTS.weeklyFood.dog[o.MaturitySize] : COSTS.weeklyFood.cat) + COSTS.weeklyOther;
  const weeks = Math.max(1, Math.round(days / 7));
  for (let w = 0; w < weeks; w++) items.push({ label: 'Week of food and care', cost: weekly, week: true });
  return { items, weekly, weeks };
}

// ---------- Campaign success -> milestone plan ----------
function appealText(o, need, weeks) {
  const kind = o.Type === 1 ? 'dog' : 'cat';
  const age = o.Age < 12 ? `${o.Age}-month-old` : `${Math.round(o.Age / 12)}-year-old`;
  const vet = need.items.filter(i => !i.week).map(i => i.label.toLowerCase());
  return {
    title: `Help ${o.name} get ready for a home`,
    body: `${o.name} is ${/^[8]|^11-|^18-/.test(age) ? 'an' : 'a'} ${age} ${kind} in ${STATES[o.State] || 'Malaysia'} waiting for a family. ` +
      (o.story ? o.story + ' ' : '') +
      (vet.length ? `Before adoption, ${o.name} needs ${vet.join(', ')}. ` : '') +
      `Our models expect about ${weeks} week${weeks > 1 ? 's' : ''} in care, at about ${rm(need.weekly)} a week. Every gift goes straight to the rescuer looking after ${o.name}.`,
  };
}
async function pSuccess(goalMyr, o, text) {
  const m = await loadJSON('campaign'), now = new Date();
  const x = { log_cost: Math.log1p(goalMyr / COSTS.typicalGiftMyr * COSTS.typicalGiftUsd), log_seq: Math.log1p(o.prior + 1), title_len: text.title.length,
    essay_len: text.body.length, essay_words: text.body.split(/\s+/).length, essay_excl: (text.body.match(/!/g) || []).length,
    month: now.getMonth() + 1, dow: (now.getDay() + 6) % 7 };
  return predictProba(m, m.features.map(f => x[f]))[0];
}
async function planMilestones(need, o, text) {
  // Greedy: urgent vet items first, then other vet, then weeks of care; grow each milestone while P(fund) stays >= TARGET_P.
  const order = [...need.items.filter(i => i.urgent), ...need.items.filter(i => !i.urgent && !i.week), ...need.items.filter(i => i.week)];
  const ms = []; let cur = [];
  for (const it of order) {
    const trial = [...cur, it], goal = trial.reduce((s, i) => s + i.cost, 0);
    if (cur.length && await pSuccess(goal, o, text) < TARGET_P) { ms.push(cur); cur = [it]; } else cur = trial;
  }
  if (cur.length) ms.push(cur);
  const out = [];
  for (const items of ms) {
    const goal = items.reduce((s, i) => s + i.cost, 0), weeks = items.filter(i => i.week).length;
    const named = items.filter(i => !i.week).map(i => i.label);
    if (weeks) named.push(`${weeks} week${weeks > 1 ? 's' : ''} of food and care`);
    out.push({ goal, label: named.join(' + '), p: await pSuccess(goal, o, text) });
  }
  const total = need.items.reduce((s, i) => s + i.cost, 0);
  return { milestones: out, total, pSingle: await pSuccess(total, o, text) };
}
function askLadder(need, o) {
  const w = need.weekly;
  return [
    { amt: Math.round(w), what: '1 week of food and care' },
    { amt: COSTS.consult + COSTS.vaccination + COSTS.deworming, what: 'a vet visit with vaccinations and deworming' },
    { amt: Math.round(w * 4), what: 'a month of care' },
    { amt: Math.round(w * 4 + (o.Type === 1 ? COSTS.sterilization.dog : COSTS.sterilization.cat)), what: 'a month of care plus sterilization' },
  ];
}

// ---------- Build ----------
async function onBuild(e) {
  e.preventDefault();
  const o = readForm(), err = validate(o);
  $('#formError').textContent = err;
  if (err) { if (!o.name) $('input[name=name]').focus(); return; }
  const btn = $('#buildBtn'); btn.disabled = true; btn.textContent = 'Building...';
  try { await build(o); } catch (e) { console.error(e); $('#formError').textContent = 'Something went wrong building the campaign. Please try again.'; }
  finally { btn.disabled = false; btn.textContent = 'Build campaign: run the models'; }
}
async function build(o) {
  const wait = await adoptionWait(o);
  const need = careItems(o, wait.days);
  const text = appealText(o, need, need.weeks);
  const plan = await planMilestones(need, o, text);
  const ladder = askLadder(need, o);
  const labels = ['Same day', '1-7 days', '8-30 days', '31-90 days', '100+ days'];
  $('#results').hidden = false;
  requestAnimationFrame(() => $('#results').scrollIntoView({ behavior: 'smooth', block: 'start' }));
  $('#insights').innerHTML = `
    <div class="stat"><b>${Math.round(wait.days)} days</b><span>expected time in care before adoption</span></div>
    <div class="bars">${wait.p.map((v, i) => `<div><span>${labels[i]}</span><i style="width:${(v * 100).toFixed(0)}%"></i><em>${(v * 100).toFixed(0)}%</em></div>`).join('')}</div>
    <div class="stat"><b>${rm(plan.total)}</b><span>estimated cost to care for ${esc(o.name)} until adoption</span></div>
    <p>One goal of ${rm(plan.total)} has an estimated <b>${(plan.pSingle * 100).toFixed(0)}%</b> chance to fully fund.
       Split into ${plan.milestones.length} milestone${plan.milestones.length > 1 ? 's' : ''}, each has <b>${(Math.min(...plan.milestones.map(m => m.p)) * 100).toFixed(0)}%</b> or better:</p>
    <ol class="ms">${plan.milestones.map(m => `<li><b>${rm(m.goal)}</b> ${esc(m.label)} <small>${(m.p * 100).toFixed(0)}% chance</small></li>`).join('')}</ol>
    <details class="costs"><summary>Cost assumptions and sources</summary>
      <ul>${need.items.filter(i => !i.week).map(i => `<li>${esc(i.label)}: ${rm(i.cost)}</li>`).join('')}
      <li>Food and supplies: ${rm(need.weekly)} a week</li></ul>
      <p>${COST_SOURCES.map(([t, u]) => `<a href="${u}" target="_blank" rel="noopener">${esc(t)}</a>`).join(' · ')}</p></details>
    <h2>4. See the donor page</h2><p class="hint">This is the page you share. Donors pick an amount; in this demo, donations are simulated.</p><button class="primary" id="viewCampaign">Open the donor page</button>`;
  const cover = state.photos[0] ? await thumb(state.photos[0].bmp) : null;
  state.campaign = { o: { name: o.name, Type: o.Type, State: o.State, payLink: o.payLink || '' }, text, plan, ladder, cover };
  $('#viewCampaign').onclick = () => showCampaign(state.campaign, false);
}
async function thumb(bmp) {
  const s = 360 / Math.max(bmp.width, bmp.height), c = document.createElement('canvas');
  c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.7);
}

// ---------- Campaign page, sharing, simulated checkout ----------
const enc = obj => btoa(unescape(encodeURIComponent(JSON.stringify(obj))));
const dec = s => JSON.parse(decodeURIComponent(escape(atob(s))));
function raisedKey(c) { return 'raised:' + c.o.name + ':' + c.plan.total; }
function showCampaign(c, shared) {
  $('#builder').hidden = shared; const el = $('#campaign'); el.hidden = false;
  const raised = store.get(raisedKey(c));
  let left = raised;
  const ms = c.plan.milestones.map(m => { const got = Math.min(m.goal, Math.max(0, left)); left -= m.goal; return { ...m, got }; });
  const active = ms.find(m => m.got < m.goal) || ms[ms.length - 1];
  el.innerHTML = `
    <article class="camp">
      ${c.cover ? `<img class="cover" src="${c.cover}" alt="${esc(c.o.name)}">` : ''}
      <h1>${esc(c.text.title)}</h1>
      <p>${esc(c.text.body)}</p>
      <div class="sponsor">🤝 Sponsor match (simulated): a local pet-food partner matches the first RM200 raised, 1:1.</div>
      <h3>Now funding: ${esc(active.label)}</h3>
      <div class="progress"><i style="width:${Math.min(100, active.got / active.goal * 100).toFixed(0)}%"></i></div>
      <p class="hint">${rm(active.got)} of ${rm(active.goal)} · milestone ${ms.indexOf(active) + 1} of ${ms.length} · ${rm(raised)} raised in total</p>
      <div class="ladder">${c.ladder.map((a, i) => `<button class="${i === 1 ? 'primary' : ''}" data-amt="${a.amt}">${rm(a.amt)}<small>${esc(a.what)}</small></button>`).join('')}</div>
      <div id="game" class="game"></div>
      <div class="row"><button id="share">Copy share link</button>${shared ? '' : '<button id="back">Back to builder</button>'}</div>
      <p class="hint" id="shareMsg"></p>
    </article>`;
  el.querySelectorAll('.ladder button').forEach(b => b.onclick = () => checkout(c, Number(b.dataset.amt)));
  $('#share').onclick = async () => {
    const url = location.href.split('#')[0] + '#c=' + enc(c);
    try { await navigator.clipboard.writeText(url); $('#shareMsg').textContent = 'Link copied. Anyone with it sees this campaign page.'; }
    catch { $('#shareMsg').textContent = url; }
  };
  if (!shared) $('#back').onclick = () => { el.hidden = true; };
  mountGame($('#game'), { petName: c.o.name, store, onUnlock: credit => {
    if (!credit) return;
    const k = raisedKey(c); store.set(k, store.get(k) + credit);
    const total = store.get(k), hint = el.querySelector('.camp .hint');
    if (hint) hint.textContent = hint.textContent.replace(/RM[\d,.]+ raised in total/, rm(total) + ' raised in total');
  } }).catch(e => { console.error(e); $('#game').textContent = ''; });
  el.scrollIntoView({ behavior: 'smooth' });
}
let lastGift = 0;
function checkout(c, amt) {
  const d = $('#checkout');
  $('#coAmount').textContent = rm(amt);
  $('#coLink').innerHTML = c.o.payLink ? `Real payments would go to: <code>${esc(c.o.payLink)}</code>` : 'The rescuer has not added a payment link yet.';
  d.showModal();
  d.onclose = () => {
    if (d.returnValue !== 'ok') return;
    if (Date.now() - lastGift < 5000) { alertMsg('Slow down: one test gift every few seconds.'); return; }   // demo rate limit
    lastGift = Date.now();
    const k = raisedKey(c), prev = store.get(k), matched = store.get(k + ':m');
    const match = Math.max(0, Math.min(amt, 200 - matched));   // sponsor matches donor gifts 1:1 until RM200 of matching is used
    store.set(k + ':m', matched + match);
    store.set(k, prev + amt + match);
    showCampaign(c, $('#builder').hidden);
  };
}
function alertMsg(t) { const p = $('#shareMsg'); if (p) p.textContent = t; }

// ---------- Boot ----------
$('#stateSel').innerHTML = Object.entries(STATES).map(([k, v]) => `<option value="${k}" ${k === '41326' ? 'selected' : ''}>${v}</option>`).join('');
$('#photos').addEventListener('change', onPhotos);
$('#samples').addEventListener('click', loadSamples);
$('#petForm').addEventListener('submit', onBuild);
if (location.hash.startsWith('#c=')) {
  try { showCampaign(dec(location.hash.slice(3)), true); } catch { $('#formError').textContent = 'That campaign link looks broken.'; }
}
