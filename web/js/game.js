// "Pick the cutest" voting game. Each verified human vote unlocks a small sponsor gift for the campaign.
// Bot filtering: after VOTES votes, a logistic model (src/models/bot_detector.py) scores the session from
// timing, pointer movement, side bias and agreement with the photo model. Flagged sessions unlock nothing.
// Even if a bot gets through, caps bound the damage: RM0.10 per vote, RM2 per device per day, sponsor pool RM200.
export const GAME = { perVote: 0.10, deviceDailyCap: 2, poolCap: 200 };

const sigmoid = z => 1 / (1 + Math.exp(-z));
export function botProbability(model, feats) {
  let z = model.intercept;
  model.features.forEach((f, i) => { z += model.coef[i] * (feats[f] - model.mean[i]) / model.scale[i]; });
  return sigmoid(z);
}
export function sessionFeatures(votes, webdriver) {
  const rt = votes.map(v => v.rt), n = rt.length, mean = rt.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(rt.reduce((a, b) => a + (b - mean) ** 2, 0) / n), sorted = [...rt].sort((a, b) => a - b);
  const touch = votes.filter(v => v.touch).length > n / 2;
  // Taps on a phone produce no pointer path, so for touch sessions we impute typical human values for the two
  // pointer features and rely on timing, side bias and agreement (documented limitation).
  const moves = touch ? 24 : votes.reduce((a, v) => a + v.moves, 0) / n;
  const movesZero = touch ? 0 : votes.filter(v => v.moves === 0).length / n;
  const straight = touch ? 0.75 : votes.reduce((a, v) => a + v.straight, 0) / n;
  return {
    rt_median: (sorted[(n - 1) >> 1] + sorted[n >> 1]) / 2, rt_cv: mean ? sd / mean : 0, rt_min: sorted[0],
    moves_mean: moves, moves_zero: movesZero, straight_mean: straight,
    left_ratio: votes.filter(v => v.left).length / n, agree_model: votes.filter(v => v.agree).length / n,
    touch: touch ? 1 : 0, webdriver: webdriver ? 1 : 0,
  };
}

export async function mountGame(el, { petName, onUnlock, store }) {
  const [pool, model] = await Promise.all([
    fetch('game/pool.json').then(r => r.json()), fetch('models/bot_detector.json').then(r => r.json())]);
  const day = new Date().toDateString(), dayKey = 'game:' + day;
  let votes = [], shown = 0, path = null, pair = null, verdict = null;
  el.innerHTML = `
    <h3>Play: pick the cutest shelter pet</h3>
    <p class="hint">Each real vote unlocks RM${GAME.perVote.toFixed(2)} from our sponsor for ${petName} (simulated sponsor; up to RM${GAME.deviceDailyCap} a day per device). Votes are checked for bots after ${model.votes_per_session} picks.</p>
    <div class="duel"><button class="pick" data-side="0"><img alt="shelter pet A"></button><button class="pick" data-side="1"><img alt="shelter pet B"></button></div>
    <p class="hint" id="gameMsg"></p>
    <button type="button" id="botDemo" class="small">Demo: let a bot play</button>`;
  const btns = [...el.querySelectorAll('.pick')], msg = el.querySelector('#gameMsg');
  const next = () => {
    let a = Math.floor(Math.random() * pool.length), b;
    do b = Math.floor(Math.random() * pool.length); while (b === a);
    pair = [pool[a], pool[b]];
    btns.forEach((x, i) => { x.querySelector('img').src = 'game/' + pair[i].f; });
    shown = performance.now(); path = { moves: 0, len: 0, start: null, last: null, touch: false };
  };
  el.addEventListener('pointermove', e => {
    if (!path) return; const p = [e.clientX, e.clientY];
    if (path.last) path.len += Math.hypot(p[0] - path.last[0], p[1] - path.last[1]); else path.start = p;
    path.last = p; path.moves++;
  });
  const record = (side, evt) => {
    const end = evt ? [evt.clientX, evt.clientY] : null;
    const direct = path.start && end ? Math.hypot(end[0] - path.start[0], end[1] - path.start[1]) : 0;
    votes.push({ rt: (performance.now() - shown) / 1000, moves: path.moves, straight: path.len > 0 ? Math.min(1, direct / path.len) : 1,
      left: side === 0, agree: pair[side].score >= pair[1 - side].score, touch: evt?.pointerType === 'touch' });
    if (votes.length === model.votes_per_session) {
      const p = botProbability(model, sessionFeatures(votes, navigator.webdriver));
      verdict = p < 0.5 ? 'human' : 'bot';
      if (verdict === 'human') {
        const used = store.get(dayKey), credit = Math.max(0, Math.min(GAME.perVote * votes.length, GAME.deviceDailyCap - used));
        store.set(dayKey, used + credit); onUnlock(credit);
        msg.textContent = credit > 0 ? `Verified! Your ${votes.length} votes unlocked RM${credit.toFixed(2)} for ${petName}. Keep playing for fun.` : `Thanks! You've reached today's RM${GAME.deviceDailyCap} sponsor limit on this device.`;
      } else msg.textContent = `These votes look automated (bot score ${(p * 100).toFixed(0)}%), so no sponsor money was unlocked.`;
      msg.dataset.verdict = verdict; msg.dataset.p = p.toFixed(3);
    } else if (!verdict) msg.textContent = `${votes.length} of ${model.votes_per_session} votes`;
    next();
  };
  btns.forEach((x, i) => x.addEventListener('click', e => record(i, e)));
  // A scripted bot for the demo video: fixed fast clicks, no pointer path, always the left photo.
  el.querySelector('#botDemo').onclick = async () => {
    votes = []; verdict = null;
    for (let i = 0; i < model.votes_per_session; i++) { await new Promise(r => setTimeout(r, 120)); record(0, null); }
  };
  next();
}
