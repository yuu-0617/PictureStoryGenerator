// えほんのたね — 紙芝居（子どもの絵 / おはなしの たな）と、寝る前の「声だけ」
// 絵は木の枠の中に出し、声が終わったら横へ引き抜いて次の場面へ（自動でめくる）。
import {
  $, api, ApiError, store, show, sleep, play, stopVoice, unlockAudio, filler, HYOSHIGI, synthesize,
  holdToRecord, transcribe, releaseMicrophone, childName, helpVoice, allowPause, setPaused, isPaused, unpaused
} from "./core.js";
import {session, goHome, mountTane, showEnough, needConsentAgain, refreshUsage} from "./main.js";

const kami = {runId: 0, shot: 0, front: null, back: null, regions: [], rec: null, choice: null, endButtons: null};
const alive = (id) => id === kami.runId && !$(".kami").hidden;

// ---------- 一時停止 ----------
// 声を聞いているあいだだけボタンを出す。子どもが答える・選ぶ・待つところでは出さない
function pausable(on) {
  $("#kami-pause").hidden = !on;
  allowPause(on, showPaused);
}
function showPaused(on) {
  $("#kami-pause").classList.toggle("paused", on);
  $("#kami-pause").setAttribute("aria-label", on ? "つづきを きく" : "とめる");
  $("#kami-resume").hidden = !on;
  // 絵のゆっくりした動きも、声と一緒に止める・続ける
  for (const motion of $("#kami-window").getAnimations({subtree: true})) on ? motion.pause() : motion.play();
}
// unlockAudio は呼ばない（流している声が、準備用の無音に入れ替わってしまう）
$("#kami-pause").addEventListener("click", () => setPaused(!isPaused()));
$("#kami-resume").addEventListener("click", () => setPaused(false));

// ---------- 絵を寄せる・めくる ----------
// 絵の要素が見つからないときに、代わりに寄せる所
const SIDES = [{label: "_left", box_2d: [150, 0, 850, 560]}, {label: "_right", box_2d: [150, 440, 850, 1000]}];

// 1枚の絵でも場面が変わって見えるように、同じ見せ方を続けない。最初と最後は絵の全体
function planShots(scenes) {
  let spots = [...new Set(kami.regions.map((r) => r.label))];
  if (spots.length < 2) spots = [...spots, ...SIDES.map((r) => r.label)];
  let before = "", turn = 0;
  return scenes.map((scene, i) => {
    let label = scene.focus || "ぜんたい";
    if (i === 0 || i === scenes.length - 1) label = "ぜんたい";
    else if (label === "ぜんたい" || label === before) {
      while (spots[turn % spots.length] === before) turn += 1;
      label = spots[turn % spots.length];
      turn += 1;
    }
    before = label;
    return label;
  });
}
const MAX_ZOOM = 2.6;

function focusTransform(img, label, drift = 1) {
  const win = $("#kami-window");
  const W = win.clientWidth, H = win.clientHeight;
  const iw = img.naturalWidth || 4, ih = img.naturalHeight || 3;
  // 子どもの絵は全体が見えるように、用意した絵は枠いっぱいに
  const base = kami.cover ? Math.max(W / iw, H / ih) : Math.min(W / iw, H / ih);
  const dw = iw * base, dh = ih * base;
  img.style.width = `${dw}px`;
  img.style.height = `${dh}px`;
  const region = kami.regions.find((r) => r.label === label) || SIDES.find((r) => r.label === label);
  let z = 1, cx = dw / 2, cy = dh / 2;
  if (region) {
    const zoomFor = ([y0, x0, y1, x1], margin) =>
      Math.min(W / ((x1 - x0) * dw * margin), H / ((y1 - y0) * dh * margin));
    let box = region.box_2d.map((v) => v / 1000);
    let fitZoom = zoomFor(box, 1.45);
    const hero = kami.regions[0];
    if (fitZoom > MAX_ZOOM && hero && hero !== region) {
      // 草やボールのように小さい物だけに寄ると、主役の顔が切れて余白ばかりになる。主役も入る広さで見せる
      const h = hero.box_2d.map((v) => v / 1000);
      box = [Math.min(box[0], h[0]), Math.min(box[1], h[1]), Math.max(box[2], h[2]), Math.max(box[3], h[3])];
      fitZoom = zoomFor(box, 1.12);
      // 主役と小さい物が絵の端と端にあると、両方入れたら絵の全体と同じで動かない。主役に寄る
      if (fitZoom < 1.25) {
        box = h;
        fitZoom = zoomFor(box, 1.45);
      }
    }
    cx = (box[1] + box[3]) / 2 * dw; cy = (box[0] + box[2]) / 2 * dh;
    z = Math.max(1, Math.min(MAX_ZOOM, fitZoom));
  }
  z *= drift;
  const fit = (size, view, center) => (size * z >= view
    ? Math.min(0, Math.max(view - size * z, view / 2 - center * z))
    : (view - size * z) / 2);
  return `translate(${fit(dw, W, cx)}px, ${fit(dh, H, cy)}px) scale(${z})`;
}

function setFocus(card, label, {animate = false, drift = 1} = {}) {
  const img = card.querySelector("img");
  img.style.transition = animate ? (animate === "move" ? "transform 5s cubic-bezier(.3,0,.3,1)" : "transform 16s linear") : "none";
  img.style.transform = focusTransform(img, label, drift);
}

function loadImage(img, src) {
  return new Promise((resolve) => {
    if (img.getAttribute("src") === src && img.complete) return resolve();
    img.onload = img.onerror = () => resolve();
    img.src = src;
  });
}

// いまの絵を横へ引き抜いて、次の場面（src の絵の label の所）を見せる
// from を渡すと、そこから label の所まで、はっきり動く
async function pullTo(id, src, label, from = "") {
  await unpaused();
  if (!alive(id)) return;
  const out = kami.front, next = kami.back;
  await loadImage(next.querySelector("img"), src);
  if (!alive(id)) return;
  setFocus(next, from || label);
  next.style.transition = "none";
  next.style.transform = "none";
  next.style.zIndex = 1;
  out.style.zIndex = 2;
  out.style.transition = "transform .9s cubic-bezier(.5,0,.75,0)";
  out.style.transform = "translateX(-112%)";
  await sleep(920);
  await unpaused();
  out.style.transition = "none";
  out.style.transform = "none";
  out.style.zIndex = 0;
  kami.front = next; kami.back = out;
  if (!alive(id)) return;
  requestAnimationFrame(() => setFocus(next, label, from ? {animate: "move"} : {animate: true, drift: 1.07}));
  // 1枚の文が長いので、寄ったあとも止まって見えないよう、ゆっくり動かし続ける
  const shot = ++kami.shot;
  if (from) next.querySelector("img").addEventListener("transitionend", () => {
    if (alive(id) && shot === kami.shot) setFocus(next, label, {animate: true, drift: 1.07});
  }, {once: true});
}

async function say(id, url, text, kind = "") {
  if (!alive(id)) return;
  pausable(kind !== "ask" && kind !== "help");
  if (text !== undefined) {
    $("#kami-text").textContent = text;
    $("#kami-text").className = `kami-text ${kind}`;
  }
  if (url) await play(url);
  if (alive(id)) await sleep(600);
  await unpaused();
}

function title(text, sub = "") {
  $("#kami-title").innerHTML = "";
  $("#kami-title").append(text);
  if (sub) {
    const small = document.createElement("small");
    small.textContent = sub;
    $("#kami-title").append(small);
  }
  $("#kami-title").classList.toggle("on", Boolean(text));
}

async function openStage(firstSrc) {
  kami.runId += 1;
  const id = kami.runId;
  pausable(false);
  const cards = document.querySelectorAll(".kami-card");
  kami.front = cards[0]; kami.back = cards[1];
  kami.front.style.zIndex = 2; kami.back.style.zIndex = 0;
  for (const el of ["#kami-wait", "#kami-ask", "#kami-choices", "#kami-end", "#kami-helper", "#kami-type"]) $(el).hidden = true;
  $("#kami-dream").classList.remove("on");
  $("#kami-text").textContent = "";
  title("");
  show("kami");
  await loadImage(kami.front.querySelector("img"), firstSrc);
  setFocus(kami.front, "ぜんたい");
  return id;
}

async function opening(id, titleText, titleUrl, sub) {
  title(titleText, sub);
  await play(HYOSHIGI);
  if (!alive(id)) return;
  await say(id, filler("hajimari"));
  await say(id, titleUrl, "");
  title("");
}

async function closing(id, src, nextPrompt, buttons) {
  if (!alive(id)) return;
  await pullTo(id, src, "ぜんたい");
  if (!alive(id)) return;
  pausable(false);
  $("#kami-dream").classList.remove("on");
  $("#kami-text").textContent = "";
  title("おしまい");
  await play(filler("oshimai"));
  await play(HYOSHIGI);
  if (!alive(id)) return;
  $("#kami-next").textContent = nextPrompt || "";
  const row = $("#kami-end-row");
  row.replaceChildren(...buttons.map(([label, cls, fn]) => {
    const b = document.createElement("button");
    b.className = cls;
    b.textContent = label;
    b.onclick = () => { unlockAudio(); fn(); };
    return b;
  }));
  $("#kami-end").hidden = false;
  refreshUsage();
}

// questionUrl: 聞きのがしたとき、吹き出しをさわると もういちど流す声
function waitForChoice(choices, questionUrl) {
  const bubble = $("#kami-text");
  bubble.onclick = () => { unlockAudio(); stopVoice(); play(questionUrl); };
  return new Promise((resolve) => {
    const box = $("#kami-choices");
    box.replaceChildren(...choices.map((choice) => {
      const b = document.createElement("button");
      b.textContent = choice;
      b.onclick = () => { unlockAudio(); box.hidden = true; resolve(choice); };
      return b;
    }));
    box.hidden = false;
    kami.choice = () => { box.hidden = true; resolve(null); };
  }).finally(() => { bubble.onclick = null; });
}

// 結末を待つあいだ、だまって止まって見えないようにする。
// 「どうなるかな？」のあともまだなら、少し間をおいて「もうすぐ はじまるよ」を1回だけ。
// 早くできたときは足さない。そのあとは、たねの子がゆれて待つ。
async function whileWaiting(id, request) {
  pausable(false);
  let ready = false;
  const settled = request.then(() => { ready = true; }, () => { ready = true; });
  const tane = mountTane($("#kami-wait-tane"));
  $("#kami-wait").hidden = false;
  try {
    for (const [i, key] of ["tsuzuki", "mousugu"].entries()) {
      if (i > 0) await Promise.race([settled, sleep(1200)]);
      if (!alive(id) || (i > 0 && ready)) break;
      tane.dataset.state = "talking";
      await play(filler(key));
      tane.dataset.state = "thinking";
    }
    return await request;
  } finally {
    if (alive(id)) $("#kami-wait").hidden = true;
  }
}

// ---------- 子どもの絵の紙芝居 ----------
let drawing = null;

export async function playDrawingStory(story, {image, regions}) {
  drawing = {story, image, regions};
  kami.cover = false;
  kami.regions = regions || [];
  const id = await openStage(image);
  runDrawing(id).catch((error) => fail(error, id));
}

async function runDrawing(id) {
  const {story: data, image} = drawing;
  $("#kami-end").hidden = true; // 「もういちど みる」のとき、前の「おしまい」を残さない
  if (!data.ending && data.audio_url_choices && !data.endingsRequested) {
    // 見ているあいだに、2つの結末を裏で作っておく（選んだらすぐ始まる）
    data.endingsRequested = true;
    api("/api/v1/story/prepare-endings", {
      method: "POST",
      json: {consent_id: store.data.consentId, book_id: data.book_id, child_name: childName(),
        child_age: store.data.child.age, child_avoid: store.data.child.avoid, today_note: data.todayNote || ""}
    }).catch(() => {});
  }
  const main = kami.regions[0]?.label || "ぜんたい";
  await opening(id, data.title, data.audio_url_title);
  const scenes = data.scenes?.length ? data.scenes : [{text: data.story_text, focus: "ぜんたい", audio_url: data.audio_url_narrator}];
  const shots = planShots(scenes);
  const spot = kami.regions[0]?.label || "_left";
  for (const [i, scene] of scenes.entries()) {
    if (!alive(id)) return;
    // 寄る場面は全体から近づき、全体の場面は寄った所から引く
    await pullTo(id, image, shots[i], shots[i] === "ぜんたい" ? spot : "ぜんたい");
    await say(id, scene.audio_url, scene.text);
  }
  if (!alive(id)) return;
  await pullTo(id, image, main);
  await say(id, data.audio_url_character, `「${data.character_line}」`, "line");

  let ending = data.ending || null;
  const choices = (data.choices || []).slice(0, 2);
  if (!ending && data.audio_url_choices && choices.length === 2 && alive(id)) {
    await pullTo(id, image, "ぜんたい");
    const asking = say(id, data.audio_url_choices, "つぎは どうする？", "ask");
    const choice = await waitForChoice(choices, data.audio_url_choices);
    if (!choice || !alive(id)) return;
    stopVoice();
    await asking;
    $("#kami-text").textContent = `「${choice}」`;
    try {
      ending = await whileWaiting(id, api("/api/v1/story/continue", {
        method: "POST",
        json: {consent_id: store.data.consentId, book_id: data.book_id, selected_choice: choice,
          child_name: childName(), child_age: store.data.child.age, child_avoid: store.data.child.avoid,
          today_note: data.todayNote || "", voice: store.data.voice}
      }));
      data.ending = ending;
      // セリフの声は、語りを流しているあいだに仕上がる
      const made = ending;
      made.characterVoice = api("/api/v1/story/ending-voice", {
        method: "POST", json: {consent_id: store.data.consentId, book_id: data.book_id}
      }).then((voice) => voice.audio_url_character).catch(() => null);
    } catch {
      ending = null;
    }
  }
  if (ending && alive(id)) {
    await pullTo(id, image, "ぜんたい");
    await say(id, ending.audio_url_narrator, ending.ending_text);
    await pullTo(id, image, main);
    const lineVoice = await ending.characterVoice;
    await say(id, lineVoice, `「${ending.character_line}」`, "line");
    if (!lineVoice && alive(id)) await sleep(2500); // 声がないときも、読める間をおく
  }
  await closing(id, image, (ending || data).next_action_prompt, [
    ["もういちど みる", "soft", () => { kami.runId += 1; const again = kami.runId; runDrawing(again).catch((e) => fail(e, again)); }],
    ["おしまい", "go", finish]
  ]);
}

// ---------- おはなしの たな ----------
let tale = null;
const taleFile = (name) => `/static/tales/${tale.id}/${name}`;
const taleVoice = (name) => `/static/tales/${tale.id}/${store.data.voice}/${name}`;

export async function playTale(t) {
  tale = t;
  kami.cover = true;
  kami.regions = [];
  const id = await openStage(taleFile("s0.webp"));
  runTale(id).catch((error) => fail(error, id));
}

// キャラクターが問いかけ、ボタンを押して答えてもらう。返り値は答えの文字（とばしたら ""）
async function askChild(id, questionText, questionUrl) {
  pausable(false);
  const tane = mountTane($("#kami-tane"));
  $("#kami-child").textContent = "";
  $("#kami-ask").hidden = false;
  $("#kami-helper").hidden = false;
  $("#kami-text").textContent = questionText;
  $("#kami-text").className = "kami-text ask";
  tane.dataset.state = "talking";
  await play(questionUrl);
  if (!alive(id)) return "";
  tane.dataset.state = "idle";
  for (;;) {
    kami.rec = holdToRecord($("#kami-mic"), {
      onPress: () => { tane.dataset.state = "listening"; },
      onRelease: () => { tane.dataset.state = "idle"; },
      onTooShort: () => { tane.dataset.state = "talking"; play(filler("nagaku")).then(() => { tane.dataset.state = "idle"; }); }
    });
    const result = await kami.rec.promise;
    kami.rec = null;
    if (!alive(id) || !result) return "";
    if (result.micError) { $("#kami-type").hidden = false; play(helpVoice("yobu")); continue; }
    let text = typeof result.text === "string" ? result.text.trim() : "";
    if (!text && result.blob) {
      tane.dataset.state = "thinking";
      play(filler(`ack-${1 + Math.floor(Math.random() * 4)}`));
      text = await transcribe(result.blob);
      if (!alive(id)) return "";
    }
    if (text) {
      $("#kami-child").textContent = `「${text}」`;
      return text;
    }
    tane.dataset.state = "talking";
    await play(filler("again"));
    tane.dataset.state = "idle";
  }
}

function hideAsk() {
  $("#kami-ask").hidden = true;
  $("#kami-helper").hidden = true;
  $("#kami-type").hidden = true;
  releaseMicrophone();
}

async function runTale(id) {
  const t = tale;
  await opening(id, t.title, taleFile("title.m4a"), t.origin);
  const predictions = [];
  for (const [i, scene] of t.scenes.entries()) {
    if (!alive(id)) return;
    if (i > 0) await pullTo(id, taleFile(`s${i}.webp`), "ぜんたい");
    else requestAnimationFrame(() => setFocus(kami.front, "ぜんたい", {animate: true, drift: 1.07}));
    await say(id, taleFile(`s${i}.m4a`), scene.text);
    if (!scene.ask || !alive(id)) continue;
    // 「どうなると おもう？」→ 子どもの予想 → キャラクターが受け止める（答えは この先の お話で わかる）
    const answer = await askChild(id, scene.ask.question, taleVoice(`ask${i}.m4a`));
    if (!alive(id)) return;
    if (answer) {
      predictions.push({question: scene.ask.question, answer});
      const tane = mountTane($("#kami-tane"));
      tane.dataset.state = "thinking";
      try {
        const reply = await api("/api/v1/tales/react", {
          method: "POST",
          json: {consent_id: store.data.consentId, tale_id: t.id, scene_index: i, answer,
            child_name: childName(), child_age: store.data.child.age, child_avoid: store.data.child.avoid}
        });
        if (!alive(id)) return;
        $("#kami-text").textContent = reply.reaction;
        $("#kami-text").className = "kami-text line";
        const url = await synthesize(reply.speech || reply.reaction).catch(() => null);
        if (!alive(id)) return;
        tane.dataset.state = "talking";
        await play(url);
      } catch (error) {
        if (error instanceof ApiError && (error.status === 403 || error.status === 429)) throw error;
      }
    }
    hideAsk();
    if (alive(id)) await sleep(400);
  }
  if (!alive(id)) return;

  // 山場：ここから先は、きみの お話
  const last = taleFile(`s${t.scenes.length - 1}.webp`);
  const answer = await askChild(id, t.finale.question, taleVoice("finale.m4a"));
  if (!alive(id)) return;
  hideAsk();
  let mine = null;
  if (answer) {
    $("#kami-text").textContent = `「${answer}」`;
    $("#kami-text").className = "kami-text line";
    try {
      mine = await whileWaiting(id, api("/api/v1/tales/ending", {
        method: "POST",
        json: {consent_id: store.data.consentId, tale_id: t.id, answer, predictions,
          child_name: childName(), child_age: store.data.child.age, child_avoid: store.data.child.avoid}
      }));
    } catch (error) {
      if (error instanceof ApiError && (error.status === 403 || error.status === 429)) throw error;
    }
  }
  if (!alive(id)) return;
  if (mine?.scenes?.length) {
    title(`${childName()}の おはなし`);
    await sleep(1600);
    title("");
    $("#kami-dream").classList.add("on"); // 子どもが考えた場面は、ふんわり夢の中のように
    for (const scene of mine.scenes) {
      if (!alive(id)) return;
      await pullTo(id, last, "ぜんたい");
      await say(id, scene.audio_url, scene.text);
    }
    $("#kami-dream").classList.remove("on");
  } else {
    await playOriginalEnding(id);
  }
  const buttons = [["おしまい", "go", finish]];
  if (mine?.scenes?.length) {
    buttons.unshift(["むかしの おはなしも きく", "soft", async () => {
      $("#kami-end").hidden = true;
      title(""); // 絵の真ん中の「おしまい」を片づけてから始める
      kami.runId += 1;
      const again = kami.runId;
      await playOriginalEnding(again);
      await closing(again, taleFile("e0.webp"), "", [["おしまい", "go", finish]]);
    }]);
  }
  await closing(id, mine?.scenes?.length ? last : taleFile("e0.webp"), mine?.next_prompt || "", buttons);
}

async function playOriginalEnding(id) {
  for (const [i, scene] of tale.ending.entries()) {
    if (!alive(id)) return;
    await pullTo(id, taleFile(`e${i}.webp`), "ぜんたい");
    await say(id, taleFile(`e${i}.m4a`), scene.text);
  }
}

// ---------- 寝る前（画面を伏せて、声だけ） ----------
let rest = null;

export function openRest({title: restTitle, urls}) {
  rest = {urls, playing: false};
  allowPause(false);
  restFace(false);
  $("#rest-title").textContent = restTitle || "おやすみの おはなし";
  $("#rest-msg").textContent = "▶ を おしたら、スマホを ふせて きいてね";
  show("rest");
}

// ボタンは、流れているあいだは「とめる」、止めたら「つづき」
function restFace(sounding) {
  $("#rest-play").classList.toggle("playing", sounding);
  $("#rest-play").setAttribute("aria-label", sounding ? "とめる" : "きく");
}
function restPaused(on) {
  restFace(!on);
  $("#rest-msg").textContent = on ? "ちょっと おやすみ。▶ で つづきから" : "スマホを ふせて、きいてね";
}

$("#rest-play").addEventListener("click", async () => {
  if (!rest) return;
  if (rest.playing) return setPaused(!isPaused());
  unlockAudio();
  rest.playing = true;
  allowPause(true, restPaused);
  restPaused(false);
  for (const url of rest.urls) {
    if (!rest?.playing) return;
    await play(url);
  }
  if (!rest?.playing) return;
  await play(filler("oshimai"));
  if (!rest?.playing) return;
  rest.playing = false;
  allowPause(false);
  restFace(false);
  $("#rest-msg").textContent = "おやすみなさい";
});
$("#rest-close").addEventListener("click", () => {
  if (rest) rest.playing = false;
  stopVoice();
  allowPause(false);
  goHome();
});

// ---------- 共通 ----------
async function fail(error, id) {
  if (!alive(id)) return;
  if (error instanceof ApiError && error.status === 403) return needConsentAgain();
  if (error instanceof ApiError && error.status === 429) return showEnough();
  await say(id, helpVoice("mou-ikkai"), "あれれ、ちょっと おやすみ してたみたい。もういっかい やってみよう？", "help");
  if (!alive(id)) return;
  $("#kami-end-row").replaceChildren();
  closing(id, kami.front.querySelector("img").src, "", [["おしまい", "go", finish]]);
}

function finish() {
  kami.runId += 1;
  kami.choice?.();
  kami.rec?.cancel();
  stopVoice();
  pausable(false);
  releaseMicrophone();
  title("");
  goHome();
}

$("#kami-close").addEventListener("click", finish);
$("#kami-skip").addEventListener("click", () => kami.rec?.cancel());
$("#kami-typing").addEventListener("click", () => { $("#kami-type").hidden = false; $("#kami-type-input").focus(); });
$("#kami-type-send").addEventListener("click", () => {
  const text = $("#kami-type-input").value.trim();
  if (!text || !kami.rec) return;
  $("#kami-type-input").value = "";
  $("#kami-type").hidden = true;
  kami.rec.give(text);
});
window.addEventListener("resize", () => {
  if (kami.front && !$(".kami").hidden) setFocus(kami.front, "ぜんたい");
});
