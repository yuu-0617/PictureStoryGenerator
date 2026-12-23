// えほんのたね — 絵を見せて、キャラクターとおしゃべりする（子どもの画面）
// 流れ: 写真をえらぶ →「この えで いい？」→ 絵を見る → 質問 → ボタンを押して答える
//      → キャラクターが答えを声でくり返して受け止める（違ったら「✖ ちがうよ」）→ 最大3往復 → 紙芝居
import {
  $, api, ApiError, store, show, sleep, play, stopVoice, unlockAudio, filler, synthesize,
  holdToRecord, transcribe, releaseMicrophone, isBedtime, childName, askMicrophoneOnce, shrinkPhoto, currentScreen, helpVoice
} from "./core.js";
import {session, goHome, mountTane, showEnough, needConsentAgain, refreshUsage} from "./main.js";
import {playDrawingStory, openRest} from "./kami.js";

const MAX_TURNS = 3;
const talk = {runId: 0, file: null, imageUrl: "", analysis: null, conv: [], lastUrl: "", skip: false, rec: null, undo: null, next: null, turn: 0, night: false};
const alive = (id) => id === talk.runId && !$(".talk").hidden;

function tane() { return mountTane($("#talk-tane")); }
function setTane(state) {
  tane().dataset.state = state;
  $("#talk-dots").classList.toggle("on", state === "thinking");
}
function aiSays(text) { $("#talk-bubble").textContent = text; }
function childSays(text) { $("#child-bubble").textContent = text ? `「${text}」` : ""; }

export function startPictureTalk(file) {
  talk.file = file;
  if (talk.imageUrl) URL.revokeObjectURL(talk.imageUrl);
  talk.imageUrl = URL.createObjectURL(file);
  $("#confirm-img").src = talk.imageUrl;
  show("confirm-pic");
}

// ready: 先に作り始めておいた声（あれば待つだけ）
async function speak(id, text, speech, ready = null) {
  const turn = ++talk.turn; // 「ちがうよ」で止めたあとに、遅れて届いた声を鳴らさない
  const alive = (n) => n === talk.runId && turn === talk.turn && !$(".talk").hidden;
  aiSays(text);
  setTane("thinking");
  let url = null;
  try { url = await (ready || synthesize(speech || text)); } catch { /* 声なしでも文字で進む */ }
  if (!alive(id)) return;
  if (url) {
    talk.lastUrl = url;
    setTane("talking");
    await play(url);
  }
  if (alive(id)) setTane("idle");
}

// 子どもの答えを1つもらう。返り値: {text} / {undo:true} / null（えほんにする・中止）
async function hear(id) {
  for (;;) {
    childSays("");
    talk.rec = holdToRecord($("#talk-mic"), {
      onPress: () => setTane("listening"),
      onRelease: () => setTane("idle"),
      onTooShort: () => {
        aiSays("ボタンを おしたまま、はなしてね。");
        setTane("talking");
        play(filler("nagaku")).then(() => alive(id) && setTane("idle"));
      }
    });
    const result = await talk.rec.promise;
    talk.rec = null;
    if (!alive(id) || !result || result.skip) return null;
    if (result.undo) return {undo: true};
    if (result.micError) {
      $("#talk-type").hidden = false;
      aiSays("マイクが つかえないみたい。おうちの人が もじで いれてね。");
      play(helpVoice("yobu"));
      continue;
    }
    if (typeof result.text === "string") return {text: result.text.trim()};
    setTane("thinking");
    play(filler(`ack-${1 + Math.floor(Math.random() * 4)}`));
    const text = await transcribe(result.blob);
    if (!alive(id)) return null;
    if (text) return {text};
    aiSays("もういっかい、おしえて くれる？");
    setTane("talking");
    await play(filler("again"));
  }
}

// 聞きまちがい → ひとつ前の質問に戻って、言い直してもらう
async function sayAgain(id) {
  const {question} = talk.conv.pop();
  $("#talk-undo").hidden = true;
  childSays("");
  aiSays("ごめんね、もういっかい おしえて くれる？");
  setTane("talking");
  await play(filler("gomen"));
  if (alive(id)) {
    aiSays(question.text);
    setTane("idle");
  }
  return question;
}

async function handleError(error, id) {
  if (!alive(id)) return;
  if (error instanceof ApiError && error.status === 403) return needConsentAgain();
  if (error instanceof ApiError && error.status === 429) return showEnough();
  aiSays("あれれ、ちょっと おやすみ してたみたい。もういっかい やってみよう？");
  setTane("talking");
  await Promise.all([play(helpVoice("mou-ikkai")), sleep(2500)]);
  if (!alive(id)) return;
  closeTalk(false);
  show("confirm-pic"); // 同じ絵で「うん」を押せば、やり直せる
}

async function run(id) {
  try {
    if (!store.data.consentId) return needConsentAgain();
    aiSays("どれどれ。よーく みせてね。");
    setTane("talking");
    const looking = play(filler("look")).then(() => alive(id) && setTane("thinking"));
    const form = new FormData();
    form.append("file", await shrinkPhoto(talk.file));
    form.append("child_name", childName());
    if (store.data.child.age) form.append("child_age", String(store.data.child.age));
    form.append("child_avoid", store.data.child.avoid || "");
    form.append("consent_id", store.data.consentId);
    form.append("with_audio", "false");
    form.append("voice", store.data.voice);
    form.append("experience_mode", talk.night ? "bedtime" : "day");
    talk.analysis = await api("/api/v1/analyze-picture", {method: "POST", form});
    if (!alive(id)) return;
    let question = {text: talk.analysis.question, speech: talk.analysis.question_speech};
    // 「どれどれ」と言っているあいだに、質問の声を作り始める
    const questionVoice = synthesize(question.speech || question.text).catch(() => null);
    await looking;
    if (!alive(id)) return;
    await speak(id, question.text, question.speech, questionVoice);

    while (talk.conv.length < MAX_TURNS && alive(id) && !talk.skip) {
      $("#talk-undo").hidden = talk.conv.length === 0;
      const answer = await hear(id);
      if (!alive(id)) return;
      if (answer === null) break;
      if (answer.undo) {
        question = await sayAgain(id);
        continue;
      }
      $("#talk-undo").hidden = true;
      childSays(answer.text);
      talk.conv.push({ai: question.text, child: answer.text, question});
      setTane("thinking");
      const reply = await api("/api/v1/chat/turn", {
        method: "POST",
        json: {
          consent_id: store.data.consentId,
          analysis_id: talk.analysis.analysis_id,
          image_description: talk.analysis.image_description,
          history: talk.conv.map(({ai, child}) => ({ai, child})),
          child_name: childName(),
          child_age: store.data.child.age,
          child_likes: store.data.child.likes,
          child_avoid: store.data.child.avoid
        }
      });
      if (!alive(id)) return;
      const said = [reply.reaction, reply.next_question].filter(Boolean).join(" ");
      // 返事で「〇〇なんだね」と言い直す。ちがったら、話の途中でもすぐ押せる
      const pressed = new Promise((resolve) => {
        const cut = (undo) => () => { talk.undo = talk.next = null; talk.turn += 1; stopVoice(); resolve(undo); };
        talk.undo = cut(true);  // ちがうよ
        talk.next = cut(false); // えほんに する
      });
      $("#talk-undo").hidden = false;
      const spoken = speak(id, said, reply.speech)
        .then(() => (reply.done ? sleep(4500) : null)) // 最後の答えのあとも、少しだけ待つ
        .then(() => false);
      const undo = await Promise.race([pressed, spoken]);
      talk.undo = talk.next = null;
      if (!alive(id)) return;
      if (undo) {
        question = await sayAgain(id);
        continue;
      }
      if (reply.done) break;
      question = {text: reply.next_question, speech: ""};
    }
    if (!alive(id)) return;
    $("#talk-undo").hidden = true;
    await makeStory(id);
  } catch (error) {
    handleError(error, id);
  }
}

async function makeStory(id) {
  aiSays("よし、えほんに しちゃおう。ちょっと まっててね。");
  setTane("talking");
  const waiting = play(filler("make")).then(() => alive(id) && setTane("thinking"));
  const bedtime = talk.night;
  const conversation = talk.conv.length
    ? talk.conv.map(({ai, child}) => ({ai, child}))
    : [{ai: talk.analysis.question, child: ""}];
  const story = await api("/api/v1/story", {
    method: "POST",
    json: {
      consent_id: store.data.consentId,
      analysis_id: talk.analysis.analysis_id,
      image_description: talk.analysis.image_description,
      child_reply: conversation.map((t) => t.child).filter(Boolean).join(" / ") || "（ことばは なかったよ）",
      child_name: childName(),
      experience_mode: bedtime ? "bedtime" : "day",
      child_age: store.data.child.age,
      child_likes: store.data.child.likes,
      child_avoid: store.data.child.avoid,
      today_note: store.data.todayNote || "",
      conversation,
      focus_labels: (talk.analysis.regions || []).map((r) => r.label),
      voice: store.data.voice
    }
  });
  story.todayNote = store.data.todayNote || ""; // 結末の最後のひとことにも使う（画面を閉じたら消える）
  store.save({todayNote: ""}); // きょうのひとことは1回だけ
  await waiting;
  if (!alive(id)) return;
  closeTalk(false);
  refreshUsage();
  if (bedtime) {
    openRest({title: story.title, urls: [story.audio_url_full]});
  } else {
    playDrawingStory(story, {image: talk.imageUrl, regions: talk.analysis.regions || []});
  }
}

function closeTalk(home = true) {
  talk.runId += 1;
  talk.undo = talk.next = null;
  talk.rec?.cancel();
  stopVoice();
  releaseMicrophone(); // マイクを使っているあいだは、iPhone の音が小さくなるため
  $("#talk-type").hidden = true;
  if (home) goHome();
}

function openTalk() {
  talk.runId += 1;
  Object.assign(talk, {conv: [], skip: false, lastUrl: "", analysis: null,
    night: isBedtime(session.settings)}); // 話しているあいだに20時になっても、始めたときのまま
  $("#talk-thumb").src = talk.imageUrl;
  childSays("");
  aiSays("");
  $("#talk-undo").hidden = true;
  $("#talk-type").hidden = true;
  show("talk");
  run(talk.runId);
}

$("#pic-yes").addEventListener("click", async () => {
  unlockAudio();
  await askMicrophoneOnce();
  if (currentScreen === "confirm-pic") openTalk(); // 待つあいだに2回押されても1回だけ
});
$("#pic-no").addEventListener("click", goHome);
$("#talk-close").addEventListener("click", () => closeTalk(true));
$("#talk-skip").addEventListener("click", () => {
  talk.skip = true;
  talk.rec?.cancel();
  talk.next?.(); // 返事の途中でも、すぐ次へ
});
$("#talk-undo").addEventListener("click", () => {
  unlockAudio();
  if (talk.undo) return talk.undo(); // たねの子が話している途中や、最後の答えのあとに押された
  talk.rec?.cancel({undo: true});   // 次の答えを待っているあいだに押された → ひとつ前の質問へ
});
$("#talk-replay").addEventListener("click", () => {
  if (talk.lastUrl) { setTane("talking"); play(talk.lastUrl).then(() => setTane("idle")); }
});
$("#talk-typing").addEventListener("click", () => { $("#talk-type").hidden = false; $("#talk-type-input").focus(); });
$("#talk-type-send").addEventListener("click", () => {
  const text = $("#talk-type-input").value.trim();
  if (!text || !talk.rec) return;
  $("#talk-type-input").value = "";
  $("#talk-type").hidden = true;
  talk.rec.give(text);
});
