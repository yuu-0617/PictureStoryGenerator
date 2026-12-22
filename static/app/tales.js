// えほんのたね — おはなしの たな（昔話・童話を、子どもと予想しながら読む）
import {$, show, unlockAudio, isBedtime, store, askMicrophoneOnce, currentScreen} from "./core.js";
import {session, goHome, showEnough, usedUp} from "./main.js";
import {playTale, openRest} from "./kami.js";

let tales = null;

async function loadTales() {
  if (tales) return tales;
  const response = await fetch("/static/tales/tales.json");
  tales = (await response.json()).tales;
  return tales;
}

export async function openShelf() {
  show("shelf");
  const grid = $("#shelf-grid");
  if (!grid.children.length) {
    const list = await loadTales().catch(() => []);
    grid.replaceChildren(...list.map((tale, i) => {
      const b = document.createElement("button");
      b.className = "book";
      b.style.animationDelay = `${i * 60}ms`;
      b.innerHTML = `<img alt="" loading="lazy"><b></b><small></small>`;
      b.querySelector("img").src = `/static/tales/${tale.id}/s0.webp`;
      b.querySelector("b").textContent = tale.title;
      b.querySelector("small").textContent = tale.origin;
      b.onclick = () => { unlockAudio(); start(tale); };
      return b;
    }));
  }
}

async function start(tale) {
  if (isBedtime(session.settings)) {
    // 寝る前は問いかけなし。用意した声だけで、むかしの おはなしを最後まで
    const base = `/static/tales/${tale.id}`;
    openRest({
      title: tale.title,
      urls: [`${base}/title.m4a`, ...tale.scenes.map((_, i) => `${base}/s${i}.m4a`), ...tale.ending.map((_, i) => `${base}/e${i}.m4a`)]
    });
    return; // AI を使わず、数えないので、今日の冊数を使い切っていても聞ける
  }
  // 子どもの予想から結末を作るので、1冊として数える（作れる数が残っていないときは開かない）
  if (session.usage && session.usage.books_remaining <= 0) return showEnough();
  if (!store.data.consentId) return showEnough("おうちの人を よんでね。<br><small>（設定で、もう一度 同意が ひつようです）</small>");
  if (usedUp()) return showEnough(); // 画面の時間。途中で断られないように
  await askMicrophoneOnce();
  if (currentScreen === "shelf") playTale(tale);
}

$("#shelf-back").addEventListener("click", goHome);
