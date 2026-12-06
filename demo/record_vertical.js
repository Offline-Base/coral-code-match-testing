// Vertical (9:16) walkthrough of "Ask your data" for short-form video: the chat in its phone layout,
// with the timer and the steps above it and the board's picture as the opening card.
// Frames are captured in real time; the speed-up happens when they are joined.
// Usage: node record_vertical.js <outdir> <file> <question> <sortColumn> <hook> [speed]
const { chromium } = require(process.env.PLAYWRIGHT || "playwright");
const path = require("path");
const fs = require("fs");
const [OUT, FILE, QUESTION, SORTCOL, TITLE, SPEED = "1.5"] = process.argv.slice(2);
const APP = process.env.DEMO_URL || "http://192.168.1.196:8090/?code=973680";
const W = 540, H = 960, SCALE = 2;  // 1080x1920 frames

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || process.env.HOME + "/Library/Caches/ms-playwright/chromium-1200/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    headless: true,
  });
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: SCALE });
  await ctx.addInitScript(() => { try { localStorage.theme = "light"; localStorage.file = "sales"; } catch {} });
  const page = await ctx.newPage();
  const sleep = ms => page.waitForTimeout(ms);
  const stageUrl = "file://" + path.join(__dirname, "stage_vertical.html") + `?speed=${SPEED}&hook=${encodeURIComponent(TITLE)}&app=${encodeURIComponent(APP)}`;
  await page.goto(stageUrl);
  let app = null;
  for (let i = 0; i < 100 && !app; i++) { app = page.frames().find(f => f.url().startsWith(APP.split("?")[0])); if (!app) await sleep(100); }
  await app.waitForSelector(".srow"); await sleep(600);

  fs.mkdirSync(OUT, { recursive: true });
  const cdp = await ctx.newCDPSession(page); const times = []; let n = 0, recording = true;
  const loop = (async () => {
    while (recording) {
      const t = Date.now();
      try {
        const f = await cdp.send("Page.captureScreenshot", { format: "jpeg", quality: 88, clip: { x: 0, y: 0, width: W, height: H, scale: SCALE } });
        n += 1; fs.writeFileSync(path.join(OUT, `${String(n).padStart(5, "0")}.jpg`), Buffer.from(f.data, "base64")); times.push(t / 1000);
      } catch {}
      const wait = 33 - (Date.now() - t); if (wait > 0) await new Promise(r => setTimeout(r, wait));
    }
  })();
  const stage = (fn, ...a) => page.evaluate(([fn, a]) => window.stage[fn](...a), [fn, a]);
  const click = async (loc, pause = 250, before = null) => {
    await loc.scrollIntoViewIfNeeded();
    const b = await loc.boundingBox();
    await stage("point", b.x + b.width / 2, b.y + b.height / 2); await sleep(500);
    await stage("press"); if (before) await before(); await loc.click(); await sleep(pause);
  };
  const answered = () => app.waitForFunction(() => { const t = [...document.querySelectorAll(".turn.bot")].pop(); return t && !t.querySelector(".pulse"); }, null, { timeout: 60000, polling: 16 });
  const waitAnswer = async () => { await answered(); await sleep(300); };

  await sleep(2400); await stage("intro", false); await sleep(600);
  // 1. upload
  await stage("step", 1); await stage("note", "");
  await click(app.locator("#plus"), 600);
  const [chooser] = await Promise.all([page.waitForEvent("filechooser"), click(app.locator(".menu .mi", { hasText: "Add a file" }), 0)]);
  await stage("timerStart", "Reading the file"); await chooser.setFiles(FILE); await answered();
  const rc = await app.evaluate(() => ([...document.querySelectorAll(".turn.bot")].pop().textContent.match(/([\d,]+) rows and (\d+) columns/) || []).slice(1));
  await stage("timerStop", "File ready", [["rows", rc[0] || "?"], ["columns", rc[1] || "?"]]);
  await sleep(300);
  await stage("note", "Read on the board. It stays there."); await sleep(1800);
  // 2. the rows
  await stage("step", 2); await stage("note", "");
  await click(app.locator("#v-data"), 0);
  // wait until the rows of the new file, with the column to sort, are on screen
  await app.waitForFunction(c => [...document.querySelectorAll(".sortbtn")].some(b => b.textContent.startsWith(c) && b.getBoundingClientRect().width > 0), SORTCOL, { timeout: 30000 });
  await sleep(1300);
  await stage("note", "Sort or search any column");
  await click(app.locator(".sortbtn", { hasText: SORTCOL }).first(), 900);
  await click(app.locator(".sortbtn", { hasText: SORTCOL }).first(), 1400);
  await click(app.locator("#v-chat"), 400);
  // 3. the question
  await stage("step", 3); await stage("note", "");
  await click(app.locator("#q"));
  await page.keyboard.type(QUESTION, { delay: 45 }); await sleep(350);
  await click(app.locator("#send"), 0, () => stage("timerStart", "Answering on the board"));
  await answered();
  // the board's own split, from the answer's details line ("read the question in 398 ms · matched in 256 ms · ran in 828 ms")
  const det = await app.evaluate(() => [...document.querySelectorAll(".turn.bot .details")].pop().textContent);
  const ms = re => { const m = det.match(re); return m ? (m[2] === "s" ? parseFloat(m[1]) * 1000 : parseFloat(m[1])) : NaN; };
  await stage("timerStop", "Question to answer", [["read question", ms(/read the question in ([\d.]+) (ms|s)/)],
    ["match", ms(/matched in ([\d.]+) (ms|s)/)], ["run", ms(/ran in ([\d.]+) (ms|s)/)]]);
  await sleep(2200);
  await click(app.locator(".turn.bot .ran").last(), 300);
  await stage("note", "One of 40 reviewed scripts ran"); await sleep(2600);
  await stage("point", 270, 1100);
  await app.evaluate(() => { const i = [...document.querySelectorAll(".turn.bot img")].pop(); i && i.scrollIntoView({ block: "center", behavior: "smooth" }); });
  await stage("note", "No model wrote code. Nothing left the board."); await sleep(3400);

  recording = false; await loop;
  let list = "";
  for (let i = 0; i < times.length; i++) {
    const d = i + 1 < times.length ? Math.max(0.001, times[i + 1] - times[i]) : 0.6;
    list += `file '${String(i + 1).padStart(5, "0")}.jpg'\nduration ${d.toFixed(4)}\n`;
  }
  list += `file '${String(times.length).padStart(5, "0")}.jpg'\n`;
  fs.writeFileSync(path.join(OUT, "frames.txt"), list);
  await page.close(); await ctx.close(); await browser.close();
  console.log(times.length, "frames", (times[times.length - 1] - times[0]).toFixed(1), "s");
})().catch(e => { console.error(e); process.exit(1); });
