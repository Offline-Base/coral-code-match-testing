// Laptop-sized walkthrough of "Ask your data": upload a file, look at the rows, ask one question.
// Usage: node record_desktop.js <outdir> <file> <question> [sortColumn] [title]
const { chromium } = require("playwright");
const path = require("path");
const fs = require("fs");
const [OUT, FILE, QUESTION, SORTCOL, TITLE] = process.argv.slice(2);
const URL = process.env.DEMO_URL || "http://192.168.1.196:8090/?code=973680";
const W = 1280, H = 800, SCALE = 1.5;

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || process.env.HOME + "/Library/Caches/ms-playwright/chromium-1200/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    headless: true,
  });
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: SCALE });
  await ctx.addInitScript(() => { localStorage.theme = "light"; localStorage.file = "sales"; });
  const page = await ctx.newPage();
  const sleep = ms => page.waitForTimeout(ms);
  await page.goto(URL); await page.waitForSelector(".srow"); await sleep(500);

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
  // overlay for the video only: a caption pill and a pointer
  await page.evaluate(() => {
    const cap = document.createElement("div"); cap.id = "democap";
    cap.style.cssText = "position:fixed;left:50%;bottom:120px;transform:translateX(-50%);z-index:999;max-width:640px;width:max-content;background:rgba(13,13,13,.88);color:#fff;font:600 16px/22px -apple-system,system-ui,sans-serif;padding:10px 18px;border-radius:16px;text-align:center;opacity:0;transition:opacity .35s;pointer-events:none";
    const dot = document.createElement("div"); dot.id = "demodot";
    dot.style.cssText = "position:fixed;left:640px;top:900px;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;background:rgba(60,102,191,.35);border:2px solid rgba(60,102,191,.9);z-index:1000;pointer-events:none;transition:left .5s ease,top .5s ease,transform .15s";
    document.body.append(cap, dot);
  });
  const caption = async (t, ms = 0) => { await page.evaluate(t => { const c = document.getElementById("democap"); c.style.opacity = t ? 1 : 0; if (t) c.textContent = t; }, t); if (ms) await sleep(ms); };
  const click = async (loc, pause = 250) => {
    const b = await loc.boundingBox();
    await page.evaluate(([x, y]) => { const d = document.getElementById("demodot"); d.style.left = x + "px"; d.style.top = y + "px"; }, [b.x + b.width / 2, b.y + b.height / 2]);
    await sleep(550);
    await page.evaluate(() => { const d = document.getElementById("demodot"); d.style.transform = "scale(.7)"; setTimeout(() => d.style.transform = "", 160); });
    await loc.click(); await sleep(pause);
  };
  const waitAnswer = async () => {
    await page.waitForFunction(() => { const t = [...document.querySelectorAll(".turn.bot")].pop(); return t && !t.querySelector(".pulse"); }, null, { timeout: 60000 });
    await sleep(300);
  };
  const scrollBy = async (dy) => { await page.evaluate(dy => document.getElementById("scroll").scrollBy({ top: dy, behavior: "smooth" }), dy); await sleep(1000); };

  // 1. upload
  await caption(TITLE || "Ask your data, on a Coral board", 2200);
  await caption("Add a CSV or Excel file");
  await click(page.locator("#plus"), 600);
  const [chooser] = await Promise.all([page.waitForEvent("filechooser"), click(page.locator(".menu .mi", { hasText: "Add a file" }), 0)]);
  await chooser.setFiles(FILE); await sleep(300); await waitAnswer();
  await caption("It is read on the board and stays there", 2000);
  // 2. a quick look at the rows
  await caption("A quick look at the rows");
  await click(page.locator("#v-data"), 1600);
  if (SORTCOL) {
    await click(page.locator(".sortbtn", { hasText: SORTCOL }).first(), 1300);
    await click(page.locator(".sortbtn", { hasText: SORTCOL }).first(), 1500);
  }
  await click(page.locator("#v-chat"), 500);
  // 3. the question
  await caption("Now ask in plain words");
  await click(page.locator("#q"));
  await page.keyboard.type(QUESTION, { delay: 50 }); await sleep(400);
  await click(page.locator("#send"), 100);
  await waitAnswer(); await caption(""); await sleep(2000);
  await click(page.locator(".turn.bot .ran").last(), 600);
  await caption("Which reviewed script ran, on which columns", 2800);
  await caption("");
  await page.evaluate(() => { document.getElementById("demodot").style.top = "900px"; const i = [...document.querySelectorAll(".turn.bot img")].pop(); i && i.scrollIntoView({ block: "center", behavior: "smooth" }); });
  await sleep(2600);
  await caption("No model wrote code. Nothing left the board.", 3000);
  await caption(""); await sleep(500);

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
