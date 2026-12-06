// Records a phone-sized walkthrough of "Ask your data" on the live board.
// Usage: DEMO_URL="http://<host>:8090/?code=<code>" node record.js <framesdir>   (needs the playwright package)
// Then: ffmpeg -f concat -safe 0 -i <framesdir>/frames.txt -fps_mode cfr -r 30 -c:v libx264 -crf 22 -pix_fmt yuv420p -movflags +faststart demo.mp4
const { chromium } = require("playwright");
const path = require("path");
const fs = require("fs");
const OUT = process.argv[2];
const URL = process.env.DEMO_URL; // e.g. http://<Mac Wi-Fi address>:8090/?code=<code>
const XLSX = path.join(__dirname, "maize_market_prices.xlsx");
const W = 390, H = 844;

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || undefined,
    headless: true,
  });
  const ctx = await browser.newContext({
    viewport: { width: W, height: H }, deviceScaleFactor: 2, isMobile: true, hasTouch: true,
  });
  await ctx.addInitScript(() => { localStorage.theme = "light"; localStorage.file = "sales"; });
  const page = await ctx.newPage();
  const sleep = ms => page.waitForTimeout(ms);

  await page.goto(URL); await page.waitForSelector(".srow"); await sleep(400);
  fs.mkdirSync(OUT, { recursive: true });
  const cdp = await ctx.newCDPSession(page); const times = []; let n = 0, recording = true;
  // capture loop: 2x frames about 30 times a second, each stamped with its time
  const loop = (async () => {
    while (recording) {
      const t = Date.now();
      try {
        const f = await cdp.send("Page.captureScreenshot", { format: "jpeg", quality: 90, clip: { x: 0, y: 0, width: W, height: H, scale: 2 } });
        n += 1; fs.writeFileSync(path.join(OUT, `${String(n).padStart(5, "0")}.jpg`), Buffer.from(f.data, "base64")); times.push(t / 1000);
      } catch {}
      const wait = 33 - (Date.now() - t); if (wait > 0) await new Promise(r => setTimeout(r, wait));
    }
  })();
  // overlay: caption pill and a finger dot (video only; not part of the app)
  await page.evaluate(() => {
    const cap = document.createElement("div"); cap.id = "democap";
    cap.style.cssText = "position:fixed;left:50%;top:60px;transform:translateX(-50%);z-index:999;max-width:350px;width:max-content;background:rgba(13,13,13,.88);color:#fff;font:600 14px/20px -apple-system,system-ui,sans-serif;padding:9px 14px;border-radius:14px;text-align:center;opacity:0;transition:opacity .35s;pointer-events:none";
    const dot = document.createElement("div"); dot.id = "demodot";
    dot.style.cssText = "position:fixed;left:195px;top:900px;width:30px;height:30px;margin:-15px 0 0 -15px;border-radius:50%;background:rgba(60,102,191,.35);border:2px solid rgba(60,102,191,.85);z-index:1000;pointer-events:none;transition:left .45s ease,top .45s ease,transform .15s";
    document.body.append(cap, dot);
  });
  const caption = async (t, ms = 0) => { await page.evaluate(t => { const c = document.getElementById("democap"); c.style.opacity = t ? 1 : 0; if (t) c.textContent = t; }, t); if (ms) await sleep(ms); };
  const tap = async (loc, pause = 250) => {
    const b = await loc.boundingBox();
    const x = b.x + b.width / 2, y = b.y + b.height / 2;
    await page.evaluate(([x, y]) => { const d = document.getElementById("demodot"); d.style.left = x + "px"; d.style.top = y + "px"; }, [x, y]);
    await sleep(500);
    await page.evaluate(() => { const d = document.getElementById("demodot"); d.style.transform = "scale(.7)"; setTimeout(() => d.style.transform = "", 160); });
    await loc.click(); await sleep(pause);
  };
  const type = async (text) => { await page.keyboard.type(text, { delay: 55 }); await sleep(300); };
  const waitAnswer = async () => {
    await page.waitForFunction(() => { const t = [...document.querySelectorAll(".turn.bot")].pop(); return t && !t.querySelector(".pulse"); }, null, { timeout: 30000 });
    await sleep(300);
  };
  const scrollTo = async (sel, block = "start") => { await page.evaluate(([s, b]) => { const n = [...document.querySelectorAll(s)].pop(); n && n.scrollIntoView({ block: b, behavior: "smooth" }); }, [sel, block]); await sleep(900); };
  const scrollBy = async (dy) => { await page.evaluate(dy => document.getElementById("scroll").scrollBy({ top: dy, behavior: "smooth" }), dy); await sleep(1000); };
  const ask = async (q) => { await tap(page.locator("#q")); await type(q); await tap(page.locator("#send"), 100); await waitAnswer(); };

  // 1. intro
  await caption("Ask questions about a spreadsheet. A Coral board answers, offline.", 3200);
  // 2. English question
  await caption("Type a question in plain words");
  await ask("Total revenue by region");
  await caption("It picks one of 40 reviewed scripts and runs it on the board", 1400);
  await scrollBy(260); await sleep(1400);
  await tap(page.locator(".turn.bot .ran").last(), 900);
  await caption("Tap the first line to see which script ran, on which columns", 2600);
  // 3. Swahili
  await caption("Any of six languages. Here, Swahili:");
  await ask("Mauzo jumla kwa kila mkoa");
  await scrollTo(".turn.user"); await caption("Same answer: total revenue by region", 2400);
  // 4. Spanish on another file
  await caption("Switch files from the picker");
  await tap(page.locator("#pick"), 700);
  await tap(page.locator(".menu .mi", { hasText: "farm" }), 500);
  await caption("Spanish: does fertilizer raise the yield?");
  await ask("¿El fertilizante aumenta el rendimiento?");
  await scrollTo(".turn.user"); await sleep(1200); await scrollBy(300);
  await caption("A regression, with its chart", 2200);
  // 5. best guess
  await caption("When it is not sure, it says so");
  await tap(page.locator("#pick"), 700);
  await tap(page.locator(".menu .mi", { hasText: "school" }), 500);
  await ask("Average maths score per school");
  await scrollTo(".turn.user"); await sleep(1600);
  await caption("One tap runs the other choice", 1200);
  await tap(page.locator(".turn.bot").last().locator(".chip", { hasText: "Average by group" }), 300);
  await waitAnswer(); await scrollTo(".turn.bot .ran"); await sleep(2400);
  // 6. upload an Excel file
  await caption("Add your own CSV or Excel file. It stays on the board.");
  await tap(page.locator("#plus"), 600);
  const [chooser] = await Promise.all([page.waitForEvent("filechooser"), tap(page.locator(".menu .mi", { hasText: "Add a file" }), 0)]);
  await chooser.setFiles(XLSX); await sleep(400); await waitAnswer(); await sleep(1600);
  await caption("Then ask about it");
  await ask("Average price per market");
  await scrollTo(".turn.user"); await sleep(1000); await scrollBy(320); await sleep(1600);
  // 7. raw data
  await caption("Look at the raw rows: search and sort");
  await tap(page.locator("#v-data"), 900);
  await tap(page.locator("#vsearch")); await type("Garissa"); await sleep(1200);
  await tap(page.locator(".sortbtn", { hasText: "price_ksh_per_kg" }), 1000);
  await tap(page.locator(".sortbtn", { hasText: "price_ksh_per_kg" }), 1600);
  // 8. dark mode, back to chat
  await caption("Light or dark, from the menu");
  await tap(page.locator("#v-chat"), 500);
  await tap(page.locator("#m-menu"), 700);
  await tap(page.locator(".ditem", { hasText: "Light or dark" }), 700);
  await page.evaluate(() => closeDrawer()); await sleep(900);
  await caption("Runs on a Coralboard SL. Nothing leaves the board.", 3500);
  await caption(""); await sleep(500);

  recording = false; await loop;
  // concat list: each frame shown until the next one arrived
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
