// Browser tests of data2g-web's page (native/web/index.html), in Chromium
// through Playwright. Each run starts its own data2g-web with a temporary
// config and free ports. Audio comes in on a named pipe that the tests write
// at real time: silence, or full-scale noise to latch CLIP. README.md says
// how to run them; they are not in CI yet.
//
// What they hold the page to is docs/ui-guidelines.md: the settings in four
// parts with visible help, the tabs and the waterfall menu from the keyboard,
// names and announcements for screen readers, reflow at 320 px and at 200%
// text, and no unsaved settings lost without a question.

"use strict";
const { test, before, after } = require("node:test");
const assert = require("node:assert/strict");
const { spawn, spawnSync, execFileSync } = require("node:child_process");
const fs = require("node:fs");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");

const ROOT = path.resolve(__dirname, "../../..");
const WEB = process.env.DATA2G_WEB || path.join(ROOT, "native/build/data2g-web");
const PASSWORD = "test-password";
const FS = 8000;  // the modem's sample rate (data2g/config.py FS)
const BLOCK = FS / 10;  // what the writer sends every 100 ms

let dir, server, url, commandPort, browser, writer, loud = false;

function freePort() {
  return new Promise((resolve, reject) => {
    const s = net.createServer();
    s.on("error", reject);
    s.listen(0, "127.0.0.1", () => { const { port } = s.address(); s.close(() => resolve(port)); });
  });
}

// Real-time audio into the pipe: zeros, or uniform noise at full scale.
function startWriter(fifo) {
  const out = fs.createWriteStream(fifo);
  const tick = setInterval(() => {
    const block = new Float32Array(BLOCK);
    if (loud) for (let i = 0; i < BLOCK; i++) block[i] = Math.random() * 2 - 1;
    out.write(Buffer.from(block.buffer));
  }, 100);
  return { stop: () => { clearInterval(tick); out.destroy(); } };
}

before(async () => {
  assert.ok(fs.existsSync(WEB), `no data2g-web at ${WEB}: build native/ first, or set DATA2G_WEB`);
  dir = fs.mkdtempSync(path.join(os.tmpdir(), "data2g-web-test-"));
  const config = path.join(dir, "data2g.conf"), fifo = path.join(dir, "in.f32");
  const set = spawnSync(WEB, ["--config", config, "--set-password"], { input: `${PASSWORD}\n${PASSWORD}\n` });
  assert.equal(set.status, 0, `--set-password failed: ${set.stderr}`);
  execFileSync("mkfifo", [fifo]);
  writer = startWriter(fifo);
  commandPort = await freePort();
  const kissPort = await freePort();
  server = spawn(WEB, ["--config", config, "--mycall", "N0WEB", "--no-rig", "--web-port", "0", "--log-dir", path.join(dir, "logs"),
                       "--command-port", String(commandPort), "--kiss-port", String(kissPort),
                       "--audio-io", `pipe:${fifo},${os.devNull}`], { stdio: ["ignore", "pipe", "pipe"] });
  url = await new Promise((resolve, reject) => {  // the port it picked, from its log
    let log = "";
    const timer = setTimeout(() => reject(new Error("data2g-web didn't start:\n" + log)), 20000);
    const read = chunk => {
      log += chunk;
      const m = log.match(/web UI on (http:\/\/[^\s/]+\/)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    };
    server.stdout.on("data", read);
    server.stderr.on("data", read);
    server.on("exit", code => reject(new Error(`data2g-web exited ${code}:\n${log}`)));
  });
  browser = await chromium.launch();
});

after(async () => {
  await browser?.close();
  server?.kill();
  writer?.stop();
  if (dir) fs.rmSync(dir, { recursive: true, force: true });
});

// A logged-in page, its console errors collected.
async function open(options = {}) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, ...options });
  page.errors = [];
  page.on("pageerror", e => page.errors.push(String(e)));
  page.on("console", m => { if (m.type() === "error") page.errors.push(m.text()); });
  await page.goto(url);
  await page.fill("#password", PASSWORD);
  await page.click("button[type=submit]");
  await page.waitForSelector("nav");
  return page;
}
const text = (page, id) => page.evaluate(i => document.getElementById(i).textContent, id);
const focused = page => page.evaluate(() => document.activeElement.id || document.activeElement.dataset.fps);

test("a wrong password is refused, with a message, and so is a retry within a second", async () => {
  const page = await browser.newPage();
  const message = m => page.waitForFunction(t => document.getElementById("msg").textContent === t, m, { timeout: 5000 });
  try {
    await page.goto(url);
    await page.fill("#password", "not it");
    await page.click("button[type=submit]");
    await message("wrong password");
    await page.fill("#password", PASSWORD);  // the right one, too soon: data2g-web holds logins a second after a miss
    await page.click("button[type=submit]");
    await message("wait a second");
    assert.equal(await page.locator("nav").count(), 0);
  } finally {
    await page.close();
    await new Promise(resolve => setTimeout(resolve, 1100));  // so the tests after this one may log in
  }
});

test("settings come in the guidelines' four parts, with visible help", async () => {
  const page = await open();
  await page.click("#tab-btn-settings");
  const parts = await page.locator(".part-title").allTextContents();
  assert.deepEqual(parts, ["Station", "Radio", "Modem", "Computer"]);
  const legends = await page.locator("#part-computer ~ .groups legend").allTextContents();
  assert.deepEqual(legends, ["Main window", "Ports", "Recording", "Log"]);
  assert.ok(!await page.isVisible("#tx_path") && !await page.isVisible("#tx_path-hint"), "the TX audio path is FM's");
  const modem = await page.locator("#part-modem ~ .groups legend").allTextContents();
  assert.deepEqual(modem, ["Session", "Decoding"]);
  for (const id of ["decoder_effort", "channel_estimator", "rate_margin", "noise_rule", "nods", "drop_fronts", "single_carrier", "tx_prebuffer_ms", "announce"]) {
    const hint = await page.getAttribute(`#${id}`, "aria-describedby");
    assert.ok(hint && (await text(page, hint)).length > 10, `${id} has visible help`);
    assert.ok(await page.isVisible(`#${hint}`), `${id}'s help shows`);
  }
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("the channel estimator saves without a restart", async () => {
  const page = await open();
  await page.click("#tab-btn-settings");
  await page.waitForFunction(() => document.getElementById("mycall").value !== "");  // loaded
  assert.equal(await page.inputValue("#channel_estimator"), "lite");
  await page.selectOption("#channel_estimator", "off");
  assert.equal(await page.textContent("#save"), "Save", "not Save and restart");
  await page.click("#save");
  await page.waitForFunction(() => document.getElementById("save").disabled);
  await page.close();
  const again = await open();
  await again.click("#tab-btn-settings");
  await again.waitForFunction(() => document.getElementById("channel_estimator").value === "off");
  assert.deepEqual(again.errors, []);
  await again.close();
});

test("rate margin saves without a restart", async () => {
  const page = await open();
  await page.click("#tab-btn-settings");
  await page.waitForFunction(() => document.getElementById("mycall").value !== "");
  assert.equal(await page.inputValue("#rate_margin"), "1");
  await page.selectOption("#rate_margin", "2");
  assert.equal(await page.textContent("#save"), "Save", "not Save and restart");
  await page.click("#save");
  await page.waitForFunction(() => document.getElementById("save").disabled);
  await page.close();
  const again = await open();
  await again.click("#tab-btn-settings");
  await again.waitForFunction(() => document.getElementById("rate_margin").value === "2");
  assert.deepEqual(again.errors, []);
  await again.close();
});

test("the tabs work from the keyboard", async () => {
  const page = await open();
  await page.focus("#tab-btn-monitor");
  await page.waitForSelector("#tab-btn-sounding:not([hidden])");
  await page.keyboard.press("ArrowRight");
  assert.equal(await focused(page), "tab-btn-sounding");
  await page.keyboard.press("ArrowRight");
  assert.equal(await focused(page), "tab-btn-settings");
  assert.equal(await page.isVisible("#tab-settings"), true);
  assert.equal(await page.getAttribute("#tab-btn-monitor", "tabindex"), "-1", "only the selected tab is in the Tab order");
  await page.keyboard.press("Home");
  assert.equal(await focused(page), "tab-btn-monitor");
  assert.equal(await page.isVisible("#tab-monitor"), true);
  await page.close();
});

test("the Sounding tab says how long, sends and cancels", async () => {
  const page = await open();
  await page.click("#tab-btn-sounding");
  const notes = new Set();
  for (const set of ["narrow", "wide", "all"]) {
    await page.selectOption("#sounding-bands", set);
    await page.waitForFunction(() => /^\d+ min \d+ s$/.test(document.getElementById("sounding-duration").textContent), null, { timeout: 5000 });
    notes.add(await text(page, "sounding-duration"));
  }
  assert.equal(notes.size, 3, "each its own duration");
  assert.equal(await page.inputValue("#sounding-repeats"), "2");
  await page.fill("#sounding-repeats", "3");
  assert.match(await text(page, "sounding-duration"), /^14 min/);
  await page.check("#sounding-unkey");
  if (process.env.SOUNDING_SHOT) await page.screenshot({ path: process.env.SOUNDING_SHOT });
  await page.click("#sounding-send");
  await page.waitForFunction(() => /^Sending: 0:0\d of 14:/.test(document.getElementById("sounding-state").textContent), null, { timeout: 10000 });
  assert.equal(await text(page, "sounding-send"), "Cancel");
  assert.equal(await text(page, "ptt"), "TX: on");
  await page.click("#sounding-send");
  await page.waitForFunction(() => document.getElementById("sounding-state").textContent === "Not sending"
                                   && document.getElementById("ptt").textContent === "TX: off", null, { timeout: 5000 });
  assert.equal(await text(page, "sounding-send"), "Send");
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("the waterfall menu works from the keyboard, and clears CLIP", async () => {
  const page = await open();
  await page.evaluate(() => localStorage.removeItem("data2g-fps"));
  await page.focus("#wf-box");
  await page.keyboard.press("Shift+F10");
  assert.equal(await page.isVisible("#fps-menu"), true, "Shift+F10 opens it");
  await page.keyboard.press("End");
  assert.equal(await focused(page), "clear-clip");
  assert.equal(await page.getAttribute("#clear-clip", "aria-disabled"), "true", "no CLIP: nothing to clear");
  await page.keyboard.press("Home");
  await page.keyboard.press("Enter");
  assert.equal(await page.isVisible("#fps-menu"), false);
  assert.equal(await focused(page), "wf-box", "focus back on the waterfall");
  assert.equal(await page.evaluate(() => localStorage.getItem("data2g-fps")), "1", "1 fps picked");
  await page.evaluate(() => localStorage.setItem("data2g-fps", "10"));

  loud = true;  // full scale: CLIP latches, and the description says so
  try {
    await page.waitForFunction(() => document.getElementById("wf-desc").textContent.includes("CLIP"), null, { timeout: 10000 });
  } finally {
    loud = false;
  }
  await page.keyboard.press("ContextMenu");
  assert.equal(await page.isVisible("#fps-menu"), true, "the menu key opens it too");
  assert.equal(await page.getAttribute("#clear-clip", "aria-disabled"), "false");
  await page.keyboard.press("End");
  await page.keyboard.press("Enter");
  assert.ok(!(await text(page, "wf-desc")).includes("CLIP"), "Clear CLIP cleared it");
  await page.keyboard.press("Shift+F10");
  await page.keyboard.press("Escape");
  assert.equal(await page.isVisible("#fps-menu"), false);
  assert.equal(await focused(page), "wf-box", "Escape: focus back on the waterfall");
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("screen readers get names, lamp states and the announcements chosen", async () => {
  const page = await open();
  await page.evaluate(() => localStorage.removeItem("data2g-announce"));
  await page.reload();
  await page.waitForSelector("nav");
  assert.equal(await page.getByRole("img", { name: "Waterfall", exact: true }).count(), 1);
  assert.equal(await page.getByRole("img", { name: "Constellation", exact: true }).count(), 1);
  assert.match(await text(page, "wf-desc"), /receive spectrum/);
  assert.equal(await text(page, "busy"), "BUSY: off");
  assert.equal(await text(page, "ptt"), "TX: off");
  await page.waitForTimeout(500);  // the first state only sets the baseline
  assert.equal(await text(page, "announcer"), "");

  const vara = net.connect(commandPort, "127.0.0.1");
  await new Promise(resolve => vara.on("connect", resolve));
  try {
    vara.write("LISTEN ON\r");
    await page.waitForFunction(() => document.getElementById("announcer").textContent === "Listening", null, { timeout: 5000 });
    await page.click("#tab-btn-settings");
    await page.selectOption("#announce", "off");
    await page.click("#tab-btn-monitor");
    assert.equal(await page.evaluate(() => localStorage.getItem("data2g-announce")), "off", "kept in this browser");
    vara.write("LISTEN OFF\r");
    await page.waitForFunction(() => document.getElementById("link").textContent === "Not listening", null, { timeout: 5000 });
    await page.waitForTimeout(300);
    assert.equal(await text(page, "announcer"), "Listening", "Off: nothing new announced");
  } finally {
    vara.destroy();
    await page.evaluate(() => localStorage.removeItem("data2g-announce"));
  }
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("the page reflows at 320 px, and at 200% text", async () => {
  for (const [width, big] of [[320, false], [390, true], [1280, true]]) {
    const page = await open({ viewport: { width, height: 800 } });
    // 200% text, as the browser's text size setting does to a page sized in rem
    if (big) await page.addStyleTag({ content: "html { font-size: 32px; }" });
    for (const tab of ["monitor", "sounding", "settings"]) {
      await page.click(`#tab-btn-${tab}`);
      await page.waitForTimeout(200);
      const [scroll, client] = await page.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
      assert.ok(scroll <= client, `${width} px${big ? " at 200% text" : ""}, ${tab}: ${scroll} px of page in ${client}`);
    }
    await page.close();
  }
});

test("unsaved settings survive a tab change, and aren't lost without a question", async () => {
  const page = await open();
  await page.click("#tab-btn-settings");
  await page.waitForFunction(() => document.getElementById("mycall").value !== "");
  await page.fill("#mycall", "N0EDIT");
  await page.click("#tab-btn-monitor");
  await page.click("#tab-btn-settings");
  assert.equal(await page.inputValue("#mycall"), "N0EDIT");

  let asked = "";
  page.once("dialog", d => { asked = d.message(); d.dismiss(); });
  await page.click("#logout");
  await page.waitForTimeout(300);
  assert.match(asked, /haven't saved/);
  assert.equal(await page.locator("nav").count(), 1, "No keeps the page");

  let leave = "";
  page.once("dialog", d => { leave = d.type(); d.dismiss(); });
  await page.reload({ timeout: 2000 }).catch(() => {});  // dismissed, so it never finishes
  assert.equal(leave, "beforeunload");
  await page.close();
});

test("the log files turn off and on again, live", async () => {
  const logs = path.join(dir, "logs"), page = await open();
  assert.equal(fs.readdirSync(logs).filter(f => /^data2g-\d{8}-\d{3}\.log$/.test(f)).length, 1, "one file since the start");
  await page.click("#tab-btn-settings");
  await page.waitForFunction(() => document.getElementById("mycall").value !== "");
  const save = async () => {
    assert.equal(await page.textContent("#save"), "Save", "no restart");
    await page.click("#save");
    await page.waitForFunction(() => document.getElementById("save").disabled);
  };
  await page.uncheck("#log_files");
  assert.ok(await page.isDisabled("#log_max_kb") && await page.isDisabled("#log_dir"));
  await save();
  assert.ok(!(await page.isChecked("#log_files")), "saved as off");
  await page.check("#log_files");
  assert.equal(await page.inputValue("#log_max_kb"), "1024", "back at the default limit");
  await page.fill("#log_max_kb", "");
  assert.ok(await page.isChecked("#log_files") && await page.isEnabled("#log_max_kb"), "clearing it to retype isn't off");
  await page.fill("#log_max_kb", "2048");
  await page.fill("#log_dir", path.join(dir, "logs2"));
  await save();
  assert.equal(fs.readdirSync(path.join(dir, "logs2")).length, 1, "a file in the new folder");
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("monitor: following other stations' sessions is off, needs monitoring, and is remembered", async () => {
  let page = await open();
  const follow = p => p.getByLabel("Follow other stations' sessions");
  await follow(page).waitFor();
  assert.equal(await follow(page).isChecked(), false);
  assert.equal(await follow(page).isDisabled(), true, "nothing to follow into while the monitor is off");
  await page.check("#monitoring");
  await follow(page).check();
  await page.waitForTimeout(500);  // the server has it, and has pushed it back
  assert.deepEqual(page.errors, []);
  await page.close();
  page = await open();
  await page.waitForFunction(() => document.getElementById("follow").checked && !document.getElementById("follow").disabled);
  await page.uncheck("#follow");
  await page.uncheck("#monitoring");
  await page.waitForFunction(() => document.getElementById("follow").disabled);
  await page.waitForTimeout(300);
  await page.close();
});

test("monitor: data sent again is labelled, and in a colour of its own", async () => {
  const page = await open();
  const got = await page.evaluate(() => {
    const pre = document.getElementById("dumps");
    pre.textContent = "";
    addDumps([{ tx: true, parts: [{ text: "head\n", resent: false }, { text: "  s, resent, 1 B:\n    a\n", resent: true }, { text: "  s, 1 B:\n    b\n", resent: false }] },
              { tx: false, parts: [{ text: "next\n", resent: false }] }]);
    const colour = s => getComputedStyle([...pre.querySelectorAll("span span")].find(x => x.textContent.includes(s))).color;
    return { text: pre.textContent, own: colour("head"), resent: colour("resent"), fresh: colour("s, 1 B"), heard: colour("next") };
  });
  assert.equal(got.text, "head\n  s, resent, 1 B:\n    a\n  s, 1 B:\n    b\nnext");
  assert.equal(got.own, "rgb(240, 160, 64)");
  assert.equal(got.fresh, got.own);
  assert.equal(got.resent, "rgb(140, 140, 140)");
  assert.notEqual(got.heard, got.resent);
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("constellation: a faded symbol's dot is dimmer than a strong one's, and still shows", async () => {
  const page = await open();
  const [strong, faded] = await page.evaluate(() => {
    plot = { mode: "test", tones: false, live: false, lost: false, points: [1, 1], symbols: [-0.5, -0.5, 0.5, -0.5], weights: [1, 0], failed: [], n_failed: 0, n_cw: 0 };
    drawCons();
    const w = cons.width, mid = w / 2, data = cx.getImageData(0, 0, w, w).data, max = [0, 0];
    for (let y = Math.ceil(mid) + 4; y < w; y++)  // the greenest pixel in each lower quadrant, off the axes
      for (let x = 0; x < w; x++)
        if (Math.abs(x - mid) > 4) max[+(x > mid)] = Math.max(max[+(x > mid)], data[4 * (y * w + x) + 1]);
    return max;
  });
  assert.ok(faded > 10 && strong > 2 * faded, `strong ${strong}, faded ${faded}`);
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("constellation: a failed codeword's symbols are amber, and counted in words", async () => {
  const page = await open();
  const [failed, decoded] = await page.evaluate(() => {
    plot = { mode: "test", tones: false, live: false, lost: false, points: [1, 1], symbols: [-0.5, -0.5, 0.5, -0.5], weights: [1, 1],
             failed: [1, 0], n_failed: 2, n_cw: 6 };
    drawCons();
    const w = cons.width, mid = w / 2, data = cx.getImageData(0, 0, w, w).data, max = [-255, -255];
    for (let y = Math.ceil(mid) + 4; y < w; y++)  // the most red over green in each lower quadrant, off the axes
      for (let x = 0; x < w; x++) {
        const i = 4 * (y * w + x);
        if (Math.abs(x - mid) > 4) max[+(x > mid)] = Math.max(max[+(x > mid)], data[i] - data[i + 1]);
      }
    return max;
  });
  assert.ok(failed > 30 && decoded <= 0, `failed ${failed}, decoded ${decoded}`);
  assert.match(await text(page, "cons-desc"), /4 of 6 codewords decoded/);
  assert.deepEqual(page.errors, []);
  await page.close();
});
