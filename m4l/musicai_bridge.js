// MusicAI bridge for Max for Live (Node for Max, [node.script musicai_bridge.js @autostart 1]).
//
// Sends what you type to the local MusicAI server (python musicai.py serve) and prints the answer.
// The server does the work and talks to Live through the MusicAI Remote Script, so this device
// needs no access to the Live API itself.
//
// Messages into the [node.script] object:
//   prompt <words...>     any text prompt: "canción hipnótica en Fa menor", "vary", "bass in A" ...
//   preview 0|1           send to Live (0) or only write files (1); default 0
//   host <url>            server address, default http://127.0.0.1:8765
//   health                check that the server is running
// Output (left outlet): "text <line>" for each line of the answer, "busy 1" / "busy 0" around a request
// (split them with [route text busy]).

const Max = require("max-api");
const http = require("http");

let host = "http://127.0.0.1:8765";
let filesOnly = false;

function request(method, path, body) {
  return new Promise((resolve, reject) => {
    const url = new URL(path, host);
    const data = body ? Buffer.from(JSON.stringify(body), "utf8") : null;
    const req = http.request(url, {
      method,
      headers: data ? { "Content-Type": "application/json", "Content-Length": data.length } : {},
      timeout: 15 * 60 * 1000, // the model can take several minutes on CPU
    }, (res) => {
      const chunks = [];
      res.on("data", (c) => chunks.push(c));
      res.on("end", () => {
        try {
          resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
        } catch (e) {
          reject(new Error("bad answer from the server"));
        }
      });
    });
    req.on("timeout", () => req.destroy(new Error("timed out")));
    req.on("error", reject);
    if (data) req.write(data);
    req.end();
  });
}

function say(text) {
  for (const line of String(text).split("\n").slice(0, 40)) {
    Max.outlet("text", line);
  }
}

Max.addHandler("host", (url) => { host = String(url); say("server: " + host); });
Max.addHandler("preview", (v) => { filesOnly = Number(v) !== 0; say(filesOnly ? "files only" : "sending to Live"); });

Max.addHandler("health", async () => {
  try {
    const j = await request("GET", "/health");
    say(j.ok ? "MusicAI server ready (" + j.styles.join(", ") + ")" : "server error");
  } catch (e) {
    say("MusicAI server not reachable at " + host + ": run  python musicai.py serve");
  }
});

Max.addHandler("prompt", async (...words) => {
  const text = words.join(" ").trim();
  if (!text) return say("type something first");
  Max.outlet("busy", 1);
  say("working: " + text);
  try {
    const j = await request("POST", "/prompt", { text, ableton: !filesOnly });
    if (!j.ok) {
      say("error: " + j.error);
    } else {
      const r = j.result.result || j.result;
      if (r.ableton_error) say("not sent to Live: " + r.ableton_error);
      say(r.text || (r.script ? "done: " + r.script : JSON.stringify(r).slice(0, 400)));
    }
  } catch (e) {
    say("MusicAI server not reachable at " + host + " (" + e.message + "): run  python musicai.py serve");
  } finally {
    Max.outlet("busy", 0);
  }
});

say("MusicAI bridge loaded");
