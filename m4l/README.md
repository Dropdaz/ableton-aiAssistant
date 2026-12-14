# MusicAI inside Live (Max for Live, optional)

A small device to type prompts without leaving Live. It only talks to the
local MusicAI server, which does the work and reaches Live through the
MusicAI Remote Script. Everything still lands on **new** tracks, clips and
scenes.

Status: the bridge script (`musicai_bridge.js`) has been run against the real
server, with a stand-in for Max's `max-api` module, and generated a song.
The patch (`MusicAI.maxpat`) is hand-written JSON and has **not** been opened
in Max yet.

## Build the device (once)

1. Start the server: `python musicai.py serve` (keep it running).
2. In Live, drag **Max MIDI Effect** (Browser → Max for Live) onto any MIDI
   track and click its *Edit* button. The Max editor opens.
3. In Max, use *File → Open* to open `m4l/MusicAI.maxpat`. Select all (Ctrl+A),
   copy, switch to the device's editor window and paste. Keep the default
   `midiin` → `midiout` objects so MIDI still passes through.
4. Save the device (Ctrl+S), for example as `MusicAI.amxd` in your User Library.
   Then copy `musicai_bridge.js` into the same folder.
   Or use *Freeze Device*, which embeds the script in the device.
5. Close the editor. The device shows a text box, a few example buttons, an
   answer line and a busy light.

## Use

- Type a prompt in the box and press Return. Examples:
  - `canción hipnótica en Fa menor`
  - `industrial track in E, 140 bpm`
  - `vary` (works on the clip selected in Session View)
  - `bass in A`
  - `fill`
  - `analyze`
- **health** checks that the server is running.
- A message `preview 1` sent to the `node.script` object makes it write files
  only (nothing is sent to Live). `preview 0` turns sending back on.
- A message `host http://127.0.0.1:8765` changes the server address.

If the answer line says the server is not reachable, start it with
`python musicai.py serve`.

## Without Max for Live

The same prompts work from the web page (`python musicai.py serve`, then open
http://127.0.0.1:8765). They also work from a terminal:

    python musicai.py say "canción hipnótica en Fa menor"
