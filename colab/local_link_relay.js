// Relay between the computer that shows a Colab notebook and the notebook's runtime.
//
// The runtime cannot reach this computer and this computer cannot reach the runtime, but
// the notebook page can reach both: the runtime's file service through Colab's own
// authenticated connection, and scripts/local_link_server.py on this computer's loopback
// address. Pasted into the browser console of the notebook page, this script copies
//   - every file of the server's --serve folder into the runtime folder `vmInputs`, and
//   - every file of the runtime folder `vmOutbox` that has a `.sha256` file beside it
//     into the server's --inbox folder,
// again and again until stopped. Files are sent in pieces and checked by size (up) and by
// SHA-256 (down). Nothing leaves the two machines.
//
//   linkRelay.start({token: "<token printed by local_link_server.py>"})
//   linkRelay.status()      linkRelay.stop()
window.linkRelay = (() => {
  const st = {running: false, passes: 0, up: {}, down: {}, current: "", errors: [], lastPass: null};
  let cfg = null;
  const CH = 3 * 1024 * 1024;
  const TMP = ".part" + Math.random().toString(36).slice(2, 6);     // this relay's own temporary suffix
  // every network step has a time limit; a pass that times out is retried on the next pass
  const T = (p, ms) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), ms || 120000))]);
  const kernel = () => colab.global.notebook.kernel;
  const vm = (path, init) => T(kernel().fetch(new URL("http://localhost:8080" + path), init || {}));
  const vmJson = (path, method, obj) => vm(path, {method, body: JSON.stringify(obj),
    headers: new Headers({"content-type": "application/json"})});
  const local = (path, init) => T(fetch(cfg.local + path + (path.includes("?") ? "&" : "?") + "token=" + cfg.token, init || {}));
  const enc = encodeURIComponent;
  const b64 = (buf) => {
    const b = new Uint8Array(buf);
    let s = "";
    for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));
    return btoa(s);
  };
  async function vmList(dir) {
    const r = await vm("/api/contents/" + dir + "?content=1");
    if (r.status === 404) return null;
    const j = await T(r.json());
    return (j.content || []).filter((e) => e.type === "file").map((e) => ({name: e.name, bytes: e.size}));
  }
  async function up() {
    const files = await T((await local("/list")).json());
    let have = await vmList(cfg.vmInputs);
    if (have === null) {
      await vmJson("/api/contents/" + cfg.vmInputs, "PUT", {type: "directory"});
      have = [];
    }
    const size = Object.fromEntries(have.map((f) => [f.name, f.bytes]));
    for (const f of files) {
      if (size[f.name] === f.bytes) { st.up[f.name] = f.bytes; continue; }
      const dst = "/api/contents/" + cfg.vmInputs + "/" + enc(f.name);
      let off = 0, chunk = 1;
      while (true) {
        st.current = `up ${f.name} ${off}/${f.bytes}`;
        const r = await local(`/get?name=${enc(f.name)}&offset=${off}&length=${CH}`);
        if (!r.ok) throw new Error(`local get ${f.name} ${r.status}`);
        const buf = await T(r.arrayBuffer());
        const last = off + buf.byteLength >= f.bytes;
        const body = {type: "file", format: "base64", content: b64(buf)};
        if (!(last && chunk === 1)) body.chunk = last ? -1 : chunk;
        const pr = await vmJson(dst + TMP, "PUT", body);
        if (pr.status >= 300) throw new Error(`runtime put ${f.name} ${pr.status}`);
        off += buf.byteLength; chunk += 1;
        if (last) break;
      }
      if (f.name in size) await vm(dst, {method: "DELETE"});      // a changed file replaces the earlier copy
      const mv = await vmJson(dst + TMP, "PATCH", {path: cfg.vmInputs + "/" + f.name});
      if (mv.status >= 300) throw new Error(`runtime rename ${f.name} ${mv.status}`);
      st.up[f.name] = f.bytes;
    }
    // the list with checksums, so the notebook can verify what it received
    await vmJson("/api/contents/" + cfg.vmInputs + "/_from_local.json", "PUT",
      {type: "file", format: "text", content: JSON.stringify(files)});
  }
  async function down() {
    const files = await vmList(cfg.vmOutbox);
    if (!files) return;
    const have = Object.fromEntries((await T((await local("/inbox")).json())).map((f) => [f.name, f.bytes]));
    const names = new Set(files.map((f) => f.name));
    for (const f of files) {
      if (f.name.endsWith(".sha256") || !names.has(f.name + ".sha256")) continue;
      if (have[f.name] === f.bytes) { st.down[f.name] = f.bytes; continue; }
      const src = "/files/" + cfg.vmOutbox + "/" + enc(f.name);
      const sha = (await T((await vm(src + ".sha256")).text())).trim();
      let off = 0;
      while (true) {
        st.current = `down ${f.name} ${off}/${f.bytes}`;
        const end = Math.min(off + CH, f.bytes) - 1;
        const r = await vm(src, {headers: new Headers({Range: `bytes=${off}-${end}`})});
        if (r.status !== 206 && r.status !== 200) throw new Error(`runtime get ${f.name} ${r.status}`);
        const buf = await T(r.arrayBuffer());
        const last = off + buf.byteLength >= f.bytes;
        const pr = await local(`/put?name=${enc(f.name)}&offset=${off}` + (last ? `&last=1&sha256=${sha}` : ""),
          {method: "POST", body: buf, headers: {"content-type": "application/octet-stream"}});
        if (pr.status !== 200) throw new Error(`local put ${f.name} ${pr.status}`);
        off += buf.byteLength;
        if (last) break;
      }
      st.down[f.name] = f.bytes;
    }
  }
  async function loop() {
    while (st.running) {
      for (const [name, fn] of [["up", up], ["down", down]]) {
        try { await fn(); } catch (e) {
          st.errors.push(`${new Date().toISOString()} ${name}: ${String(e).slice(0, 200)}`);
          st.errors = st.errors.slice(-20);
        }
      }
      st.current = "";
      st.passes += 1;
      st.lastPass = new Date().toISOString();
      await new Promise((r) => setTimeout(r, (cfg.everySeconds || 30) * 1000));
    }
  }
  return {
    start(c) {
      cfg = Object.assign({local: "http://127.0.0.1:8765", vmInputs: "content/inputs", vmOutbox: "content/outbox"}, c);
      if (!st.running) { st.running = true; loop(); }
      return "relay started";
    },
    stop() { st.running = false; return "relay stops after the current pass"; },
    status() {
      return {running: st.running, passes: st.passes, lastPass: st.lastPass, current: st.current,
        up: Object.keys(st.up).length, down: Object.keys(st.down).length, downNames: Object.keys(st.down).slice(-5),
        errors: st.errors.slice(-4)};
    },
  };
})();
