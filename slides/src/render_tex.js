// Reads a JSON list of {tex, display} from stdin, prints a JSON list of KaTeX HTML strings.
// Any TeX error stops the build (throwOnError), so a broken equation can never reach the slides.
const katex = require("katex");
let buf = "";
process.stdin.on("data", d => (buf += d));
process.stdin.on("end", () => {
  const items = JSON.parse(buf);
  const out = items.map(({ tex, display }) =>
    katex.renderToString(tex, { displayMode: display, throwOnError: true, strict: "error", output: "html" })
  );
  process.stdout.write(JSON.stringify(out));
});
