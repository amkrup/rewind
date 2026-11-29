// Per-character classes for a block of markdown: "md" hides a marker, "h b i c pre" style the rest, "tex" is unfinished math.
// Code and math go first and shield their insides from the other rules.
// ponytail: headings, bold, italic, code, fences and math only. Lists and tables stay as their (readable) source.
const MATH = /\\\(([\s\S]+?)\\\)|\\\[([\s\S]+?)\\\]|\$\$([\s\S]+?)\$\$/g
export function paint(src) {
  const cls = Array(src.length).fill("")
  const shield = Array(src.length).fill(false)
  const mark = (a, b, c) => {
    for (let k = a; k < b; k++) cls[k] += " " + c
  }
  const free = (k) => !shield[k] && !cls[k].includes("md")
  const maths = []
  let fence = false
  let pos = 0
  for (const line of src.split("\n")) {
    const end = pos + line.length
    if (/^\s*```/.test(line)) mark(pos, end, "md"), shield.fill(true, pos, end), (fence = !fence)
    else if (fence) mark(pos, end, "pre"), shield.fill(true, pos, end)
    else if (/^#{1,6} /.test(line)) {
      const marker = line.indexOf(" ") + 1
      mark(pos, pos + marker, "md"), mark(pos + marker, end, "h")
    }
    pos = end + 1
  }
  for (const m of src.matchAll(MATH)) {
    if (!free(m.index)) continue
    const end = m.index + m[0].length
    const display = m[1] === undefined
    maths.push({ start: m.index, end, tex: m[1] ?? m[2] ?? m[3], display })
    mark(m.index, end, "md"), shield.fill(true, m.index, end)
    if (display && src[m.index - 1] === "\n") mark(m.index - 1, m.index, "md") // a display equation is its own line already
    if (display && src[end] === "\n") mark(end, end + 1, "md")
  }
  const unclosed = [...src.matchAll(/\\\(|\\\[|\$\$/g)].find((m) => free(m.index))
  if (unclosed) mark(unclosed.index, src.length, "tex"), shield.fill(true, unclosed.index)
  for (const m of src.matchAll(/`([^`\n]+)`/g)) {
    if (!free(m.index)) continue
    const end = m.index + m[0].length
    mark(m.index, m.index + 1, "md"), mark(m.index + 1, end - 1, "c"), mark(end - 1, end, "md"), shield.fill(true, m.index, end)
  }
  for (const m of src.matchAll(/\*\*(?=\S)([^\n]+?)\*\*|\*\*(?=\S)[^*\n]*$/g)) {
    if (!free(m.index)) continue
    const closed = m[1] !== undefined
    const end = m.index + m[0].length
    mark(m.index, m.index + 2, "md"), mark(m.index + 2, closed ? end - 2 : end, "b")
    if (closed) mark(end - 2, end, "md")
  }
  for (const m of src.matchAll(/(?<![*\\\w])\*(?=[^\s*])([^*\n]+?)\*(?![*\w])/g)) {
    if (!free(m.index)) continue
    const end = m.index + m[0].length
    mark(m.index, m.index + 1, "md"), mark(m.index + 1, end - 1, "i"), mark(end - 1, end, "md")
  }
  return { cls, maths, open: fence || !!unclosed }
}

// Check: node markdown.js
if (globalThis.process?.argv?.[1]?.endsWith("markdown.js")) {
  const assert = (await import("node:assert")).strict
  const classes = (src) => paint(src).cls.map((c) => c.trim())
  const shown = (src) => [...src].filter((_, k) => !classes(src)[k].includes("md")).join("")

  assert.equal(shown("## Causes\nMost **often** it is *liver* disease."), "Causes\nMost often it is liver disease.")
  assert.equal(classes("## Causes")[3], "h")
  assert.equal(classes("a **bold** b")[4], "b")
  assert.equal(classes("a *it* b")[3], "i")
  assert.equal(classes("**still writ")[5], "b", "an unclosed ** stays bold while it streams")
  assert.equal(shown("use `x*y*z` here"), "use x*y*z here", "no italics inside code")
  assert.equal(shown("* item one\n* item two"), "* item one\n* item two", "list bullets are not italics")

  const tex = String.raw // keeps LaTeX backslashes literal
  const m = paint(tex`so \(a^2 + b^2\) holds`)
  assert.deepEqual(m.maths.map(({ tex, display }) => [tex, display]), [["a^2 + b^2", false]])
  assert.equal(paint(tex`\[` + "\nx = " + tex`\frac{1}{2}` + "\n" + tex`\]`).maths[0].display, true)
  assert.equal(paint("$$ E = mc^2 $$").maths[0].tex, " E = mc^2 ")
  assert.equal(shown("so\n$$x$$\nthen"), "sothen", "the line breaks around a display equation hide")
  assert.equal(shown(tex`\(a*b*c\)`), "", "math hides its source; no italics inside")
  assert.equal(paint(tex`so \(a^2 +`).open, true, "unfinished math keeps the block open")
  assert.equal(classes(tex`so \(a^2 +`)[5], "tex")
  assert.equal(paint("```py\nx = 1\n").open, true, "unfinished fence keeps the block open")
  assert.equal(shown("```py\nx = *1*\n```"), "\nx = *1*\n", "fences hide, code is untouched")
  console.log("markdown ok")
}
