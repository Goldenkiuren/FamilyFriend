// Pixel title font, shared with Doppelbot and GeoWarlock: a 5x7 font drawn on canvas.

const GLYPHS = {
  A: ".###./#...#/#...#/#####/#...#/#...#/#...#",
  B: "####./#...#/#...#/####./#...#/#...#/####.",
  C: ".###./#...#/#..../#..../#..../#...#/.###.",
  D: "####./#...#/#...#/#...#/#...#/#...#/####.",
  E: "#####/#..../#..../####./#..../#..../#####",
  F: "#####/#..../#..../####./#..../#..../#....",
  G: ".###./#...#/#..../#.###/#...#/#...#/.####",
  H: "#...#/#...#/#...#/#####/#...#/#...#/#...#",
  I: ".###./..#../..#../..#../..#../..#../.###.",
  J: "..###/...#./...#./...#./...#./#..#./.##..",
  K: "#...#/#..#./#.#../##.../#.#../#..#./#...#",
  L: "#..../#..../#..../#..../#..../#..../#####",
  M: "#...#/##.##/#.#.#/#.#.#/#...#/#...#/#...#",
  N: "#...#/#...#/##..#/#.#.#/#..##/#...#/#...#",
  O: ".###./#...#/#...#/#...#/#...#/#...#/.###.",
  P: "####./#...#/#...#/####./#..../#..../#....",
  Q: ".###./#...#/#...#/#...#/#.#.#/#..#./.##.#",
  R: "####./#...#/#...#/####./#.#../#..#./#...#",
  S: ".####/#..../#..../.###./....#/....#/####.",
  T: "#####/..#../..#../..#../..#../..#../..#..",
  U: "#...#/#...#/#...#/#...#/#...#/#...#/.###.",
  V: "#...#/#...#/#...#/#...#/#...#/.#.#./..#..",
  W: "#...#/#...#/#...#/#.#.#/#.#.#/#.#.#/.#.#.",
  X: "#...#/#...#/.#.#./..#../.#.#./#...#/#...#",
  Y: "#...#/#...#/.#.#./..#../..#../..#../..#..",
  Z: "#####/....#/...#./..#../.#.../#..../#####",
  0: ".###./#...#/#..##/#.#.#/##..#/#...#/.###.",
  1: "..#../.##../..#../..#../..#../..#../.###.",
  2: ".###./#...#/....#/...#./..#../.#.../#####",
  3: "####./....#/....#/.###./....#/....#/####.",
  4: "...#./..##./.#.#./#..#./#####/...#./...#.",
  5: "#####/#..../####./....#/....#/#...#/.###.",
  6: ".###./#..../#..../####./#...#/#...#/.###.",
  7: "#####/....#/...#./..#../.#.../.#.../.#...",
  8: ".###./#...#/#...#/.###./#...#/#...#/.###.",
  9: ".###./#...#/#...#/.####/....#/....#/.###.",
  "!": "..#../..#../..#../..#../..#../...../..#..",
  "?": ".###./#...#/....#/...#./..#../...../..#..",
  ".": "...../...../...../...../...../...../..#..",
  ":": "...../..#../...../...../...../..#../.....",
  "-": "...../...../...../.###./...../...../.....",
  " ": "../../../../../../..",
};

function glyph(char) {
  const plain = char.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toUpperCase();
  return (GLYPHS[plain] || GLYPHS["?"]).split("/");
}

// Draw `text` on a canvas in the pixel font, with a hard drop shadow.
export function drawPixelText(canvas, text, { scale = 4, color = "#fff7e0", shadow = "#1b1630" } = {}) {
  const glyphs = [...text].map(glyph);
  // Letters are separated by one empty column; the shadow adds one more column at the end.
  const width = glyphs.reduce((sum, rows) => sum + rows[0].length + 1, 0);
  canvas.width = width * scale;
  canvas.height = 8 * scale;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const [fill, offset] of [[shadow, 1], [color, 0]]) {
    ctx.fillStyle = fill;
    let x = 0;
    for (const rows of glyphs) {
      rows.forEach((row, y) => {
        [...row].forEach((cell, dx) => {
          if (cell === "#") ctx.fillRect((x + dx + offset) * scale, (y + offset) * scale, scale, scale);
        });
      });
      x += rows[0].length + 1;
    }
  }
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", text);
}

// Draw `text` in the pixel font at (x, y) on an existing canvas context.
export function drawPixelTextAt(ctx, text, x, y, { scale = 1, color = "#fff7e0", shadow = "#1b1630" } = {}) {
  const glyphs = [...text].map(glyph);
  for (const [fill, offset] of [[shadow, 1], [color, 0]]) {
    ctx.fillStyle = fill;
    let left = x;
    for (const rows of glyphs) {
      rows.forEach((row, dy) => {
        [...row].forEach((cell, dx) => {
          if (cell === "#") ctx.fillRect(left + (dx + offset) * scale, y + (dy + offset) * scale, scale, scale);
        });
      });
      left += (rows[0].length + 1) * scale;
    }
  }
}

// Width in canvas pixels of `text` drawn with drawPixelTextAt.
export function pixelTextWidth(text, scale = 1) {
  return [...text].map(glyph).reduce((sum, rows) => sum + (rows[0].length + 1) * scale, 0);
}
