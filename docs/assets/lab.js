const patchGrid = document.getElementById("patches");
const spacing = document.getElementById("spacing");
const tiles = [];
for (let y = 0; y < 8; y++) {
  for (let x = 0; x < 8; x++) {
    const tile = document.createElement("i");
    tile.style.left = `${100 * x / 8}%`;
    tile.style.top = `${100 * y / 8}%`;
    tile.style.backgroundPosition = `${100 * x / 7}% ${100 * y / 7}%`;
    patchGrid.append(tile);
    tiles.push({tile, x, y});
  }
}
function spread() {
  const fraction = spacing.valueAsNumber / 100;
  for (const {tile, x, y} of tiles) {
    const lift = (Math.sin(x * 1.7 + y * 2.2) + 1) * fraction * 9;
    tile.style.transform = `translate3d(${(x - 3.5) * fraction * 32}%, ${(y - 3.5) * fraction * 32}%, ${lift}px)`;
  }
}
spacing.addEventListener("input", spread);
spread();

const mode = document.getElementById("mode");
const query = document.getElementById("query");
const matrix = document.getElementById("matrix");
const explain = document.getElementById("explain");
// [short label, full label, block, visual, generation expert]
const understand = [
  ["文", "提示文本", 0, false, false], ["图₁", "干净图块一", 1, true, false],
  ["图₂", "干净图块二", 1, true, false], ["问", "问题", 2, false, false],
  ["答", "回答", 3, false, false]
];
const generate = [
  ["提", "描述开头", 0, false, false], ["示", "描述结尾", 0, false, false],
  ["噪₁", "含噪图块一", 1, true, true], ["噪₂", "含噪图块二", 1, true, true]
];
function tokens() {
  const samples = mode.value === "pack" ? [understand, generate] : [mode.value === "i2t" ? understand : generate];
  return samples.flatMap((sample, id) => sample.map(([short, label, block, visual, gen]) => ({short, label, block, visual, gen, id})));
}
function canSee(row, col, i, j) {
  return row.id === col.id && (col.block < row.block || (col.block === row.block && (row.visual || j <= i)));
}
function render() {
  const seq = tokens();
  const selected = Number(query.value);
  const current = seq[selected];
  const table = document.createElement("table");
  table.setAttribute("aria-label", "注意力可见性矩阵");
  const header = table.createTHead().insertRow();
  for (const s of [{short:"键", label:"查询与键"}, ...seq]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = s.short;
    th.title = s.label;
    header.append(th);
  }
  const body = table.createTBody();
  seq.forEach((token, i) => {
    const tr = body.insertRow();
    tr.classList.toggle("chosen", i === selected);
    const th = document.createElement("th");
    th.scope = "row";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("aria-label", `选择查询 ${token.label}`);
    btn.setAttribute("aria-pressed", String(i === selected));
    btn.textContent = token.short;
    btn.onclick = () => {
      query.value = String(i);
      render();
      matrix.querySelector("button[aria-pressed=true]").focus();
    };
    th.append(btn);
    tr.append(th);
    seq.forEach((key, j) => {
      const visible = canSee(token, key, i, j);
      const td = tr.insertCell();
      td.classList.toggle("visible", visible);
      td.textContent = visible ? "·" : "";
      td.setAttribute("aria-label", `${key.label}${visible ? "可见" : "遮蔽"}`);
    });
  });
  matrix.replaceChildren(table);
  const visible = seq.filter((key, j) => canSee(current, key, selected, j)).map(t => t.label);
  explain.textContent = `“${current.label}”走${current.gen ? "生成" : "理解"}专家，属于样本 ${current.id + 1}。它可以读取${visible.join("、")}。`;
}
function changeMode() {
  const seq = tokens();
  query.replaceChildren(...seq.map((t, i) => new Option(`样本 ${t.id + 1} · ${t.label}`, String(i))));
  query.value = String(mode.value === "i2t" ? 1 : seq.length - 2);
  render();
}
mode.addEventListener("change", changeMode);
query.addEventListener("change", render);
changeMode();
document.getElementById("copy").addEventListener("click", async () => {
  const code = document.getElementById("quick");
  try {
    await navigator.clipboard.writeText(code.textContent);
    document.getElementById("copy-result").textContent = "已复制";
  } catch {
    const selection = getSelection();
    const range = document.createRange();
    range.selectNodeContents(code);
    selection.removeAllRanges();
    selection.addRange(range);
    document.getElementById("copy-result").textContent = "命令已选中，可手动复制";
  }
});
