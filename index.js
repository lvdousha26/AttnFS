const samples = [
  [
    {
      "total_tokens": 1370815,
      "rebuilt_tokens": 44393,
      "mean_read_ttft_ms": 278.65,
      "correct": 18,
      "intact_old_lines": 21,
      "reachable_old_lines": 43
    },
    {
      "total_tokens": 1997983,
      "rebuilt_tokens": 558917,
      "mean_read_ttft_ms": 492.223,
      "correct": 17,
      "intact_old_lines": 43,
      "reachable_old_lines": 43
    }
  ],
  [
    {
      "total_tokens": 1373850,
      "rebuilt_tokens": 43528,
      "mean_read_ttft_ms": 299.187,
      "correct": 15,
      "intact_old_lines": 29,
      "reachable_old_lines": 39
    },
    {
      "total_tokens": 2068923,
      "rebuilt_tokens": 632481,
      "mean_read_ttft_ms": 541.068,
      "correct": 16,
      "intact_old_lines": 39,
      "reachable_old_lines": 39
    }
  ],
  [
    {
      "total_tokens": 1376183,
      "rebuilt_tokens": 43125,
      "mean_read_ttft_ms": 280.879,
      "correct": 15,
      "intact_old_lines": 22,
      "reachable_old_lines": 30
    },
    {
      "total_tokens": 1978233,
      "rebuilt_tokens": 542913,
      "mean_read_ttft_ms": 491.794,
      "correct": 15,
      "intact_old_lines": 30,
      "reachable_old_lines": 30
    }
  ]
];

const number = value => value.toLocaleString("en-US");
const pages = document.querySelectorAll(".source button");
const trial = document.querySelector("#trial");
const message = document.querySelector(".comparison");

function showEdit(position) {
  const label = pages[position].textContent;
  const cost = (pages.length - position - 1) * 1024 + 256;
  const difference = 4352 - cost;
  pages.forEach((button, index) => {
    button.setAttribute("aria-pressed", String(index === position));
  });
  trial.querySelectorAll(".strip span").forEach((page, index) => {
    page.classList.toggle("redo", index > position);
    page.classList.toggle("stub", index === position);
  });
  trial.querySelector("strong").textContent = "Edit " + label;
  trial.querySelector("b").textContent = number(cost);
  if (difference === 0) {
    message.textContent = "Both edits start at B and rebuild 4,352 tokens.";
    return;
  }
  const count = document.createElement("strong");
  count.textContent = number(Math.abs(difference));
  message.replaceChildren("Editing " + label + " instead of B " +
    (difference > 0 ? "saves " : "adds "), count, " tokens of recomputation.");
}
pages.forEach((button, index) => button.addEventListener("click", () => showEdit(index)));

const bars = document.querySelectorAll(".bar");
const metrics = document.querySelectorAll(".chart tbody tr");
function showSample(index) {
  const pair = samples[index];
  const baseline = pair[1].total_tokens;
  pair.forEach((data, column) => {
    bars[column].querySelector("i").style.width = 100 * data.total_tokens / baseline + "%";
    bars[column].querySelector("strong").textContent = number(data.total_tokens);
    const values = [
      number(data.rebuilt_tokens),
      Math.round(data.mean_read_ttft_ms) + " ms",
      data.correct + " / 40",
      data.intact_old_lines + " / " + data.reachable_old_lines
    ];
    metrics.forEach((row, i) => { row.cells[column + 1].textContent = values[i]; });
  });
  const saving = 100 * (1 - pair[0].total_tokens / baseline);
  document.querySelector(".delta").textContent = saving.toFixed(2) + "% fewer tokens";
}
document.querySelectorAll("input[name=sample]").forEach(input => {
  input.addEventListener("change", () => showSample(input.value));
  if (input.checked) showSample(input.value);
});
