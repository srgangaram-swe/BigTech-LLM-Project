const canvas = document.querySelector("#matrix");
const ctx = canvas.getContext("2d");
const messages = document.querySelector("#messages");
const form = document.querySelector("#chat-form");
const input = document.querySelector("#message");
const status = document.querySelector("#status");
const history = [];

function resizeMatrix() {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.floor(window.innerWidth * ratio);
  canvas.height = Math.floor(window.innerHeight * ratio);
  canvas.style.width = `${window.innerWidth}px`;
  canvas.style.height = `${window.innerHeight}px`;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
}

resizeMatrix();
window.addEventListener("resize", resizeMatrix);

const glyphs = "01アカサタナハマヤラワ紫脳LLM";
let columns = [];

function resetColumns() {
  const colWidth = 18;
  const count = Math.ceil(window.innerWidth / colWidth);
  columns = Array.from({ length: count }, () => Math.random() * window.innerHeight);
}

resetColumns();
window.addEventListener("resize", resetColumns);

function rain() {
  ctx.fillStyle = "rgba(8, 2, 15, 0.12)";
  ctx.fillRect(0, 0, window.innerWidth, window.innerHeight);
  ctx.font = "16px ui-monospace, SFMono-Regular, Menlo, monospace";
  columns.forEach((y, i) => {
    const char = glyphs[Math.floor(Math.random() * glyphs.length)];
    const x = i * 18;
    const hot = Math.random() > 0.92;
    ctx.fillStyle = hot ? "rgba(216, 92, 255, 0.96)" : "rgba(128, 78, 255, 0.62)";
    ctx.fillText(char, x, y);
    columns[i] = y > window.innerHeight + Math.random() * 800 ? 0 : y + 18;
  });
  requestAnimationFrame(rain);
}

rain();

function appendMessage(role, text, citations = []) {
  const node = document.createElement("article");
  node.className = `message ${role}`;
  const body = document.createElement("div");
  body.textContent = text;
  node.appendChild(body);
  if (citations.length) {
    const list = document.createElement("div");
    list.className = "citations";
    citations.slice(0, 4).forEach((citation) => {
      const chip = document.createElement("span");
      chip.className = "citation";
      chip.textContent = `${citation.source} ${citation.score}`;
      list.appendChild(chip);
    });
    node.appendChild(list);
  }
  messages.appendChild(node);
  messages.scrollTop = messages.scrollHeight;
}

appendMessage(
  "assistant",
  "dorkLLM is online. Ask about the scale-up config, benchmark runs, architecture, or what to build next."
);

async function sendMessage(text) {
  appendMessage("user", text);
  input.value = "";
  input.disabled = true;
  const wait = document.createElement("article");
  wait.className = "message assistant";
  wait.textContent = "thinking...";
  messages.appendChild(wait);
  messages.scrollTop = messages.scrollHeight;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history }),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    wait.remove();
    status.textContent = data.mode || "local-rag";
    appendMessage("assistant", data.answer, data.citations || []);
    history.push({ role: "user", content: text });
    history.push({ role: "assistant", content: data.answer });
  } catch (error) {
    wait.remove();
    appendMessage("assistant", `The local backend did not answer: ${error.message}`);
  } finally {
    input.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (text) sendMessage(text);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt));
});
