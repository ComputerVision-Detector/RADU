(() => {
  "use strict";
  const byId = (id) => document.getElementById(id);
  const api = "/api/diagram-comparisons";
  const arms = {legacy: "기존 도식 LoRA", team: "팀 도식 LoRA"};
  const formFile = byId("source-file");
  const run = byId("run");
  const results = byId("results");
  let source = null;
  let busy = false;

  function report(message, tone = "") {
    byId("status").textContent = message;
    byId("status").dataset.tone = tone;
  }
  function updateControls() {
    formFile.disabled = busy;
    run.disabled = busy || !source;
  }
  function setBusy(value) {
    busy = value;
    document.querySelector("main").setAttribute("aria-busy", String(value));
    updateControls();
  }
  function setSource(value, dimensions = "") {
    source = value;
    byId("source-name").textContent = value ? [value.name, dimensions].filter(Boolean).join(" · ") : "선택된 이미지가 없습니다.";
    updateControls();
  }
  function clearResults() {
    results.hidden = true;
    byId("arms").replaceChildren();
  }
  function setLocation(id) {
    const url = new URL(location.href);
    url.searchParams.delete("session");
    url.searchParams.delete("result");
    if (id) url.searchParams.set("result", id);
    history.replaceState(null, "", url);
  }
  async function checked(response) {
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      const detail = typeof body?.detail === "string" ? body.detail : null;
      throw new Error(detail || `서버 응답 오류 (HTTP ${response.status})`);
    }
    return response;
  }
  function localImage(path) {
    if (typeof path !== "string" || !path) throw new Error("비교 결과의 원본 이미지 주소가 없습니다.");
    const url = new URL(path, location.href);
    if (url.origin !== location.origin) throw new Error("원본 이미지 주소를 확인할 수 없습니다.");
    return url.href;
  }
  function svgNode(tag, attributes = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
    return node;
  }
  function pair(point) {
    if (Array.isArray(point) && point.length === 2 && point.every(Number.isFinite)) return point;
    if (point && Number.isFinite(point.x) && Number.isFinite(point.y)) return [point.x, point.y];
    return null;
  }
  function rect(box, className) {
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return null;
    const [x, y, right, bottom] = box;
    if (className === "arrow-box" && ((right === x && bottom > y) || (bottom === y && right > x))) {
      return svgNode("line", {x1:x, y1:y, x2:right, y2:bottom, class:className});
    }
    if (right <= x || bottom <= y) return null;
    return svgNode("rect", {x, y, width: right - x, height: bottom - y, class: className});
  }
  function title(element, value) {
    const text = svgNode("title");
    text.textContent = value;
    element.append(text);
  }
  function overlay(stage, key, arm, image, width, height) {
    const svg = svgNode("svg", {viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${arms[key]} 원본 및 예측 오버레이`});
    const original = svgNode("image", {href: image, width, height});
    original.addEventListener("error", () => {
      const warning = document.createElement("span");
      warning.className = "image-warning";
      warning.textContent = "원본 이미지를 열지 못했습니다.";
      stage.append(warning);
    }, {once: true});
    svg.append(original);
    stage.append(svg);
    if (!arm) return;
    const scale = Math.max(width, height);
    const headId = `arrowhead-${key}`;
    const defs = svgNode("defs");
    const marker = svgNode("marker", {id: headId, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: scale * .011, markerHeight: scale * .011, markerUnits: "userSpaceOnUse", orient: "auto"});
    marker.append(svgNode("path", {d: "M0 0L10 5L0 10Z", fill: "#b44509"}));
    defs.append(marker);
    const layer = svgNode("g", {class: "predictions"});
    const labels = svgNode("g", {class: "node-id", "font-size": scale * .014, "stroke-width": scale * .0025});
    for (const node of arm.nodes) {
      if (!node) continue;
      const box = rect(node.bbox, "node-box");
      if (!box) continue;
      title(box, [node.id, node.kind].filter(Boolean).join(" · "));
      layer.append(box);
      if (node.id != null) {
        const label = svgNode("text", {x: node.bbox[0], y: Math.max(scale * .016, node.bbox[1] - scale * .002)});
        label.textContent = node.id;
        labels.append(label);
      }
    }
    for (const arrow of arm.arrows) {
      if (!arrow) continue;
      const start = pair(arrow.start), end = pair(arrow.end);
      const shape = start && end ? svgNode("line", {x1: start[0], y1: start[1], x2: end[0], y2: end[1], class: "arrow-stroke", "marker-end": `url(#${headId})`}) : rect(arrow.bbox, "arrow-box");
      if (shape) { title(shape, arrow.id || "화살표"); layer.append(shape); }
    }
    layer.append(labels);
    svg.append(defs, layer);
  }
  function listRelations(parent, relations) {
    if (!relations.length) { parent.textContent = "예측한 연결이 없습니다."; return; }
    const list = document.createElement("ul");
    for (const relation of relations) {
      const row = document.createElement("li");
      const direction = relation?.directed === true ? "→" : relation?.directed === false ? "—" : "·";
      row.append(`${relation?.source ?? "미확정"} ${direction} ${relation?.target ?? "미확정"}`);
      const metadata = document.createElement("small");
      metadata.textContent = [relation?.directed === true ? "방향 연결" : relation?.directed === false ? "무방향 연결" : "방향 미지정", relation?.arrow_id].filter(Boolean).join(" · ");
      row.append(metadata);
      list.append(row);
    }
    parent.append(list);
  }
  function armCard(key, arm, data, image) {
    const card = byId("arm-template").content.firstElementChild.cloneNode(true);
    card.querySelector("h2").textContent = arms[key];
    const adapter = card.querySelector(".adapter");
    adapter.textContent = typeof arm?.adapter === "string" ? arm.adapter.split("/").pop() : "";
    if (adapter.textContent) adapter.title = arm.adapter;
    adapter.hidden = !adapter.textContent;
    if (Number.isFinite(arm?.seconds)) card.querySelector(".elapsed").textContent = `${arm.seconds.toFixed(1)}초`;
    const message = card.querySelector(".arm-message");
    const outputs = [arm?.nodes, arm?.arrows, arm?.relations];
    const ok = arm?.status === "ok" && outputs.every(Array.isArray);
    const partial = arm?.partial === true && outputs.some((rows) => Array.isArray(rows) && rows.length);
    if (ok || partial) {
      const counts = card.querySelectorAll("dd");
      outputs.forEach((rows, i) => { counts[i].textContent = Array.isArray(rows) ? rows.length : "—"; });
      if (Array.isArray(arm.relations)) listRelations(card.querySelector(".relations div"), arm.relations);
      else card.querySelector(".relations").hidden = true;
      const warnings = [];
      if (partial) warnings.push("부분 결과 · 읽을 수 있는 예측만 표시합니다.", arm.error);
      if (arm.truncated) warnings.push("출력 길이 한도에 도달했습니다.");
      if (warnings.length) { message.hidden = false; message.textContent = warnings.filter(Boolean).join(" "); }
    } else {
      card.querySelector(".counts").hidden = true;
      card.querySelector(".relations").hidden = true;
      message.hidden = false;
      message.dataset.tone = "error";
      message.textContent = `모델 결과를 불러올 수 없습니다. ${arm?.error || "응답을 확인하세요."}`;
    }
    const geometry = ok || partial ? {nodes: Array.isArray(arm.nodes) ? arm.nodes : [], arrows: Array.isArray(arm.arrows) ? arm.arrows : []} : null;
    overlay(card.querySelector(".stage"), key, geometry, image, data.width, data.height);
    return {card, ok, partial};
  }
  function display(data) {
    if (typeof data?.id !== "string" || !data.id || !Number.isFinite(data.width) || !Number.isFinite(data.height) || data.width <= 0 || data.height <= 0) throw new Error("비교 결과의 이미지 정보가 올바르지 않습니다.");
    const image = localImage(data.image_url);
    const cards = Object.keys(arms).map((key) => armCard(key, data.arms?.[key], data, image));
    byId("arms").replaceChildren(...cards.map((arm) => arm.card));
    const filename = data.filename || source?.name || "저장된 원본 이미지";
    setSource({name: filename, url: image}, `${data.width} × ${data.height} px`);
    results.hidden = false;
    setLocation(data.id);
    const complete = cards.filter((arm) => arm.ok).length, partial = cards.filter((arm) => arm.partial && !arm.ok).length;
    report(complete === 2 ? "두 모델의 비교 결과를 불러왔습니다." : `정상 ${complete}개 · 부분 결과 ${partial}개 · 오류 ${2 - complete - partial}개. 모델별 상태를 확인하세요.`, complete === 2 ? "" : "error");
  }
  formFile.addEventListener("change", () => {
    const file = formFile.files[0];
    if (!file || busy) return;
    clearResults();
    setLocation(null);
    setSource({name: file.name, blob: file});
    report("원본이 준비됐습니다. 두 모델 비교를 실행하세요.");
  });
  run.addEventListener("click", async () => {
    if (!source || busy) return;
    setBusy(true);
    report("두 모델이 같은 이미지를 분석하고 있습니다…", "busy");
    try {
      const blob = source.blob || await (await checked(await fetch(source.url))).blob();
      const response = await checked(await fetch(api, {method: "POST", headers: {"Content-Type": blob.type || "application/octet-stream", "X-File-Name": encodeURIComponent(source.name)}, body: blob}));
      display(await response.json());
    } catch (error) { report(`비교 실행 실패 · ${error.message}`, "error"); }
    finally { setBusy(false); }
  });
  byId("show-overlay").addEventListener("change", (event) => {
    results.classList.toggle("hide-overlays", !event.target.checked);
    byId("show-ids").disabled = !event.target.checked;
  });
  byId("show-ids").addEventListener("change", (event) => results.classList.toggle("with-ids", event.target.checked));
  async function initialize() {
    const params = new URLSearchParams(location.search);
    const resultId = params.get("result"), sessionId = params.get("session");
    if (!resultId && !sessionId) return;
    setBusy(true);
    report(resultId ? "저장된 비교 결과를 불러오는 중…" : "편집기의 원본 이미지를 불러오는 중…", "busy");
    try {
      if (resultId) {
        const response = await checked(await fetch(`${api}/${encodeURIComponent(resultId)}`));
        display(await response.json());
      } else {
        const path = `/api/sessions/${encodeURIComponent(sessionId)}`;
        const [imageResponse, session] = await Promise.all([fetch(`${path}/image`).then(checked), fetch(path).then(checked).then((response) => response.json()).catch(() => null)]);
        const blob = await imageResponse.blob();
        setSource({name: session?.image?.source_file || "편집기 원본 이미지", blob});
        report("편집기의 원본 이미지가 준비됐습니다. 두 모델 비교를 실행하세요.");
      }
    } catch (error) { report(`불러오기 실패 · ${error.message} 다른 이미지를 선택할 수 있습니다.`, "error"); }
    finally { setBusy(false); }
  }
  initialize();
})();
