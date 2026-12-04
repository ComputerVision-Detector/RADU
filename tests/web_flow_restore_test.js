import '../src/web/frontend/flow-restore.js';

const F = globalThis.RaduFlow;
const assert = (condition, message) => { if (!condition) throw new Error(message); };
const text = (id, value, bbox) => ({ id, type: 'Text', text: value, bbox });
const box = (id, bbox, shape = 'process') => ({ id, type: 'Box', shape, bbox });
const page = (elements, relations = []) => ({ image: { width: 1000, height: 1000 }, elements, relations, warnings: [] });
const order = (flow) => flow.nodes.map((node) => node.text);

Deno.test('the same words in reverse arrow direction give the reverse task order', () => {
  const forward = F.derive(page([text('t1', '재료 손질 → 볶기', [100, 100, 500, 140])]));
  const backward = F.derive(page([text('t1', '재료 손질 ← 볶기', [100, 100, 500, 140])]));
  assert(order(forward).join('|') === '재료 손질|볶기', 'forward order: ' + order(forward));
  assert(order(backward).join('|') === '볶기|재료 손질', 'reversed order: ' + order(backward));
  assert(forward.edges[0].source === 't1#1' && backward.edges[0].source === 't1#2', 'edge direction did not follow the arrow');
  assert(forward.sequences[0].text === '재료 손질 → 볶기' && forward.sequences[0].chain, 'chain text missing');
});

Deno.test('an arrow on its own line joins the lines above and below it', () => {
  const lines = [text('a', '데이터 입력', [100, 100, 400, 150]), text('m', '↓', [230, 170, 270, 220]), text('b', '정렬', [150, 240, 350, 290])];
  const down = F.derive(page(lines));
  assert(order(down).join('|') === '데이터 입력|정렬', 'down arrow order: ' + order(down));
  const up = F.derive(page([lines[0], text('m', '↑', [230, 170, 270, 220]), lines[2]]));
  assert(order(up).join('|') === '정렬|데이터 입력', 'up arrow order: ' + order(up));
  const labelled = F.derive(page([lines[0], text('m', '↓T', [230, 170, 290, 220]), lines[2]]));
  assert(labelled.edges[0].label === 'T' && labelled.edges[0].element_id === 'm', 'vertical arrow note should label the edge');
});

Deno.test('moving an arrow line changes what it connects', () => {
  const doc = page([
    text('a', '시작', [100, 100, 300, 150]), text('m', '↓', [180, 170, 220, 220]),
    text('b', '처리 A', [100, 240, 300, 290]), text('c', '처리 B', [600, 240, 800, 290]),
  ]);
  assert(F.derive(doc).edges[0].target === 'b', 'arrow should point at the line below it');
  doc.elements[0].bbox = [600, 100, 800, 150];
  doc.elements[1].bbox = [680, 170, 720, 220];
  const moved = F.derive(doc);
  assert(moved.edges[0].source === 'a' && moved.edges[0].target === 'c', 'moved arrow should join the new column');
});

Deno.test('a leading arrow continues from the line before it', () => {
  const flow = F.derive(page([text('a', 'h(x) = 1 + exp(-x)', [100, 100, 600, 150]), text('b', '→ e^{-x}', [450, 160, 650, 210])]));
  assert(order(flow).join('|') === 'h(x) = 1 + exp(-x)|e^{-x}', 'leading arrow order: ' + order(flow));
});

Deno.test('drawn arrows order boxes and the text inside a box names its step', () => {
  const doc = page([
    box('start', [100, 100, 300, 160], 'terminator'), box('check', [100, 260, 300, 340], 'decision'), box('done', [100, 440, 300, 500]),
    { id: 'a1', type: 'Arrow', bbox: [199, 160, 201, 260], start: { x: 200, y: 160 }, end: { x: 200, y: 260 } },
    { id: 'a2', type: 'Arrow', bbox: [199, 340, 201, 440], start: { x: 200, y: 340 }, end: { x: 200, y: 440 } },
    text('label', '값 확인', [150, 285, 250, 315]),
  ], [
    { id: 'r1', type: 'flows_to', source: 'start', target: 'check', arrow_id: 'a1' },
    { id: 'r2', type: 'flows_to', source: 'check', target: 'done', arrow_id: 'a2' },
  ]);
  const flow = F.derive(doc);
  assert(flow.nodes.map((node) => node.id).join('|') === 'start|check|done', 'box order: ' + flow.nodes.map((node) => node.id));
  assert(flow.nodes[1].text === '값 확인', 'text inside the decision should name it');
  doc.relations[1] = { id: 'r2', type: 'flows_to', source: 'done', target: 'check', arrow_id: 'a2' };
  const looped = F.derive(doc);
  assert(looped.edges.some((edge) => edge.loop) === false && looped.nodes.at(-1).id === 'check', 'reversed arrow should move check last');
});

Deno.test('loops are kept and flagged', () => {
  const doc = page([box('a', [100, 100, 200, 150]), box('b', [100, 300, 200, 350])], [
    { id: 'r1', type: 'flows_to', source: 'a', target: 'b' }, { id: 'r2', type: 'flows_to', source: 'b', target: 'a' },
  ]);
  const flow = F.derive(doc);
  assert(flow.edges.length === 2 && flow.edges.filter((edge) => edge.loop).length === 1, 'one back edge expected');
  assert(flow.nodes[0].id === 'a', 'the upper box starts the loop');
});

Deno.test('unconnected arrows are reported and huge boxes are ignored', () => {
  const flow = F.derive(page([
    box('page', [0, 0, 1000, 1000]), text('alone', '→', [100, 100, 140, 140]),
    { id: 'stray', type: 'Arrow', bbox: [500, 500, 600, 501] },
  ]));
  assert(flow.nodes.length === 0, 'nothing should connect');
  assert(flow.unresolved.length === 2 && flow.isolated_boxes.length === 0, JSON.stringify(flow.unresolved));
});

Deno.test('symbols, ASCII arrows and comparisons are told apart', () => {
  assert(F.tokenize('A -> B').tokens.some((token) => token.kind === 'arrow' && token.direction === 'right'), '-> is an arrow');
  assert(!F.tokenize('x<-1').tokens.some((token) => token.kind === 'arrow'), 'x<-1 is a comparison');
  assert(F.flipArrows('A → B ↓ C') === 'A ← B ↑ C', 'symbols flip');
  assert(F.flipArrows('A -> B') === 'A ← B', 'ASCII arrows flip to symbols');
  assert(F.hasArrow('6G → 스타링크') && !F.hasArrow('스타링크'), 'arrow detection');
});

Deno.test('texts inside a box move with it, but not texts of a smaller box inside it', () => {
  const doc = page([
    box('outer', [100, 100, 600, 600]), box('inner', [150, 150, 300, 250]),
    text('inOuter', '바깥 글자', [350, 400, 500, 440]), text('inInner', '안쪽 글자', [170, 180, 280, 220]),
  ]);
  assert(F.textsInside(doc, ['outer']).join() === 'inOuter', 'outer box carries only its own text');
  assert(F.textsInside(doc, ['inner']).join() === 'inInner', 'inner box carries its text');
});
