/* RADU 복원: arrow direction -> directed connections -> task order.
 *
 * Direction comes from two places: the arrow symbols the tuned OCR writes into text
 * lines (→ ← ↑ ↓ ↔ …) and drawn Arrow elements with flows_to relations. The result is
 * computed from the current document, so moving a line, re-typing or reversing an arrow
 * changes it. app.js stores `derive(doc)` as `doc.flow` and draws the restored view
 * from `analyze(doc)`. Pure functions only.
 */
(() => {
  'use strict';
  const DIRECTION = new Map();
  const define = (symbols, direction) => { for (const symbol of symbols) DIRECTION.set(symbol, direction); };
  define('→⟶⟹➔➙➛➜➝➞➟➠➡⇒⇨⇢↦', 'right');
  define('←⟵⟸⬅⇐⇦⇠↤', 'left');
  define('↓⇓⬇⇩⇣↧↘↙', 'down');
  define('↑⇑⬆⇧⇡↥↗↖', 'up');
  define('↔⇔⟷⟺', 'both');
  define('↕⇕', 'vboth');
  // "->", "-->", "=>", "<-", "<->". "<-1" is a comparison, not an arrow.
  const ASCII_ARROW = /^(?:<-+>|-+>|=+>|<-+(?![\d>-]))/;
  const FLIPPED = {
    '→': '←', '←': '→', '⟶': '⟵', '⟵': '⟶', '⟹': '⟸', '⟸': '⟹', '⇒': '⇐', '⇐': '⇒',
    '⇨': '⇦', '⇦': '⇨', '⇢': '⇠', '⇠': '⇢', '↦': '↤', '↤': '↦', '➡': '⬅', '⬅': '➡',
    '➔': '←', '➙': '←', '➛': '←', '➜': '←', '➝': '←', '➞': '←', '➟': '←', '➠': '←',
    '↓': '↑', '↑': '↓', '⇓': '⇑', '⇑': '⇓', '⬇': '⬆', '⬆': '⬇', '⇩': '⇧', '⇧': '⇩',
    '⇣': '⇡', '⇡': '⇣', '↧': '↥', '↥': '↧', '↘': '↖', '↖': '↘', '↙': '↗', '↗': '↙',
  };
  const VERTICAL = new Set(['down', 'up', 'vboth']);
  const UNDIRECTED = new Set(['both', 'vboth']);
  const TABLE_PARTS = new Set(['table', 'table-cell']);
  const SHAPE_NAMES = {
    process: '처리', decision: '판단', terminator: '시작·종료', input_output: '입력·출력',
    document: '문서', database: '저장 데이터', predefined_process: '서브프로세스',
    manual_input: '수동 입력', preparation: '준비', connector: '연결자',
    offpage_connector: '페이지 간 연결자', delay: '지연',
  };
  // Round bullets go with or without a space; dashes only when a space follows ("-x" stays).
  const BULLET = /^(?:[·•◦○●▪▫]+\s*|[-–—*+]+\s+)/u;
  const WIDE = /[ᄀ-ᇿ⺀-꓏가-힯豈-﫿︰-﹏＀-￦]/u;
  const MEANINGFUL = /[\p{L}\p{N}]/u;

  const area = (b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const middle = (b) => ({ x: (b[0] + b[2]) / 2, y: (b[1] + b[3]) / 2 });
  const round = (value) => Math.round(value * 10) / 10;
  const isVertical = (direction) => VERTICAL.has(direction);

  function visible(doc, element) {
    if (element.hidden) return false;
    const layer = (doc.layers || []).find((item) => item.id === element.layer_id);
    return layer?.visible !== false;
  }

  function tokenize(value) {
    const chars = Array.from(String(value ?? ''));
    const tokens = [];
    let text = null;
    for (let i = 0; i < chars.length;) {
      let direction = DIRECTION.get(chars[i]), length = 1;
      if (!direction) {
        const ascii = ASCII_ARROW.exec(chars.slice(i, i + 12).join(''));
        if (ascii) {
          length = Array.from(ascii[0]).length;
          direction = ascii[0].startsWith('<') ? (ascii[0].endsWith('>') ? 'both' : 'left') : 'right';
        }
      }
      if (direction) {
        tokens.push({ kind: 'arrow', direction, symbol: chars.slice(i, i + length).join(''), from: i, to: i + length });
        text = null;
        i += length;
      } else {
        if (!text) { text = { kind: 'text', from: i, to: i }; tokens.push(text); }
        text.to = ++i;
      }
    }
    return { chars, tokens };
  }

  // The words of a text token without surrounding spaces or a leading bullet.
  function word(chars, token) {
    let from = token.from, to = token.to;
    while (from < to && /\s/u.test(chars[from])) from++;
    while (to > from && /\s/u.test(chars[to - 1])) to--;
    const bullet = BULLET.exec(chars.slice(from, to).join(''));
    if (bullet) from += Array.from(bullet[0]).length;
    while (from < to && /\s/u.test(chars[from])) from++;
    return { from, to, text: chars.slice(from, to).join('') };
  }

  // OCR gives one box per line, so a part of the line gets its share of the width.
  function glyphWidth(char) {
    if (/\s/u.test(char)) return .35;
    if (WIDE.test(char) || DIRECTION.has(char)) return 1;
    if (/[A-Z0-9]/.test(char)) return .62;
    if (/[.,:;'`|!il]/.test(char)) return .3;
    return .55;
  }
  function lineGeometry(bbox, chars) {
    const prefix = [0];
    for (const char of chars) prefix.push(prefix[prefix.length - 1] + glyphWidth(char));
    const total = prefix[prefix.length - 1] || 1, [x1, y1, x2, y2] = bbox, width = x2 - x1;
    return (from, to) => [x1 + width * prefix[from] / total, y1, x1 + width * prefix[to] / total, y2];
  }

  // Reading order: top to bottom, and left to right within a row.
  function earlier(a, b) {
    const ay = (a.bbox[1] + a.bbox[3]) / 2, by = (b.bbox[1] + b.bbox[3]) / 2,
      tolerance = .5 * Math.min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1]);
    if (Math.abs(ay - by) > tolerance) return ay - by;
    return (a.bbox[0] + a.bbox[2]) / 2 - (b.bbox[0] + b.bbox[2]) / 2;
  }

  // The smallest box around each text's center (a box smaller than the text cannot hold it).
  function holders(texts, boxes) {
    const result = new Map();
    for (const text of texts) {
      const c = middle(text.bbox), size = area(text.bbox);
      let best = null;
      for (const box of boxes) {
        const b = box.bbox;
        if (c.x < b[0] || c.x > b[2] || c.y < b[1] || c.y > b[3] || area(b) <= size) continue;
        if (!best || area(b) < area(best.bbox)) best = box;
      }
      if (best) result.set(text.id, best);
    }
    return result;
  }

  function usableElements(doc) {
    const page = (Number(doc.image?.width) || 1) * (Number(doc.image?.height) || 1);
    // A box covering half the page (page border, mis-sized model output) is not a flow part.
    return doc.elements.filter((e) => e && Array.isArray(e.bbox) && e.bbox.length === 4 &&
      e.bbox.every(Number.isFinite) && visible(doc, e) && area(e.bbox) < page * .5);
  }

  // Texts that sit inside the given boxes and should move with them.
  function textsInside(doc, boxIds) {
    if (!doc || !Array.isArray(doc.elements) || !boxIds?.length) return [];
    const usable = usableElements(doc), wanted = new Set(boxIds);
    const placed = holders(usable.filter((e) => e.type === 'Text'), usable.filter((e) => e.type === 'Box'));
    return [...placed].filter(([, box]) => wanted.has(box.id)).map(([textId]) => textId);
  }

  // The box a text now sits in (null when it is outside every box).
  function holderOf(doc, textId) {
    if (!doc || !Array.isArray(doc.elements)) return null;
    const usable = usableElements(doc), text = usable.find((e) => e.id === textId && e.type === 'Text');
    return text ? holders([text], usable.filter((e) => e.type === 'Box')).get(textId)?.id || null : null;
  }

  function nearestUnit(units, anchor, side, exclude, size) {
    const [ax1, ay1, ax2, ay2] = anchor, ah = Math.max(1, ay2 - ay1), aw = Math.max(1, ax2 - ax1),
      cx = (ax1 + ax2) / 2, cy = (ay1 + ay2) / 2;
    let best = null;
    for (const unit of units.values()) {
      if (unit.element_id === exclude) continue;
      const [x1, y1, x2, y2] = unit.bbox, h = Math.max(1, y2 - y1);
      let gap, offset;
      if (side === 'left' || side === 'right') {
        const overlap = Math.min(ay2, y2) - Math.max(ay1, y1);
        if (overlap < .3 * Math.min(ah, h)) continue;
        gap = side === 'left' ? ax1 - x2 : x1 - ax2;
        if (gap < -.5 * ah || gap > Math.max(.35 * size.width, 6 * ah)) continue;
        offset = Math.abs((y1 + y2) / 2 - cy);
      } else {
        const reach = Math.max(aw, ah) * 1.5;
        if (x2 < cx - reach || x1 > cx + reach) continue;
        gap = side === 'up' ? ay1 - y2 : y1 - ay2;
        if (gap < -.5 * ah || gap > Math.max(.2 * size.height, 8 * ah)) continue;
        offset = Math.max(0, x1 - cx, cx - x2);
      }
      const score = Math.max(0, gap) + offset * .5;
      if (!best || score < best.score) best = { unit, score };
    }
    return best?.unit || null;
  }

  function emptyFlow() {
    return {
      version: 1, basis: 'OCR 화살표 기호(→ ← ↑ ↓ ↔)와 도식 화살표의 방향',
      summary: { steps: 0, edges: 0, sequences: 0, ocr_symbols: 0, ocr_symbol_edges: 0, diagram_edges: 0, loops: 0, unresolved: 0, isolated_boxes: 0 },
      sequences: [], nodes: [], edges: [], unresolved: [], isolated_boxes: [],
    };
  }

  function analyze(doc) {
    const result = { flow: emptyFlow(), roles: new Map(), units: new Map(), stepOf: new Map() };
    if (!doc || !Array.isArray(doc.elements)) return result;
    const size = { width: Number(doc.image?.width) || 1, height: Number(doc.image?.height) || 1 };
    const usable = usableElements(doc);
    const boxes = usable.filter((e) => e.type === 'Box' && e.flow_node !== false && !TABLE_PARTS.has(e.semantic_type));
    const texts = usable.filter((e) => e.type === 'Text' && typeof e.text === 'string' && e.text.trim());
    const holder = holders(texts, boxes);
    const { units, roles } = result, edges = [], pending = [], marks = [], unresolved = [];
    let symbols = 0;
    for (const box of boxes) {
      units.set(box.id, { id: box.id, kind: 'box', element_id: box.id, bbox: box.bbox, shape: box.shape || 'process', own: String(box.text || '').trim(), labels: [] });
    }
    const connect = (a, b, direction, info) => {
      if (!a || !b || a === b) return false;
      const backwards = direction === 'left' || direction === 'up';
      edges.push({ source: backwards ? b : a, target: backwards ? a : b, directed: !UNDIRECTED.has(direction), ...info });
      return true;
    };
    const missing = (direction, before, after) => {
      if (!before && !after) return 'both';
      const backwards = direction === 'left' || direction === 'up';
      if (!before) return backwards ? 'target' : 'source';
      if (!after) return backwards ? 'source' : 'target';
      return 'same';
    };
    for (const text of texts) {
      const { chars, tokens } = tokenize(text.text);
      const arrows = tokens.filter((token) => token.kind === 'arrow');
      const words = tokens.filter((token) => token.kind === 'text').map((token) => word(chars, token))
        .filter((item) => MEANINGFUL.test(item.text));
      symbols += arrows.length;
      const box = holder.get(text.id);
      if (!arrows.length) {
        const line = word(chars, { from: 0, to: chars.length }).text;
        if (box) {
          units.get(box.id).labels.push(text);
          roles.set(text.id, { role: 'label', unit: box.id });
        } else if (MEANINGFUL.test(line)) {
          units.set(text.id, { id: text.id, kind: 'text', element_id: text.id, bbox: text.bbox, text: line });
          roles.set(text.id, { role: 'text', unit: text.id });
        } else roles.set(text.id, { role: 'text', unit: null });  // ":" or "-" alone is not a step
        continue;
      }
      // An arrow on its own (or a vertical arrow with a short note such as "↓T") joins the
      // nearest lines around it; the note becomes the connection label.
      if (!words.length || arrows.every((arrow) => isVertical(arrow.direction))) {
        marks.push({ element: text, direction: arrows[0].direction, symbol: arrows.map((arrow) => arrow.symbol).join(''), label: words.map((item) => item.text).join(' ') || null });
        roles.set(text.id, { role: 'mark' });
        continue;
      }
      const at = lineGeometry(text.bbox, chars), role = { role: 'segments', units: [] };
      roles.set(text.id, role);
      let previous = null, arrow = null;
      for (const token of tokens) {
        if (token.kind === 'arrow') { arrow = token; continue; }
        const part = word(chars, token);
        if (!MEANINGFUL.test(part.text)) continue;
        const id = text.id + '#' + (role.units.length + 1);
        units.set(id, { id, kind: 'text', element_id: text.id, segment: [part.from, part.to], bbox: at(part.from, part.to), text: part.text });
        role.units.push(id);
        if (arrow && previous) connect(previous, id, arrow.direction, { via: 'ocr_symbol', symbol: arrow.symbol, element_id: text.id, label: null });
        else if (arrow) pending.push({ side: 'before', unit: id, arrow, anchor: at(arrow.from, arrow.to), element: text });
        previous = id;
        arrow = null;
      }
      if (arrow && previous) pending.push({ side: 'after', unit: previous, arrow, anchor: at(arrow.from, arrow.to), element: text });
    }
    for (const mark of marks) {
      const anchor = mark.element.bbox, exclude = mark.element.id;
      const before = isVertical(mark.direction) ? nearestUnit(units, anchor, 'up', exclude, size)
        : nearestUnit(units, anchor, 'left', exclude, size) || nearestUnit(units, anchor, 'up', exclude, size);
      const after = isVertical(mark.direction) ? nearestUnit(units, anchor, 'down', exclude, size)
        : nearestUnit(units, anchor, 'right', exclude, size) || nearestUnit(units, anchor, 'down', exclude, size);
      if (!connect(before?.id, after?.id, mark.direction, { via: 'ocr_symbol', symbol: mark.symbol, element_id: mark.element.id, label: mark.label })) {
        unresolved.push({ element_id: mark.element.id, via: 'ocr_symbol', symbol: mark.symbol, missing: missing(mark.direction, before, after) });
      }
    }
    for (const item of pending) {
      const vertical = isVertical(item.arrow.direction);
      const sides = item.side === 'before' ? (vertical ? ['up', 'left'] : ['left', 'up']) : (vertical ? ['down', 'right'] : ['right', 'down']);
      let other = null;
      for (const side of sides) {
        other = nearestUnit(units, item.anchor, side, item.element.id, size);
        if (other) break;
      }
      const info = { via: 'ocr_symbol', symbol: item.arrow.symbol, element_id: item.element.id, label: null };
      const joined = item.side === 'before' ? connect(other?.id, item.unit, item.arrow.direction, info) : connect(item.unit, other?.id, item.arrow.direction, info);
      if (!joined) {
        unresolved.push({ element_id: item.element.id, via: 'ocr_symbol', symbol: item.arrow.symbol,
          missing: item.side === 'before' ? missing(item.arrow.direction, other, true) : missing(item.arrow.direction, true, other) });
      }
    }
    const byId = new Map(doc.elements.filter(Boolean).map((e) => [e.id, e]));
    const linkedArrows = new Set();
    for (const relation of doc.relations || []) {
      if (relation?.type !== 'flows_to') continue;
      const arrow = relation.arrow_id ? byId.get(relation.arrow_id) : null;
      if (arrow) linkedArrows.add(arrow.id);
      if (arrow && !visible(doc, arrow)) continue;
      const via = arrow ? 'diagram_arrow' : 'link', label = String(arrow?.text ?? relation.label ?? '').trim() || null;
      const source = units.get(relation.source), target = units.get(relation.target);
      if (source?.kind === 'box' && target?.kind === 'box' && source !== target) {
        edges.push({ source: source.id, target: target.id, directed: true, via, symbol: null, element_id: arrow?.id || null, relation_id: relation.id, label });
      } else {
        unresolved.push({ element_id: arrow?.id || null, relation_id: relation.id, via, symbol: null,
          missing: !source && !target ? 'both' : !source ? 'source' : !target ? 'target' : 'same' });
      }
    }
    for (const arrow of usable) {
      if (arrow.type === 'Arrow' && !linkedArrows.has(arrow.id)) unresolved.push({ element_id: arrow.id, via: 'diagram_arrow', symbol: null, missing: 'both' });
    }

    // Order: follow the arrows; among steps that are free to go next, read top-left first.
    // Inside a loop the step with the fewest unmet incoming arrows goes first.
    const unitOf = (id) => units.get(id);
    const nodeIds = [...new Set(edges.flatMap((edge) => [edge.source, edge.target]))];
    const parent = new Map(nodeIds.map((id) => [id, id]));
    const root = (id) => {
      while (parent.get(id) !== id) { parent.set(id, parent.get(parent.get(id))); id = parent.get(id); }
      return id;
    };
    for (const edge of edges) parent.set(root(edge.source), root(edge.target));
    const groups = new Map();
    for (const id of nodeIds) {
      const key = root(id);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(id);
    }
    const orderGroup = (members) => {
      const incoming = new Map(members.map((id) => [id, 0])), outgoing = new Map(members.map((id) => [id, []]));
      for (const edge of edges) {
        if (!edge.directed || !incoming.has(edge.source)) continue;
        incoming.set(edge.target, incoming.get(edge.target) + 1);
        outgoing.get(edge.source).push(edge.target);
      }
      const order = [], done = new Set();
      while (order.length < members.length) {
        const rest = members.filter((id) => !done.has(id));
        const fewest = Math.min(...rest.map((id) => incoming.get(id)));
        const next = rest.filter((id) => incoming.get(id) === fewest)
          .reduce((best, id) => earlier(unitOf(id), unitOf(best)) < 0 ? id : best);
        done.add(next);
        order.push(next);
        for (const target of outgoing.get(next)) if (!done.has(target)) incoming.set(target, incoming.get(target) - 1);
      }
      return order;
    };
    const sequences = [...groups.values()].map(orderGroup).sort((a, b) => earlier(unitOf(a[0]), unitOf(b[0])));
    const { stepOf } = result, flow = result.flow;
    const labelOf = (unit) => {
      if (unit.kind !== 'box') return unit.text;
      const parts = [unit.own, ...unit.labels.slice().sort(earlier).map((text) => word(Array.from(text.text), { from: 0, to: Array.from(text.text).length }).text)];
      return parts.filter(Boolean).join(' ');
    };
    let step = 0;
    sequences.forEach((order, index) => order.forEach((id) => {
      const unit = unitOf(id);
      stepOf.set(id, ++step);
      flow.nodes.push(Object.assign(
        { id, step, sequence: index + 1, kind: unit.kind, element_id: unit.element_id },
        unit.segment ? { segment: unit.segment } : {},
        unit.kind === 'box' ? { shape: unit.shape } : {},
        { text: labelOf(unit), bbox: unit.bbox.map(round) },
      ));
    }));
    edges.sort((a, b) => stepOf.get(a.source) - stepOf.get(b.source) || stepOf.get(a.target) - stepOf.get(b.target));
    flow.edges = edges.map((edge, index) => Object.assign({
      id: 'flow-edge-' + (index + 1), source: edge.source, target: edge.target,
      source_step: stepOf.get(edge.source), target_step: stepOf.get(edge.target),
      directed: edge.directed, via: edge.via, symbol: edge.symbol, element_id: edge.element_id,
    }, edge.relation_id ? { relation_id: edge.relation_id } : {}, {
      label: edge.label || null,
      loop: edge.directed && stepOf.get(edge.source) >= stepOf.get(edge.target),
    }));
    const nameOf = (id) => {
      const node = flow.nodes[stepOf.get(id) - 1];
      return node.text || '[' + (SHAPE_NAMES[node.shape] || '도형') + ']';
    };
    flow.sequences = sequences.map((order, index) => {
      const inside = flow.edges.filter((edge) => stepOf.get(edge.source) >= stepOf.get(order[0]) && stepOf.get(edge.source) <= stepOf.get(order[order.length - 1]));
      const chain = inside.length === order.length - 1 && inside.every((edge, i) => edge.directed && !edge.loop && edge.source === order[i] && edge.target === order[i + 1]);
      return {
        id: index + 1, steps: order.map((id) => stepOf.get(id)), chain,
        text: chain ? order.map(nameOf).join(' → ') : order.map((id) => {
          const next = [...new Set(flow.edges.filter((edge) => edge.source === id || !edge.directed && edge.target === id)
            .map((edge) => (edge.directed ? '→' : '↔') + stepOf.get(edge.source === id ? edge.target : edge.source) + (edge.label ? '(' + edge.label + ')' : '') + (edge.loop ? '↺' : '')))];
          return stepOf.get(id) + '. ' + nameOf(id) + (next.length ? ' ' + next.join(' ') : '');
        }).join(' / '),
      };
    });
    flow.unresolved = unresolved;
    flow.isolated_boxes = boxes.filter((box) => !stepOf.has(box.id)).map((box) => box.id);
    flow.summary = {
      steps: flow.nodes.length, edges: flow.edges.length, sequences: flow.sequences.length,
      ocr_symbols: symbols, ocr_symbol_edges: flow.edges.filter((edge) => edge.via === 'ocr_symbol').length,
      diagram_edges: flow.edges.filter((edge) => edge.via !== 'ocr_symbol').length,
      loops: flow.edges.filter((edge) => edge.loop).length, unresolved: unresolved.length,
      isolated_boxes: flow.isolated_boxes.length,
    };
    return result;
  }

  const derive = (doc) => analyze(doc).flow;
  const hasArrow = (text) => tokenize(text).tokens.some((token) => token.kind === 'arrow');
  // Same words, opposite arrows: "A → B" becomes "A ← B" (ASCII arrows become symbols).
  function flipArrows(text) {
    const { chars, tokens } = tokenize(text);
    return tokens.map((token) => token.kind === 'text' ? chars.slice(token.from, token.to).join('')
      : token.symbol.length === 1 ? (FLIPPED[token.symbol] || token.symbol)
      : token.direction === 'right' ? '←' : token.direction === 'left' ? '→' : token.symbol).join('');
  }

  // Width of a text in em-like units, for fitting a line into its box.
  const measure = (text) => Array.from(String(text ?? '')).reduce((sum, char) => sum + glyphWidth(char), 0);

  globalThis.RaduFlow = { analyze, derive, tokenize, hasArrow, flipArrows, textsInside, holderOf, measure, shapeNames: SHAPE_NAMES };
})();
