"""Read-only diagnostic helpers. Heuristics identify questions, never GT corrections."""
import re
import unicodedata
from collections import Counter


def normalize(value):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', value)).strip()


def metrics(reference, prediction):
    if reference is None or prediction is None:
        return None
    a, b = normalize(reference), normalize(prediction)
    table = [list(range(len(b) + 1))]
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(table[-1][j] + 1, row[-1] + 1,
                           table[-1][j-1] + (x != y)))
        table.append(row)
    counts = Counter(); i, j = len(a), len(b)
    while i or j:
        if i and j and table[i][j] == table[i-1][j-1] + (a[i-1] != b[j-1]):
            counts['substitutions'] += a[i-1] != b[j-1]; i -= 1; j -= 1
        elif i and table[i][j] == table[i-1][j] + 1:
            counts['deletions'] += 1; i -= 1
        else:
            counts['insertions'] += 1; j -= 1
    return dict(errors=table[-1][-1], reference_chars=len(a),
                cer=table[-1][-1]/len(a) if a else None, exact=a == b,
                substitutions=counts['substitutions'], deletions=counts['deletions'],
                insertions=counts['insertions'])


def scripts(value):
    result = set()
    for char in value:
        name = unicodedata.name(char, '')
        for label, fragment in [('latin', 'LATIN'), ('hangul', 'HANGUL'),
                                ('han', 'CJK'), ('kana', 'KATAKANA'),
                                ('kana', 'HIRAGANA'), ('greek', 'GREEK'),
                                ('cyrillic', 'CYRILLIC')]:
            if fragment in name:
                result.add(label)
    return result


def area(box):
    return max(0, box[2]-box[0]) * max(0, box[3]-box[1])


def intersection(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def best_match(box, detections):
    candidates = []
    for i, detection in enumerate(detections):
        other = detection['bbox']; overlap = area(intersection(box, other))
        coverage = overlap / max(1, area(box))
        if coverage >= .5:
            candidates.append((coverage, overlap / max(1, area(box)+area(other)-overlap),
                               -area(other), -i, i))
    return max(candidates)[-1] if candidates else None


def union_area(boxes):
    boxes = [b for b in boxes if area(b)]
    edges = sorted({x for b in boxes for x in (b[0], b[2])})
    total = 0
    for left, right in zip(edges, edges[1:]):
        intervals = sorted((b[1], b[3]) for b in boxes if b[0] < right and b[2] > left)
        covered = 0; end = float('-inf')
        for low, high in intervals:
            covered += max(0, high-max(low, end)); end = max(end, high)
        total += (right-left) * covered
    return total


def transform_box(box, transforms):
    points = [(box[0],box[1]), (box[2],box[1]), (box[2],box[3]), (box[0],box[3])]
    for transform in transforms:
        m = transform['matrix']; next_points = []
        for x, y in points:
            denominator = m[2][0]*x + m[2][1]*y + m[2][2] if len(m)==3 else 1
            next_points.append(((m[0][0]*x+m[0][1]*y+m[0][2])/denominator,
                                (m[1][0]*x+m[1][1]*y+m[1][2])/denominator))
        points = next_points
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def select_queue(cases, categories, limit=6):
    """One primary category per row; page/dataset diversity, two first-pass rows/type."""
    queue=[]; used=set()
    for category in categories:
        candidates=[c for c in cases if category in c['flags'] and c['id'] not in used
                    and (not c.get('anchor') or c['anchor']==category)]
        picked=[]; datasets=Counter(); pages=Counter()
        for _ in range(limit):
            available=[c for c in candidates if c['id'] not in used]
            if not available:
                break
            selected=max(available, key=lambda c:(bool(c.get('anchor')==category),
                         -datasets[c['dataset']], -pages[c['page_id']],
                         c.get('priority_by_type',{}).get(category,c.get('priority',0)),c['id']))
            used.add(selected['id']);datasets[selected['dataset']]+=1;pages[selected['page_id']]+=1
            picked.append(dict(selected,review_type=category,tier=1 if len(picked)<2 else 2))
        queue.extend(picked)
    return queue
