// Keep token boundaries for Latin names, including names next to Chinese text.
// Only the compact spelling folds separators. A period in scf.for and the
// plus signs in C++ are meaningful.
const fold = text => text.normalize('NFKC').toLowerCase()
const compact = text => text.replace(/[\s_/‐‑–-]+/g, '')

function term(raw) {
  const key = compact(fold(raw))
  // Match SplitKV, Split-KV and split_kv before partial spellings. The
  // pattern accepts only letters, digits and escaped literal dots.
  const token = key.length <= 64 && /^[a-z0-9]+(?:[.][a-z0-9]+)*$/.test(key)
    ? new RegExp('(?:^|[^a-z0-9])' + [...key].map(c => c === '.' ? '[.]' : c).join('[\\s_/‐‑–-]*') + '(?![a-z0-9])')
    : null
  function match(text) {
    if (!key || !text) return 0
    const original = fold(text)
    const name = compact(original)
    if (name === key) return 3
    if (!name.includes(key)) return 0
    // A search starting with 量化 should not start halfway through 向量化
    // or 标量化. Check every occurrence to keep e.g. 向量化与量化方案.
    if (key.startsWith('量化') && !name.replace(/(?<!面)向量化|标量化/g, ' ').includes(key)) return 0
    if (!token || token.test(original)) return 2
    // Short acronyms inside other words are misleading (TMA in Softmax).
    return key.length <= 3 || key.includes('.') ? 0 : 1
  }
  return { key, match }
}

export function directoryQuery(query) {
  const { key, match } = term(query)
  const words = query.trim().split(/\s+/).map(term).filter(t => t.key)
  const across = fields => words.length > 1 && words.every(t => fields.some(t.match))
  return { key, match, across }
}

export function outlineScore({ title, keys, text, trail }, { match, across }) {
  const head = match(title)
  const keyword = Math.max(0, ...keys.map(match))
  if (head === 3 || keyword === 3) return 6
  if (head === 2) return 5
  if (keyword === 2) return 4
  const body = match(text)
  if (body === 2 || body === 3) return 3
  if (head || keyword || body) return 2
  if (match(trail)) return 1
  return across([title, text, trail, ...keys]) ? 1 : 0
}

export function filterDirectory(catalog, query) {
  const { key, match, across } = directoryQuery(query)
  const results = []
  for (const course of catalog) {
    const matches = []
    if (key) {
      for (const lesson of course.lessons) {
        const { link, text, sections, keywords, description, chapter } = lesson
        const title = match(text)
        const hits = sections.filter(s => match(s.text) >= 2)
        const alias = keywords.find(k => match(k) === 3)
        const keyword = alias || keywords.find(k => match(k) === 2)
        let score = 0
        let hint = ''
        if (title === 3) score = 7
        else if (title === 2) score = 6
        else if (alias) { score = hits.length ? 6 : 5; hint = alias }
        else if (hits.length) score = 5
        else if (keyword) { score = 4; hint = keyword }
        else if (match(chapter) >= 2) { score = 3; hint = chapter }
        else if (match(description) >= 2) { score = 2; hint = description }
        else {
          const fields = [text, ...sections.map(s => s.text), ...keywords, chapter, description]
          if (fields.some(match) || across(fields)) score = 1
        }
        if (score) matches.push({ link, text, sections: hits, hint, score })
      }
      matches.sort((a, b) => b.score - a.score)
      if (!matches.length && ![course.text, course.area, course.description].some(match)) continue
    }
    results.push({ ...course, matches })
  }
  if (key) results.sort((a, b) => (b.matches[0]?.score ?? 0) - (a.matches[0]?.score ?? 0))
  const groups = new Map()
  for (const course of results) {
    if (!groups.has(course.area)) groups.set(course.area, [])
    groups.get(course.area).push(course)
  }
  return Array.from(groups)
}

// The outline has three links across all courses. Rank articles before
// truncating so a weaker match from the first course cannot hide a better one.
export function directReadings(catalog, query) {
  if (!compact(fold(query))) return []
  return filterDirectory(catalog, query)
    .flatMap(([, courses]) => courses.flatMap(course => course.matches.map(article => ({
      title: article.sections[0]?.text || article.text,
      course: article.sections.length ? article.text : course.text,
      link: article.link + (article.sections.length ? '#' + article.sections[0].id : ''),
      score: article.score,
    }))))
    .sort((a, b) => b.score - a.score)
    .slice(0, 3)
}
