// Match what the lesson teaches. Full body text belongs in site-wide search.
const normalize = text => text.normalize('NFKC').toLowerCase().replace(/[\s_/]+/g, '')

export function filterDirectory(catalog, query) {
  const key = normalize(query)
  const words = query.trim().split(/\s+/).map(normalize)
  const contains = text => text && normalize(text).includes(key)
  const results = []
  for (const course of catalog) {
    const matches = []
    if (key) {
      for (const lesson of course.lessons) {
        const { link, text, sections, keywords, description, chapter } = lesson
        const hits = sections.filter(s => contains(s.text))
        const keyword = keywords.find(k => normalize(k) === key) ?? keywords.find(contains)
        let score = 0
        let hint = ''
        if (contains(text)) score = 5
        else if (hits.length) score = 4
        else if (keyword) { score = 3; hint = keyword }
        else if (contains(chapter)) { score = 2; hint = chapter }
        else if (contains(description)) { score = 1; hint = description }
        else if (words.length > 1) {
          // e.g. "SSA 支配" can span an article title and a section.
          const fields = [text, ...sections.map(s => s.text), ...keywords, chapter, description]
            .filter(Boolean).map(normalize)
          if (words.every(w => fields.some(f => f.includes(w)))) score = 1
        }
        // An exact alias names the subject of a lesson (e.g. CFG). It
        // should not lose to a passing reference in another lesson.
        if (keyword && normalize(keyword) === key) score = Math.max(score, hits.length ? 5 : 4)
        if (score) matches.push({ link, text, sections: hits, hint, score })
      }
      matches.sort((a, b) => b.score - a.score)
      if (!matches.length && ![course.text, course.area, course.description].some(contains)) continue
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
  if (!normalize(query)) return []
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
