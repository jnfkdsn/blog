// MiniSearch normally treats an uninterrupted Chinese sentence as one term.
// Overlapping pairs keep a phrase searchable even in the middle of a title.
// VitePress serializes this function for queries, so it must be self-contained.
export const tokenize = (text) => {
  const tokens = []
  for (const run of text.match(/[\p{Script=Han}]+|[cC]\+\+|[^\p{Script=Han}\p{P}\p{S}\s]+/gu) ?? []) {
    if (run.length <= 2 || !/\p{Script=Han}/u.test(run)) {
      tokens.push(run)
    } else {
      const chars = Array.from(run)
      for (let i = 1; i < chars.length; i++) tokens.push(chars[i - 1] + chars[i])
    }
  }
  return tokens
}
