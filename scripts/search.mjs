// MiniSearch normally treats an uninterrupted Chinese sentence as one term.
// Overlapping pairs keep a phrase searchable even in the middle of a title.
// VitePress serializes this function for queries, so it must be self-contained.
export const tokenize = (text, field) => {
  const tokens = []
  for (const run of text.normalize('NFKC').match(/[\p{Script=Han}]+|[cC]\+\+|[a-zA-Z0-9]+(?:[._][a-zA-Z0-9]+)+|[^\p{Script=Han}\p{P}\p{S}\s]+/gu) ?? []) {
    if (run.length <= 2 || !/\p{Script=Han}/u.test(run)) {
      tokens.push(run)
      // Keep scf.for distinct from scf.forall. Index the individual parts
      // as well so a shorter query like "iter args" still works.
      if (field && /[._]/.test(run)) tokens.push(...run.split(/[._]/))
    } else {
      const chars = Array.from(run)
      for (let i = 1; i < chars.length; i++) tokens.push(chars[i - 1] + chars[i])
    }
  }
  return tokens
}
