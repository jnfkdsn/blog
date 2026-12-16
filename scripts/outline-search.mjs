// Index the same destinations as the native disclosure controls, so global
// search can open a specific chapter even when its course is collapsed.
export function outlineSearchHtml(html) {
  return html.replace(/<details id="((?:course|chapter)-[\w-]+)" class="outline-(course|chapter)" data-keys="([^"]*)">\s*<summary>(.*?)<\/summary>/g,
    (_, id, kind, keys, summary) => {
      const level = kind === 'course' ? 3 : 4
      const label = summary.replace(/<\/span><strong>/g, '　').replace(/\s*<small>(?:· )?/g, ' · ').replace(/<[^>]*>/g, '')
      return '<h' + level + '>' + label + '<a href="#' + id + '"></a></h' + level + '>\n' + keys + '\n'
    })
}
