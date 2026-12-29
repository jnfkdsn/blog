import { readFileSync } from 'node:fs'

export const labPages = JSON.parse(readFileSync(new URL('./lab-pages.json', import.meta.url), 'utf8'))
export const labRoutes = new Map(labPages.map(({ source, slug }) => [source, '/book/labs/' + slug + '.md']))
