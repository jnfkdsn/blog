<script setup lang="ts">
const paths = {
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  diagonal: 'M6 18 18 6M6 6h12v12',
  book: 'M12 6c-2-2-6-2-10-1v14c4-1 8-1 10 1 2-2 6-2 10-1V5c-4-1-8-1-10 1v14',
  compass: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM16.5 7.5l-3 6-6 3 3-6Z',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6',
  code: 'M7 6 1 12l6 6M17 6l6 6-6 6M14 3l-4 18',
  layers: 'm2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5',
  chip: 'M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  tiles: 'M3 3h7v7H3Zm11 0h7v7h-7ZM3 14h7v7H3Zm11 0h7v7h-7Z',
  network: 'M15 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM7 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0Zm16 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM5.5 15 10 8m4 0 4.5 7M7 18h10',
  save: 'M5 3h14v18l-7-5-7 5Z',
  close: 'm6 6 12 12M6 18 18 6',
  filter: 'M3 6h18M7 12h10m-7 6h4',
}
defineProps<{ name: keyof typeof paths }>()
</script>

<template>
  <svg class="book-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
       stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path :d="paths[name]" />
  </svg>
</template>
