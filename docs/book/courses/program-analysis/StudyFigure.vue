<script setup lang="ts">
defineProps<{ label: string }>()
</script>

<template>
  <figure class="pa-view" :aria-label="label">
    <figcaption>{{ label }}</figcaption>
    <slot />
  </figure>
</template>

<style scoped>
.pa-view {
  --line:var(--vp-c-divider); --muted:var(--vp-c-text-2);
  --ink:var(--vp-c-brand-1); --wash:var(--vp-c-brand-soft);
  --accent:var(--vp-c-warning-1);
  border:1px solid var(--line);background:var(--vp-c-bg-soft);
  border-radius:14px;padding:clamp(11px,2.6vw,21px);margin:24px 0;
  font-size:15px;line-height:1.65; font-variant-numeric:tabular-nums;
  color:var(--vp-c-text-1)
}
figcaption{font-size:16px;font-weight:650;letter-spacing:.02em}
.pa-view :deep(.controls){display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin:14px 0}
.pa-view :deep(button){font:inherit;border:1px solid var(--line);background:var(--vp-c-bg);
  color:inherit;padding:6px 12px;border-radius:9px;line-height:1.55;cursor:pointer}
.pa-view :deep(button[aria-pressed=true]),.pa-view :deep(button:hover:enabled){
  color:var(--ink);border-color:var(--ink);background:var(--wash)}
.pa-view :deep(button:focus-visible){outline:2px solid var(--ink);outline-offset:2px}
.pa-view :deep(button:disabled){opacity:.45;cursor:default}
.pa-view :deep(.sheet){border:1px solid var(--line);border-radius:9px;padding:10px;background:var(--vp-c-bg)}
.pa-view :deep(.hint){font-size:14px;color:var(--muted);margin-top:12px}
.pa-view :deep(.active){border-color:var(--ink);color:var(--ink);background:var(--wash)}
.pa-view :deep(.value){color:var(--ink);font-weight:650}
.pa-view :deep(.mono){font-family:var(--vp-font-family-mono);font-size:.93em}
@media(max-width:420px){.pa-view{font-size:14px}.pa-view :deep(button){padding:7px 9px}}
</style>
