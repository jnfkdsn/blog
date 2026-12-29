<script setup>
defineProps({ title: String })
</script>
<template>
  <figure class="system-study">
    <figcaption>{{ title }}</figcaption>
    <slot />
  </figure>
</template>
<style>
.vp-doc .system-study {
  --art-line: var(--vp-c-divider);
  --art-accent: var(--vp-c-brand-1);
  --art-tone: var(--vp-c-brand-soft);
  margin: 1.7rem 0; padding: 18px; border: 1px solid var(--art-line); border-radius: 14px;
  background: var(--vp-c-bg-soft); font-size: .93rem; line-height: 1.65;
  font-variant-numeric: tabular-nums; overflow-wrap: anywhere;
}
.system-study figcaption { font-weight: 650; font-size: 1rem; margin: 0 0 12px; }
.system-study .switches { display: flex; gap: 7px; flex-wrap: wrap; margin: 10px 0 16px; }
.system-study button {
  font: inherit; font-size: .87rem; padding: 6px 11px; background: var(--vp-c-bg);
  border: 1px solid var(--art-line); border-radius: 8px; cursor: pointer; color: var(--vp-c-text-1);
}
.system-study button[aria-pressed=true], .system-study .now {
  background: var(--art-tone); color: var(--art-accent); border-color: var(--art-accent);
}
.system-study button:hover:not(:disabled) { border-color: var(--art-accent); }
.system-study button:focus-visible { outline: 2px solid var(--art-accent); outline-offset: 2px; }
.system-study button:disabled { opacity: .45; cursor: default; }
.system-study .line { display:flex; align-items:stretch; flex-wrap:wrap; gap:7px; margin: 12px 0; }
.system-study .node {
  flex:1; min-width:0; padding: 10px 8px; border: 1px solid var(--art-line);
  background:var(--vp-c-bg); border-radius: 9px; text-align:center;
}
.system-study .node.now { background:var(--art-tone); border-color:var(--art-accent); }
.system-study .sub {font-size:.82rem;color: var(--vp-c-text-2);display:block;}
.system-study .note { padding: 10px 12px; border-left: 3px solid var(--art-accent);
  background: var(--vp-c-bg); border-radius:0 7px 7px 0; }
.system-study .mono { font-family: var(--vp-font-family-mono); font-size:.86rem; }
.system-study .row {display:grid;grid-template-columns: 6rem 1fr;gap:12px;padding:9px 0;border-top:1px solid var(--art-line);}
.system-study .row > * { min-width:0; }
.system-study .arrow { align-self:center; color:var(--vp-c-text-2); }
@media(max-width:550px) {
  .vp-doc .system-study {padding:12px;}
  .system-study .line {flex-direction:column;}
  .system-study .arrow {transform: rotate(90deg);line-height:12px;}
  .system-study .row {grid-template-columns:4.5rem 1fr; gap:7px;}
  .system-study button {padding:6px 8px;}
}
</style>
