<template>
  <figure class="storage-plot"><slot /></figure>
</template>

<style>
.vp-doc figure.storage-plot {
  --paper:var(--vp-c-bg);
  --accent:var(--vp-c-brand-1);
  --soft:var(--vp-c-brand-soft);
  --rule:var(--vp-c-divider);
  --warn:var(--vp-c-warning-1);
  margin:1.5rem 0;
  padding:1rem;
  border:1px solid var(--rule);
  border-radius:14px;
  background:var(--vp-c-bg-soft);
  font-size:14px;
  line-height:1.65;
  font-variant-numeric:tabular-nums;
}
.storage-plot .controls,.storage-plot label{display:flex;align-items:center;flex-wrap:wrap;gap:6px;margin:8px 0}
.storage-plot button{padding:5px 10px;border:1px solid var(--rule);background:var(--paper);border-radius:7px;color:var(--vp-c-text-1)}
.storage-plot button[aria-pressed=true],.storage-plot .selected{background:var(--soft);color:var(--accent);border-color:currentColor;font-weight:650}
.storage-plot button:hover:not(:disabled){border-color:currentColor}
.storage-plot button:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.storage-plot button:disabled{opacity:.45;cursor:default}
.storage-plot input{flex:1;min-width:78px;accent-color:var(--accent)}
.storage-plot .note{padding:10px 0 2px;border-top:1px solid var(--rule);margin-top:12px}
.storage-plot .warning{color:var(--warn);font-weight:600}
.storage-plot figcaption{font-size:13px;color:var(--vp-c-text-2);margin-top:10px}
.storage-plot .grid{display:grid;gap:4px;text-align:center;margin-top:5px}
.storage-plot .grid>*{padding:4px 1px;min-width:0;border:1px solid transparent;border-radius:6px;background:var(--paper)}
.storage-plot .grid>.selected{border-color:var(--accent);color:var(--accent);background:var(--soft)}
@media(max-width:480px){
  .vp-doc figure.storage-plot{padding:10px;font-size:13px}
  .storage-plot button{padding:5px 8px}
  .storage-plot .grid{gap:3px}
}
</style>
