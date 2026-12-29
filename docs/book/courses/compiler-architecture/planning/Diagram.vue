<script setup>
import Panel from '../boundaries/Panel.vue'
defineProps({ title: String })
</script>
<template>
  <Panel class="arch-plan" :title="title">
    <slot />
  </Panel>
</template>
<style>
.arch-plan .boxes {
  display:grid; grid-template-columns:repeat(var(--cols, 2), minmax(0, 1fr));
  gap:5px; margin:9px 0 14px;
}
.arch-plan .boxes > * { min-width: 0; padding: 7px 3px; text-align:center; }
.arch-plan .rail { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin: 10px 0; }
.arch-plan .mark { background: var(--art-tone); color:var(--art-accent); font-weight:600; }
.arch-plan .faint { color:var(--vp-c-text-3); border-style:dashed; }
.arch-plan .boxes .alert, .arch-plan .alert {
  background:var(--vp-c-warning-soft); color:var(--vp-c-warning-1);
}
.arch-plan .track { background: var(--art-line); margin:6px 0; height:8px; border-radius:7px; }
.arch-plan .track i { display:block; height:100%; background:var(--vp-c-text-3);border-radius:7px; }
.arch-plan .track i.first { background:var(--art-accent); }
.arch-plan label { display: inline-flex; align-items: center; gap: 6px; flex-wrap:wrap; }
.arch-plan input[type=range] { width: min(135px, 42vw); accent-color:var(--art-accent); }
.arch-plan .center { text-align:center; }
</style>
