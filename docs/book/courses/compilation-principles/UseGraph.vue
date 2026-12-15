<script setup>
import { computed, ref } from 'vue'
const pair = ref(true)
const twice = ref(true)
const slots = computed(() => 1 + Number(twice.value) + Number(pair.value))
const users = computed(() => 1 + Number(pair.value))
const result = computed(() => twice.value ? '[12, 20]' : '[9, 15]')
</script>

<template>
  <figure class="uses">
    <div class="controls">
      <label><input v-model="pair" type="checkbox"> 同时返回 t</label>
      <label><input v-model="twice" type="checkbox"> 加法两边都用 t</label>
    </div>
    <svg viewBox="0 0 360 298" role="img"
         :aria-label="'t 被使用 ' + slots + ' 次，使用者为加法' + (pair ? '和返回' : '')">
      <defs>
        <marker id="use-end" viewBox="0 0 10 10" refX="8" refY="5"
                markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
        </marker>
        <marker id="other-end" viewBox="0 0 10 10" refX="8" refY="5"
                markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 z" fill="currentColor" />
        </marker>
      </defs>
      <rect class="source" x="20" y="10" width="178" height="45" rx="9"/>
      <text x="109" y="38" class="active">t = [6, 10]</text>
      <g :opacity="twice ? .55 : 1">
        <rect x="216" y="10" width="124" height="45" rx="9"/>
        <text x="278" y="38">x = [3, 5]</text>
      </g>
      <path class="edge from-t" d="M70 55 V111" />
      <path v-if="twice" class="edge from-t" d="M152 55 V111" />
      <path v-else class="edge" d="M278 55 V84 H152 V111" />
      <path v-if="pair && !twice" d="M271 71 H285" stroke="var(--vp-c-bg-soft)" stroke-width="8" />
      <path v-if="pair" class="edge from-t" d="M190 55 V71 H323 V209 H250 V231" />
      <rect x="21" y="115" width="180" height="60" rx="8" />
      <text x="70" y="137" class="active">0 · t</text>
      <text x="152" y="137" :class="{active: twice}">1 · {{ twice ? 't' : 'x' }}</text>
      <text x="111" y="162">z = add({{ twice ? 't, t' : 't, x' }})</text>
      <path class="edge" d="M111 175 V231" />
      <text v-if="pair" x="262" y="149" class="active">保留 t</text>
      <rect x="21" y="235" :width="pair ? 278 : 180" height="55" rx="8" />
      <text x="111" y="258">0 · z</text>
      <text v-if="pair" x="250" y="258" class="active">1 · t</text>
      <text :x="pair ? 160 : 111" y="280">{{ pair ? 'return z, t' : 'return z' }}</text>
    </svg>
    <figcaption aria-live="polite">
      <b>t 有 {{ slots }} 处使用，{{ users }} 个使用者</b>
      <span>z = {{ result }}{{ pair ? '，同时交回 [6, 10]' : '' }}</span>
    </figcaption>
  </figure>
</template>

<style scoped>
.uses {
  --accent:#076b61; --tint:#def5ed;
  border:1px solid var(--vp-c-divider); border-radius:14px; background:var(--vp-c-bg-soft);
  margin:1.4em 0; padding:12px 8px;
}
:global(.dark .uses) { --accent:#72dfc5; --tint:#123c38 }
.controls { display:flex; flex-wrap:wrap; justify-content:center; column-gap:14px; font-size:14px }
label { display:flex; align-items:center; min-height:36px; gap:6px; cursor:pointer }
input { appearance:auto; width:16px; height:16px; accent-color:var(--accent); margin:0 }
svg { display:block; width:100%; max-width:382px; margin:3px auto }
text { fill:currentColor; text-anchor:middle; font-size:17px; font-family:var(--vp-font-family-base) }
.active { fill:var(--accent); font-weight:600 }
.edge { fill:none; stroke:currentColor; stroke-width:2; marker-end:url(#other-end) }
.from-t { stroke:var(--accent); stroke-width:2.8; marker-end:url(#use-end) }
rect { fill:var(--vp-c-bg); stroke:var(--vp-c-text-2); stroke-width:1.3 }
.source { fill:var(--tint); stroke:var(--accent) }
figcaption { text-align:center; font-size:15px; display:grid; margin-top:7px }
b { color:var(--accent) }
</style>
