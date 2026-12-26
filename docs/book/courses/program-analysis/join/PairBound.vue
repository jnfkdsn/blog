<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import {ref} from 'vue'
const separate=ref(false)
</script>
<template>
  <StudyFigure label="两个块参数可以怎样配对">
    <div class="controls">
      <button :aria-pressed="!separate" @click="separate=false">保留入边</button>
      <button :aria-pressed="separate" @click="separate=true">分开记录</button>
    </div>
    <div class="grid" aria-live="polite">
      <span>u ／ v</span><b>99</b><b>100</b>
      <template v-for="u in [99,100]" :key="u">
        <b>{{u}}</b>
        <div v-for="v in [99,100]" :key="v" class="sheet" :class="{active:u!==v,warn:separate&&u+v===200}">
          {{u!==v?'原有':separate?'新增':'—'}}
          <div v-if="separate||u!==v">最小值 {{Math.min(u,v)}}</div>
        </div>
      </template>
    </div>
    <div class="hint">{{separate?'右下角也被允许，无法再保证最小值小于 100。':'只有两格能到达，每格的最小值都是 99。'}}</div>
  </StudyFigure>
</template>
<style scoped>
.grid{display:grid;grid-template-columns:auto 1fr 1fr;gap:5px;text-align:center;align-items:center}.grid .sheet{padding:6px 0;min-height:4.4em}.grid .warn{border-color:var(--accent);color:var(--accent)}
</style>
